"""
Train an intent policy (agent/model/intent_policy.py) for one phase: images + state -> a chunk of
discrete intent[arg] labels + the end-of-phase (done) signal.

    python agent/pretrain/train_intent.py --phase insert \\
        --data_dir ../data/ethernet-impedance-v2v3-intent-insert_dataset --ckpt_dir ../ckpts

Data: a phase dataset with intent fields (scripts/split_dataset.py --intents). Frames labelled
'scripted' (settle tails at the phase edges) are not trained on. Whole episodes are held out for
validation (--val_frac, stratified by metadata/source), and the EMA weights are validated every
epoch; ckpt_best.pth has the lowest validation cross-entropy on the chunk's first step.

Every frame's image is decoded once (resized as StitchedSequenceDataset.getimage does) and kept
on the GPU with the states and label chunks, so batches -- 8-frame image histories included --
are gathered there, with no DataLoader workers.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import copy
import json
import pathlib

from PIL import Image
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from tqdm import tqdm

from agent.dataset.sequence import IMAGE_SIZE, StitchedSequenceDataset
from agent.model.intent_policy import IntentPolicy
from agent.utils.logging import setup_logger


class IntentSequenceDataset(StitchedSequenceDataset):
    """StitchedSequenceDataset whose 'actions' are (chunk, 2): the intent_label index and done (0 / 1)
    of each step, restricted to `episodes` (indices into the dataset's episodes; None = all).

    pad_end: a chunk starts at every frame, and steps past the episode end are done with the
    ignored 'scripted' label (the phase is over; a scripted motion follows). Without it, chunks
    only start where they fit (StitchedSequenceDataset.make_indices), so the last chunk - 1 frames
    of an episode are never observed -- where pickup grips (93% of its grip frames) and insert
    pushes in and backs off."""

    def __init__(self, dataset_path, episodes=None, done_steps=None, pad_end=True, **kwargs):
        with h5py.File(pathlib.Path(dataset_path) / 'dataset.h5', 'r') as f:
            self.labels = f['intent_label'][:].astype(np.int64)
            self.lengths = f['metadata/length'][:]
            self.pad_label = list(f['metadata'].attrs['intent_label_names']).index('scripted')
        self.done_steps, self.pad_end = done_steps, pad_end
        super().__init__(dataset_path, predict_done=True, pose_target='pose', impedance_fields=(), **kwargs)
        if episodes is not None:
            ep_of_start = np.searchsorted(np.cumsum(self.lengths), self.indices[:, 1], side='right')
            keep = np.isin(ep_of_start, episodes)
            self.indices, self.actions = self.indices[keep], self.actions[keep]

    def make_indices(self, traj_lengths, horizon_steps):
        return super().make_indices(traj_lengths, 1 if self.pad_end else horizon_steps)

    def _precompute_actions(self, *_):
        h, d = self.horizon_steps, self.done_steps or self.horizon_steps
        out = []
        for s, _, e in self.indices:
            t = np.arange(s, s + h)
            out.append(np.c_[np.where(t < e, self.labels[np.minimum(t, e - 1)], self.pad_label), t >= e - d])
        self.actions = np.stack(out).astype(np.int64)
        return self.actions


def load_images(dataset_path, workers=32):
    """Every frame's image as (N, 3, IMAGE_SIZE, IMAGE_SIZE) uint8, decoded and resized as getimage does."""
    dataset_path = pathlib.Path(dataset_path)
    with h5py.File(dataset_path / 'dataset.h5', 'r') as f:
        assert f['images'].attrs['stored_as'] == 'filepath'
        paths = [dataset_path / p.decode() for p in f['images'][:]]
    load = lambda p: np.asarray(Image.open(p).resize((IMAGE_SIZE, IMAGE_SIZE))).transpose(2, 0, 1)
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(tqdm(pool.map(load, paths), total=len(paths), desc='decoding images')))


class GpuBatches:
    """Batches of an IntentSequenceDataset gathered on the GPU: images (all frames of the file, shared
    across datasets of it), states, label chunks. Same history rule as StitchedSequenceDataset:
    frame max(start - t, episode start) for t = cond_steps - 1 .. 0."""

    def __init__(self, ds, images, batch_size, shuffle, device):
        self.images, self.bs, self.shuffle, self.device = images, batch_size, shuffle, device
        self.obs = torch.as_tensor(ds.obs, dtype=torch.float32, device=device)
        self.actions = torch.as_tensor(ds.actions, device=device)
        idx = torch.as_tensor(ds.indices, device=device)
        back = torch.arange(ds.cond_steps - 1, -1, -1, device=device)
        self.frames = torch.maximum(idx[:, :1] - back, idx[:, 1:2])        # (n, cond_steps) frame per history step

    def __len__(self):
        n = len(self.frames)
        return n // self.bs if self.shuffle else -(-n // self.bs)

    def __iter__(self):
        n = len(self.frames)
        order = torch.randperm(n, device=self.device) if self.shuffle else torch.arange(n, device=self.device)
        for i in range(len(self)):
            j = order[i * self.bs:(i + 1) * self.bs]
            fr = self.frames[j]
            yield dict(labels=self.actions[j, :, 0], done=self.actions[j, :, 1],
                       cond={'state': self.obs[fr], 'rgb': self.images[fr].float() / 255.0})


def val_episodes(dataset_path, frac, seed):
    """Held-out episode indices: `frac` of each metadata/source group (at least one), seeded."""
    with h5py.File(pathlib.Path(dataset_path) / 'dataset.h5', 'r') as f:
        src = [s.decode() for s in f['metadata/source'][:]] if 'metadata/source' in f else ['all'] * int(f['num_episodes'][()])
    rng = np.random.default_rng(seed)
    out = []
    for g in sorted(set(src)):
        idx = np.where(np.array(src) == g)[0]
        out += rng.choice(idx, max(1, round(frac * len(idx))), replace=False).tolist()
    return sorted(out)


def losses(policy, batch, class_w, label_smoothing, done_w):
    labels, done = batch['labels'], batch['done']
    logits, done_logits = policy(batch['cond'])
    mask = ~torch.isin(labels, torch.tensor(policy.ignore, device=labels.device))
    ce = F.cross_entropy(logits.flatten(end_dim=1), labels.flatten(), weight=class_w,
                         label_smoothing=label_smoothing, reduction='none').reshape(labels.shape)
    ce = (ce * mask).sum() / mask.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(done_logits, done.float())
    return ce + done_w * bce, ce, bce


@torch.no_grad()
def validate(policy, loader, device):
    policy.eval()
    ign = torch.tensor(policy.ignore, device=device)
    n_int = int(policy.intent_of_label.max()) + 1
    ce0, ce_all, acc0, acc_all, iacc0, done_acc, n0, nall, nd = [0.] * 9
    conf = torch.zeros(n_int, n_int, device=device)      # intent confusion at step 0 (true, predicted)
    for b in loader:
        logits, done_logits = policy(b['cond'])
        logits[..., policy.ignore] = -torch.inf
        lab = b['labels']
        m = ~torch.isin(lab, ign)
        ce = F.cross_entropy(logits.flatten(end_dim=1), lab.flatten(), reduction='none').reshape(lab.shape)
        ce = torch.where(m, ce, 0.)            # ignored (scripted) targets have -inf logits
        pred = logits.argmax(-1)
        ce0 += ce[:, 0].sum().item(); ce_all += ce.sum().item()
        acc0 += ((pred[:, 0] == lab[:, 0]) & m[:, 0]).sum().item(); acc_all += ((pred == lab) & m).sum().item()
        ti, pi = policy.intent_of_label[lab[:, 0]], policy.intent_of_label[pred[:, 0]]
        iacc0 += ((ti == pi) & m[:, 0]).sum().item()
        conf.index_put_((ti[m[:, 0]], pi[m[:, 0]]), torch.ones_like(ti[m[:, 0]], dtype=conf.dtype), accumulate=True)
        done_acc += ((done_logits > 0) == b['done'].bool()).sum().item(); nd += b['done'].numel()
        n0 += m[:, 0].sum().item(); nall += m.sum().item()
    rows = conf.sum(1)
    recall = (conf.diag() / rows.clamp_min(1))[rows > 0]
    return {'val/ce0': ce0 / n0, 'val/ce': ce_all / nall, 'val/label_acc0': acc0 / n0, 'val/label_acc': acc_all / nall,
            'val/intent_acc0': iacc0 / n0, 'val/intent_bal_acc0': recall.mean().item(), 'val/done_acc': done_acc / nd}, conf


def save(policy, path, **extra):
    torch.save({'config': policy.config, 'model_state_dict': policy.state_dict(), **extra}, path)


def train(a):
    device = a.device
    ckpt_dir = pathlib.Path(a.ckpt_dir) / a.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(pathlib.Path(a.data_dir) / 'dataset.h5', 'r') as f:
        md = f['metadata'].attrs
        label_names, intent_names = list(md['intent_label_names']), list(md['intent_names'])
        n_eps = int(f['num_episodes'][()])
        phase = md.get('phase', a.phase)
    assert phase == a.phase, f'{a.data_dir} is a {phase} dataset, not {a.phase}'
    val_eps = val_episodes(a.data_dir, a.val_frac, a.seed)
    train_eps = [e for e in range(n_eps) if e not in val_eps]
    kw = dict(obs_fields=a.obs_fields, cond_steps=a.obs_horizon, img_cond_steps=a.obs_horizon,
              horizon_steps=a.chunk, done_steps=a.done_steps, pad_end=a.pad_end, device='cpu')
    train_ds = IntentSequenceDataset(a.data_dir, episodes=train_eps, **kw)
    val_ds = IntentSequenceDataset(a.data_dir, episodes=val_eps, **kw)
    print(f'{a.phase}: {len(train_eps)} train / {len(val_eps)} val episodes ({len(train_ds)} / {len(val_ds)} chunks); '
          f'val episodes {val_eps}')
    images = torch.as_tensor(load_images(a.data_dir), device=device)
    loader = GpuBatches(train_ds, images, a.batch_size, True, device)
    val_loader = GpuBatches(val_ds, images, 256, False, device)

    policy = IntentPolicy(label_names, intent_names, state_dim=train_ds.obs_dim, obs_fields=a.obs_fields,
                          obs_horizon=a.obs_horizon, chunk=a.chunk, hidden=a.hidden, dropout=a.dropout,
                          shift_pad=a.shift_pad, pretrained=a.pretrained, framerate=train_ds.framerate,
                          phase=a.phase).to(device)
    # state normalization from the training episodes' frames
    tr_frames = np.concatenate([np.arange(s, s + n) for s, n in
                                zip(np.r_[0, np.cumsum(train_ds.lengths)][train_eps], train_ds.lengths[train_eps])])
    policy.set_norm_stats(train_ds.obs[tr_frames].min(0), train_ds.obs[tr_frames].max(0))

    counts = np.bincount(train_ds.labels[tr_frames], minlength=len(label_names)).astype(float)
    class_w = None
    if a.class_weight == 'sqrt':
        w = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1)), 0.)
        class_w = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32, device=device)
    print('train label frames:', {label_names[i]: int(c) for i, c in enumerate(counts) if c > 0})

    ema = EMAModel(parameters=policy.parameters(), power=a.ema_power)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = get_scheduler('cosine', optimizer=opt, num_warmup_steps=len(loader),
                          num_training_steps=len(loader) * a.epochs)
    logger = setup_logger(use_wandb=a.use_wandb, project='realrobot-learning', name=a.name)
    logger.log_config({**policy.config, **{k: v for k, v in vars(a).items() if k not in policy.config}})
    (ckpt_dir / 'run.json').write_text(json.dumps(dict(args=vars(a), val_episodes=val_eps), indent=1))

    best, step = np.inf, 0
    pbar = tqdm(range(a.epochs))
    for epoch in pbar:
        policy.train()
        ep_loss = []
        for b in loader:
            loss, ce, bce = losses(policy, b, class_w, a.label_smoothing, a.done_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step(); sched.step(); ema.step(policy.parameters())
            step += 1; ep_loss.append(loss.item())
            if step % a.log_interval == 0:
                logger.log({'train/loss': loss.item(), 'train/ce': ce.item(), 'train/done_bce': bce.item(),
                            'train/lr': sched.get_last_lr()[0], 'train/epoch': epoch}, step=step)
        ema_policy = copy.deepcopy(policy)
        ema.copy_to(ema_policy.parameters())
        metrics, conf = validate(ema_policy, val_loader, device)
        logger.log({**metrics, 'val/epoch': epoch}, step=step)
        pbar.set_postfix(loss=f'{np.mean(ep_loss):.3f}', ce0=f"{metrics['val/ce0']:.3f}",
                         acc0=f"{metrics['val/label_acc0']:.2f}", iacc0=f"{metrics['val/intent_acc0']:.2f}")
        if metrics['val/ce0'] < best:
            best = metrics['val/ce0']
            save(ema_policy, ckpt_dir / 'ckpt_best.pth', epoch=epoch, metrics=metrics, intent_confusion=conf.cpu())
        if epoch % a.save_interval == 0:
            save(ema_policy, ckpt_dir / f'ckpt_ep_{epoch}.pth', epoch=epoch, metrics=metrics)
    save(ema_policy, ckpt_dir / 'ckpt_final.pth', epoch=a.epochs - 1, metrics=metrics, intent_confusion=conf.cpu())
    print(f'best val ce0 {best:.3f}; final {json.dumps({k: round(v, 3) for k, v in metrics.items()})}')


def parse_args():
    p = argparse.ArgumentParser(description='Intent policy training (one phase)')
    p.add_argument('--phase', required=True, choices=['pickup', 'insert'])
    p.add_argument('--data_dir', required=True, help='phase dataset with intent fields (split_dataset.py --intents)')
    p.add_argument('--ckpt_dir', default='../ckpts')
    p.add_argument('--name', default=None, help='run name (default: intent-<phase>)')
    p.add_argument('--obs_fields', nargs='+', default=['pose', 'gripper_width'],
                   help="state fields; 'force', or 'log_stiffness target_offset' (the controller's K and spring offset)")
    p.add_argument('--obs_horizon', type=int, default=1, help='frames of images + state history')
    p.add_argument('--chunk', type=int, default=16, help='future labels predicted per step')
    p.add_argument('--done_steps', type=int, default=None, help='last frames of an episode labelled done (default: --chunk)')
    p.add_argument('--pad_end', action=argparse.BooleanOptionalAction, default=True,
                   help='chunks start at every frame, padded past the episode end (IntentSequenceDataset)')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--shift_pad', type=int, default=8, help='random-shift augmentation [px of 128]; 0 = off')
    p.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                   help='ImageNet ResNet18 initialization')
    p.add_argument('--class_weight', default='none', choices=['none', 'sqrt'],
                   help='cross-entropy class weights: none, or 1 / sqrt(train frames)')
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--done_weight', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--ema_power', type=float, default=0.75)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--use_wandb', action='store_true')
    p.add_argument('--log_interval', type=int, default=10)
    p.add_argument('--save_interval', type=int, default=20)
    a = p.parse_args()
    a.name = a.name or f'intent-{a.phase}'
    return a


if __name__ == '__main__':
    args = parse_args()
    torch.manual_seed(args.seed)
    train(args)
