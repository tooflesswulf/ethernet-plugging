"""
Train a label-sequence sampler (agent/model/label_sampler.py) for one phase: images + state (+ the queued labels) ->
a sample of the next chunk of intent[arg] labels, and the end-of-phase (done) signal.

    python agent/pretrain/train_label_sampler.py --phase insert --no-pretrained \\
        --data_dir ../data/ethernet-impedance-v2v3-taps2-seated-insert_dataset \\
        --obs_fields pose gripper_width log_stiffness target_offset --name intent-seated-sampler

Data and batching as train_intent.py (IntentSequenceDataset, GpuBatches; whole episodes held out by --val_frac,
stratified by metadata/source). Loss: the masked discrete-diffusion NELBO over the chunk's label tokens with a random
queued prefix (--prefix_max, --prefix_drop) left unmasked, + --done_weight x the done BCE. The EMA weights are
validated every epoch with a fixed RNG:
    nelbo, nelbo_p4    NELBO per generated token with no prefix / the first 4 labels given
    ce0, acc0          marginal at step 0 with no prefix (what a classifier is scored on)
    ce4, acc4          marginal at step 4 given the true labels of steps 0-3 (the executor's queue)
    done_acc           done head, every chunk step
every --sample_every epochs also, from samples with the true 4-step prefix:
    changes_true / changes_sample   label changes per chunk after the prefix
    label_tv           total variation between the label frequencies of the samples and of the truth
ckpt_best.pth has the lowest --select metric (default nelbo).
"""
import argparse
import copy
import json
import pathlib

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from tqdm import tqdm

from agent.model.label_sampler import LabelSamplerPolicy
from agent.pretrain.train_intent import GpuBatches, IntentSequenceDataset, load_images, save, val_episodes
from agent.utils.logging import setup_logger

PREFIX_VAL = 4


@torch.no_grad()
def validate(policy, loader, device, prefix='val_in', sample=False, seed=0):
    policy.eval()
    ign = policy.ignore_mask
    sums = dict(nelbo=0., nelbo_p4=0., ce0=0., acc0=0., ce4=0., acc4=0., done_acc=0.)
    n_b, n0, n4, nd = 0, 0, 0, 0
    ch_true, ch_samp, n_ch = 0., 0., 0
    hist_true = torch.zeros(policy.n_labels, device=device)
    hist_samp = torch.zeros(policy.n_labels, device=device)
    with torch.random.fork_rng(devices=[device] if 'cuda' in str(device) else []):
        torch.manual_seed(seed)
        for b in loader:
            lab, done, cond = b['labels'], b['done'], b['cond']
            B = lab.shape[0]
            z = torch.zeros(B, dtype=torch.long, device=device)
            nelbo, _ = policy.loss(cond, lab, prefix_len=z)
            nelbo4, _ = policy.loss(cond, lab, prefix_len=z + PREFIX_VAL)
            sums['nelbo'] += nelbo.item() * B; sums['nelbo_p4'] += nelbo4.item() * B; n_b += B
            p0, pd = policy.marginals(cond)
            p4, _ = policy.marginals(cond, prefix=lab[:, :PREFIX_VAL])
            for k, p, cnt in ((0, p0, 'n0'), (PREFIX_VAL, p4, 'n4')):
                m = ~ign[lab[:, k]]
                t = lab[:, k][m]
                sums[f'ce{k}'] += -(p[:, k][m].gather(-1, t[:, None]).clamp_min(1e-12).log()).sum().item()
                sums[f'acc{k}'] += (p[:, k][m].argmax(-1) == t).sum().item()
                if k == 0: n0 += m.sum().item()
                else: n4 += m.sum().item()
            sums['done_acc'] += ((pd > 0.5) == done.bool()).sum().item(); nd += done.numel()
            if sample:
                x, _ = policy.sample(cond, prefix=lab[:, :PREFIX_VAL])
                tail_t, tail_s = lab[:, PREFIX_VAL - 1:], x[:, PREFIX_VAL - 1:]
                ok = ~ign[tail_t].any(1)                    # chunks inside the episode
                ch_true += (tail_t[ok, 1:] != tail_t[ok, :-1]).sum().item()
                ch_samp += (tail_s[ok, 1:] != tail_s[ok, :-1]).sum().item(); n_ch += ok.sum().item()
                hist_true += torch.bincount(tail_t[ok, 1:].flatten(), minlength=policy.n_labels)
                hist_samp += torch.bincount(tail_s[ok, 1:].flatten(), minlength=policy.n_labels)
    m = {'nelbo': sums['nelbo'] / n_b, 'nelbo_p4': sums['nelbo_p4'] / n_b, 'ce0': sums['ce0'] / max(n0, 1),
         'acc0': sums['acc0'] / max(n0, 1), 'ce4': sums['ce4'] / max(n4, 1), 'acc4': sums['acc4'] / max(n4, 1),
         'done_acc': sums['done_acc'] / nd}
    if sample and n_ch:
        m.update(changes_true=ch_true / n_ch, changes_sample=ch_samp / n_ch,
                 label_tv=0.5 * (hist_true / hist_true.sum() - hist_samp / hist_samp.sum()).abs().sum().item())
    return {f'{prefix}/{k}': v for k, v in m.items()}


def train(a):
    device = a.device
    ckpt_dir = pathlib.Path(a.ckpt_dir) / a.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(pathlib.Path(a.data_dir) / 'dataset.h5', 'r') as f:
        md = f['metadata'].attrs
        label_names, intent_names = list(md['intent_label_names']), list(md['intent_names'])
        n_eps = int(f['num_episodes'][()])
        phase = md.get('phase', a.phase)
        vocab = str(md['intent_vocab']) if 'intent_vocab' in md else None
    assert phase == a.phase, f'{a.data_dir} is a {phase} dataset, not {a.phase}'
    val_eps = sorted(a.val_episodes) if a.val_episodes is not None else (
        val_episodes(a.data_dir, a.val_frac, a.seed) if a.val_frac > 0 else [])
    train_eps = [e for e in range(n_eps) if e not in val_eps]
    img_h = a.obs_horizon if a.img_horizon is None else a.img_horizon
    state_h = a.obs_horizon if a.state_horizon is None else a.state_horizon
    kw = dict(obs_fields=a.obs_fields, cond_steps=max(img_h, state_h), img_cond_steps=img_h,
              horizon_steps=a.chunk, done_steps=a.done_steps, pad_end=a.pad_end, device='cpu')
    train_ds = IntentSequenceDataset(a.data_dir, episodes=train_eps, **kw)
    images = torch.as_tensor(load_images(a.data_dir), device=device)
    loader = GpuBatches(train_ds, images, a.batch_size, True, device)
    assert val_eps, 'nothing to validate on: --val_frac 0'
    val_loader = GpuBatches(IntentSequenceDataset(a.data_dir, episodes=val_eps, **kw), images, 256, False, device)
    sel_key = f'val_in/{a.select}'
    print(f'{a.phase}: {len(train_eps)} train episodes ({len(train_ds)} chunks); held out {val_eps}; '
          f'best checkpoint by {sel_key}')

    policy = LabelSamplerPolicy(label_names, intent_names, state_dim=train_ds.obs_dim, obs_fields=a.obs_fields,
                                obs_horizon=a.obs_horizon, chunk=a.chunk, hidden=a.hidden, dropout=a.dropout,
                                shift_pad=a.shift_pad, pretrained=a.pretrained and not a.init_encoder,
                                framerate=train_ds.framerate, phase=a.phase,
                                img_norm='none' if a.init_encoder else 'imagenet',
                                d_model=a.d_model, n_layers=a.n_layers, n_heads=a.n_heads,
                                prefix_max=a.prefix_max, prefix_drop=a.prefix_drop,
                                img_horizon=img_h, state_horizon=state_h, state_enc=a.state_enc).to(device)
    if a.init_encoder:
        policy.load_vision_from(a.init_encoder)
        print(f'ResNet from {a.init_encoder}' + (' (frozen)' if a.freeze_encoder else ''))
    if a.freeze_encoder:
        assert a.init_encoder, '--freeze_encoder needs --init_encoder'
        policy.vision.requires_grad_(False)
    tr_frames = np.concatenate([np.arange(s, s + n) for s, n in
                                zip(np.r_[0, np.cumsum(train_ds.lengths)][train_eps], train_ds.lengths[train_eps])])
    policy.set_norm_stats(train_ds.obs[tr_frames].min(0), train_ds.obs[tr_frames].max(0))

    ema = EMAModel(parameters=policy.parameters(), power=a.ema_power)
    opt = torch.optim.AdamW([q for q in policy.parameters() if q.requires_grad], lr=a.lr, weight_decay=a.weight_decay)
    sched = get_scheduler('cosine', optimizer=opt, num_warmup_steps=len(loader),
                          num_training_steps=len(loader) * a.epochs)
    logger = setup_logger(use_wandb=a.use_wandb, project='realrobot-learning', name=a.name)
    logger.log_config({**policy.config, **{k: v for k, v in vars(a).items() if k not in policy.config}})
    (ckpt_dir / 'run.json').write_text(json.dumps(dict(args=vars(a), val_episodes=val_eps, vocab=vocab), indent=1))

    best, step = np.inf, 0
    pbar = tqdm(range(a.epochs))
    for epoch in pbar:
        policy.train()
        ep_loss = []
        for b in loader:
            nelbo, bce = policy.loss(b['cond'], b['labels'], done=b['done'])
            loss = nelbo + a.done_weight * bce
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step(); sched.step(); ema.step(policy.parameters())
            step += 1; ep_loss.append(loss.item())
            if step % a.log_interval == 0:
                logger.log({'train/loss': loss.item(), 'train/nelbo': nelbo.item(), 'train/done_bce': bce.item(),
                            'train/lr': sched.get_last_lr()[0], 'train/epoch': epoch}, step=step)
        ema_policy = copy.deepcopy(policy)
        ema.copy_to(ema_policy.parameters())
        sample = a.sample_every > 0 and (epoch % a.sample_every == 0 or epoch == a.epochs - 1)
        metrics = validate(ema_policy, val_loader, device, sample=sample, seed=a.seed)
        logger.log({**metrics, 'val/epoch': epoch}, step=step)
        pbar.set_postfix(loss=f'{np.mean(ep_loss):.3f}', nelbo=f"{metrics['val_in/nelbo']:.3f}",
                         p4=f"{metrics['val_in/nelbo_p4']:.3f}", acc0=f"{metrics['val_in/acc0']:.2f}",
                         acc4=f"{metrics['val_in/acc4']:.2f}", done=f"{metrics['val_in/done_acc']:.2f}")
        if metrics[sel_key] < best:
            best = metrics[sel_key]
            save(ema_policy, ckpt_dir / 'ckpt_best.pth', epoch=epoch, metrics=metrics)
        if epoch % a.save_interval == 0:
            save(ema_policy, ckpt_dir / f'ckpt_ep_{epoch}.pth', epoch=epoch, metrics=metrics)
    save(ema_policy, ckpt_dir / 'ckpt_final.pth', epoch=a.epochs - 1, metrics=metrics)
    print(f'best {sel_key} {best:.3f}; final {json.dumps({k: round(v, 3) for k, v in metrics.items()})}')


def parse_args():
    p = argparse.ArgumentParser(description='Label-sequence sampler training (one phase)')
    p.add_argument('--phase', required=True, choices=['pickup', 'insert'])
    p.add_argument('--data_dir', required=True, help='phase dataset with intent fields (split_dataset.py --intents)')
    p.add_argument('--ckpt_dir', default='../ckpts')
    p.add_argument('--name', default=None, help='run name (default: sampler-<phase>)')
    p.add_argument('--obs_fields', nargs='+', default=['pose', 'gripper_width'])
    p.add_argument('--obs_horizon', type=int, default=1, help='frames of images + state history')
    p.add_argument('--img_horizon', type=int, default=None, help='images seen (default --obs_horizon)')
    p.add_argument('--state_horizon', type=int, default=None,
                   help='states seen, 1 / framerate apart (default --obs_horizon)')
    p.add_argument('--state_enc', default='flat', choices=['flat', 'conv'],
                   help='state history embedding: MLP over the flattened history, or StateHistoryEncoder')
    p.add_argument('--chunk', type=int, default=16, help='label tokens per chunk')
    p.add_argument('--done_steps', type=int, default=None, help='last frames of an episode labelled done (default: --chunk)')
    p.add_argument('--pad_end', action=argparse.BooleanOptionalAction, default=True,
                   help='chunks start at every frame, padded past the episode end (IntentSequenceDataset)')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--shift_pad', type=int, default=8, help='random-shift augmentation [px of 128]; 0 = off')
    p.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                   help='ImageNet ResNet18 initialization')
    p.add_argument('--init_encoder', default=None, help='DiffusionPolicy checkpoint whose ResNet initializes this one')
    p.add_argument('--freeze_encoder', action='store_true')
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--n_layers', type=int, default=4)
    p.add_argument('--n_heads', type=int, default=4)
    p.add_argument('--prefix_max', type=int, default=8, help='longest queued prefix drawn in training')
    p.add_argument('--prefix_drop', type=float, default=0.3, help='probability of no prefix in training')
    p.add_argument('--done_weight', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--ema_power', type=float, default=0.75)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--val_episodes', type=int, nargs='*', default=None)
    p.add_argument('--select', default='nelbo', help='val_in metric (lower is better) for ckpt_best.pth')
    p.add_argument('--sample_every', type=int, default=10, help='epochs between sampled validation metrics; 0 = never')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--use_wandb', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--log_interval', type=int, default=10)
    p.add_argument('--save_interval', type=int, default=20)
    a = p.parse_args()
    a.name = a.name or f'sampler-{a.phase}'
    return a


if __name__ == '__main__':
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
