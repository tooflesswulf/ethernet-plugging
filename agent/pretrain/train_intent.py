"""
Train an intent policy (agent/model/intent_policy.py) for one phase: images + state -> a chunk of
discrete intent[arg] labels + the end-of-phase (done) signal.

    python agent/pretrain/train_intent.py --phase insert \\
        --data_dir ../data/ethernet-impedance-v2v3-intent-insert_dataset --ckpt_dir ../ckpts

Data: a phase dataset with intent fields (scripts/split_dataset.py --intents). Frames labelled
'scripted' (settle tails at the phase edges) are not trained on. Whole episodes are held out for
validation (--val_frac, stratified by metadata/source; logged as val_in/), and --val_dir adds a
separate validation dataset (logged as val/), e.g. a session recorded on another day: held-out
episodes of the training sessions share their lighting and scene, which the first pickup
policies used instead of the plug's position. The EMA weights are validated every epoch;
ckpt_best.pth has the lowest --select metric on the chunk's first step, on --val_dir if given.
Besides cross-entropy and accuracies, validation reports the direction sign at step 0 (on frames
labelled +-x / +-y: does P(+) - P(-) have the label's sign; balanced, the mean of the + and -
recalls, so 0.5 is chance whatever the label prior) and how often mirroring the image
left-right flips the x decision (a policy that reads the plug's position flips nearly always).

Options:
    --loss hier      -log P(intent) - arg_weight log P(arg | intent), on the same flat head (the
                     intent's logit is the logsumexp of its labels'). arg_weight 1 without label
                     smoothing is the flat cross-entropy; below 1 a wrong argument (e.g. +x for -x
                     within move_z) costs less than a wrong intent. Label smoothing applies to the
                     intent term.
    --init_encoder   start the ResNet from a DiffusionPolicy checkpoint's (the pickup diffusion policy
                     reads the plug's position on another session better: y sign 0.76 vs 0.50); images then
                     go in unnormalized, as it was trained. --freeze_encoder keeps it fixed.
    --loss soft      cross-entropy against similarity-smoothed targets q(j | i) ~ exp(-D_ij / tau), D a label x label
                     distance from --soft_sim (an npz of ~/analysis/intent-similarity/analyze.py; --soft_key picks the
                     matrix: Mahalanobis M_* as M^2 / 2, Bhattacharyya B_*, MMD^2 MMD_*, kNN confusion C_* as
                     -log(C_ij / sqrt(C_ii C_jj)), or 'uniform': D = 1 off the diagonal). Support: the labels in the
                     training frames that the matrix covers; other labels keep one-hot targets. One tau for all, set
                     so the mean target probability of the true label is --soft_mass.
    --loss soft_frame  cross-entropy against (1 - --soft_lambda) one-hot + --soft_lambda q(. | frame), per-frame
                     label distributions in --soft_frames (n_frames, n_labels) .npy aligned with --data_dir's frames,
                     e.g. a motion-based teacher's posterior (~/analysis/intent-similarity/frame_teachers.py).
    --aux_weight w   also regress the controller target's displacement over the chunk (base
                     translation and rotation vector of target_pose[t + k] relative to t, k = 1..chunk,
                     normalized by the training std; smooth L1), the geometric signal the diffusion
                     policies learn from, from an auxiliary head (unused at inference).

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

    def __init__(self, dataset_path, episodes=None, done_steps=None, pad_end=True, aux=False, **kwargs):
        with h5py.File(pathlib.Path(dataset_path) / 'dataset.h5', 'r') as f:
            self.labels = f['intent_label'][:].astype(np.int64)
            self.lengths = f['metadata/length'][:]
            self.pad_label = list(f['metadata'].attrs['intent_label_names']).index('scripted')
            self.target = f['target_pose'][:] if aux else None
        self.done_steps, self.pad_end = done_steps, pad_end
        super().__init__(dataset_path, predict_done=True, pose_target='pose', impedance_fields=(), **kwargs)
        if episodes is not None:
            ep_of_start = np.searchsorted(np.cumsum(self.lengths), self.indices[:, 1], side='right')
            keep = np.isin(ep_of_start, episodes)
            self.indices, self.actions = self.indices[keep], self.actions[keep]
        self.aux = self.aux_mask = None
        if aux:
            self._precompute_aux()

    def _precompute_aux(self):
        """aux (n, chunk, 6): target_pose[s + k] relative to target_pose[s], k = 1..chunk (base translation,
        rotation vector of R_{s+k} R_s^-1); aux_mask (n, chunk): s + k inside the episode."""
        from scipy.spatial.transform import Rotation as R
        s, e = self.indices[:, 0], self.indices[:, 2]
        T = self.target
        Rs = R.from_rotvec(T[s, 3:])
        aux, mask = [], []
        for k in range(1, self.horizon_steps + 1):
            t = np.minimum(s + k, e - 1)
            aux.append(np.c_[T[t, :3] - T[s, :3], (R.from_rotvec(T[t, 3:]) * Rs.inv()).as_rotvec()])
            mask.append(s + k < e)
        self.aux = np.stack(aux, 1).astype(np.float32)
        self.aux_mask = np.stack(mask, 1)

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
    frame max(start - t, episode start) for t = cond_steps - 1 .. 0; images of the last img_cond_steps of them."""

    def __init__(self, ds, images, batch_size, shuffle, device, soft_frames=None):
        self.images, self.bs, self.shuffle, self.device = images, batch_size, shuffle, device
        self.obs = torch.as_tensor(ds.obs, dtype=torch.float32, device=device)
        self.actions = torch.as_tensor(ds.actions, device=device)
        idx = torch.as_tensor(ds.indices, device=device)
        back = torch.arange(ds.cond_steps - 1, -1, -1, device=device)
        self.frames = torch.maximum(idx[:, :1] - back, idx[:, 1:2])        # (n, cond_steps) frame per history step
        self.img_steps = ds.img_cond_steps
        self.aux = None if ds.aux is None else torch.as_tensor(ds.aux, device=device)
        self.aux_mask = None if ds.aux is None else torch.as_tensor(ds.aux_mask, device=device)
        # per-frame label distributions of each chunk step's frame (past the episode end: the last frame; those
        # steps carry the ignored 'scripted' label anyway)
        self.soft = None if soft_frames is None else torch.as_tensor(soft_frames, dtype=torch.float32, device=device)
        self.chunk_frames = torch.minimum(idx[:, :1] + torch.arange(ds.horizon_steps, device=device), idx[:, 2:3] - 1)

    def __len__(self):
        n = len(self.frames)
        return n // self.bs if self.shuffle else -(-n // self.bs)

    def __iter__(self):
        n = len(self.frames)
        order = torch.randperm(n, device=self.device) if self.shuffle else torch.arange(n, device=self.device)
        for i in range(len(self)):
            j = order[i * self.bs:(i + 1) * self.bs]
            fr = self.frames[j]
            b = dict(labels=self.actions[j, :, 0], done=self.actions[j, :, 1],
                     cond={'state': self.obs[fr], 'rgb': self.images[fr[:, -self.img_steps:]].float() / 255.0})
            if self.aux is not None:
                b.update(aux=self.aux[j], aux_mask=self.aux_mask[j])
            if self.soft is not None:
                b['soft'] = self.soft[self.chunk_frames[j]]
            yield b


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


def intent_logits(policy, logits):
    """(..., n_labels) label logits -> (..., n_intents): each intent's logsumexp over its labels."""
    n_int = len(policy.config['intent_names'])
    member = F.one_hot(policy.intent_of_label, n_int).bool()                  # (n_labels, n_intents)
    return torch.logsumexp(logits.unsqueeze(-1).masked_fill(~member, -torch.inf), dim=-2)


def soft_targets(path, key, mass, label_names, present):
    """(n_labels, n_labels) float32 rows q(. | true label) for --loss soft; present: bool per label, occurs in the
    training frames. Returns Q and the labels that got smoothed targets."""
    n = len(label_names)
    Q = np.eye(n, dtype=np.float64)
    z = np.load(path)
    sim_labels = list(z['labels'])
    cov = [i for i, k in enumerate(label_names) if present[i] and k in sim_labels]
    j = [sim_labels.index(label_names[i]) for i in cov]
    if key == 'uniform':
        D = 1. - np.eye(len(cov))
    else:
        M = z[key][np.ix_(j, j)].astype(np.float64)
        if key.startswith('M_') or key.startswith('Mpair_'):
            D = M ** 2 / 2
        elif key.startswith('C_'):
            d = np.sqrt(np.outer(np.diag(M), np.diag(M)))
            D = np.maximum(-np.log(np.maximum(M, 1e-9) / d), 0.)
        else:                                   # B_*, MMD_* (already squared-distance-like)
            D = M.copy()
        np.fill_diagonal(D, 0.)
    rows = lambda tau: np.exp(-(D - D.min(1, keepdims=True)) / tau) / np.exp(-(D - D.min(1, keepdims=True)) / tau).sum(1, keepdims=True)
    lo, hi = 1e-6, 1e6
    for _ in range(200):                        # mean q_ii decreases with tau
        tau = np.sqrt(lo * hi)
        lo, hi = (tau, hi) if np.diag(rows(tau)).mean() > mass else (lo, tau)
    q = rows(tau)
    Q[np.ix_(cov, cov)] = q
    return torch.tensor(Q, dtype=torch.float32), [label_names[i] for i in cov], tau


def losses(policy, batch, a, class_w=None, aux_scale=None, soft_q=None):
    """Total loss and its parts. a: the training args (loss, arg_weight, label_smoothing, done_weight, aux_weight)."""
    labels, done = batch['labels'], batch['done']
    out = policy(batch['cond'], with_aux=bool(a.aux_weight))
    logits, done_logits = out[0], out[1]
    mask = ~torch.isin(labels, torch.tensor(policy.ignore, device=labels.device))
    if a.loss == 'soft':
        ce = -(soft_q[labels] * logits.log_softmax(-1)).sum(-1)
    elif a.loss == 'soft_frame':
        q = (1 - a.soft_lambda) * F.one_hot(labels, logits.shape[-1]) + a.soft_lambda * batch['soft']
        ce = -(q * logits.log_softmax(-1)).sum(-1)
    elif a.loss == 'flat':
        ce = F.cross_entropy(logits.flatten(end_dim=1), labels.flatten(), weight=class_w,
                             label_smoothing=a.label_smoothing, reduction='none').reshape(labels.shape)
    else:
        il = intent_logits(policy, logits)
        t_int = policy.intent_of_label[labels]
        ce_int = F.cross_entropy(il.flatten(end_dim=1), t_int.flatten(), label_smoothing=a.label_smoothing,
                                 reduction='none').reshape(labels.shape)
        ce_arg = il.gather(-1, t_int[..., None])[..., 0] - logits.gather(-1, labels[..., None])[..., 0]   # -log P(arg | intent)
        ce = ce_int + a.arg_weight * ce_arg
    ce = (ce * mask).sum() / mask.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(done_logits, done.float())
    parts = dict(ce=ce, done_bce=bce)
    total = ce + a.done_weight * bce
    if a.aux_weight:
        m = batch['aux_mask'][..., None].float()
        err = F.smooth_l1_loss(out[2], batch['aux'] / aux_scale, reduction='none')
        parts['aux'] = (err * m).sum() / (m.sum() * err.shape[-1]).clamp_min(1)
        total = total + a.aux_weight * parts['aux']
    return total, parts


def axis_signs(label_names, axis):
    """+1 / -1 / 0 per label: its argument moves along +axis / -axis / neither (e.g. 'move_z[down xy −x]')."""
    return torch.tensor([1 if f'+{axis}' in n else -1 if f'−{axis}' in n else 0 for n in label_names])


@torch.no_grad()
def validate(policy, loader, device, prefix='val'):
    policy.eval()
    ign = torch.tensor(policy.ignore, device=device)
    n_int = int(policy.intent_of_label.max()) + 1
    sgn = {ax: axis_signs(policy.label_names, ax).to(device) for ax in 'xy'}
    ce0, ce_all, acc0, acc_all, iacc0, ice0, done_acc, n0, nall, nd = [0.] * 10
    dir_ok = {(ax, sg): [0, 0] for ax in 'xy' for sg in (1, -1)}   # (correct sign, frames) at step 0, per labelled sign
    flips = [0, 0]                                         # x decision flipped by a left-right mirror, of x frames
    conf = torch.zeros(n_int, n_int, device=device)      # intent confusion at step 0 (true, predicted)
    for b in loader:
        logits, done_logits = policy(b['cond'])
        logits[..., policy.ignore] = -torch.inf
        lab0 = b['labels'][:, 0]
        p0 = logits[:, 0].softmax(-1)
        for ax in 'xy':
            want = sgn[ax][lab0]
            got = torch.sign(p0 @ sgn[ax].float())
            for sg in (1, -1):
                dir_ok[ax, sg][0] += (got[want == sg] == sg).sum().item(); dir_ok[ax, sg][1] += (want == sg).sum().item()
            if ax == 'x' and (want != 0).any():
                sel = want != 0
                mir = {'rgb': b['cond']['rgb'][sel].flip(-1), 'state': b['cond']['state'][sel]}
                lm = policy(mir)[0][:, 0]
                lm[..., policy.ignore] = -torch.inf
                flips[0] += (torch.sign(lm.softmax(-1) @ sgn['x'].float()) != got[sel]).sum().item(); flips[1] += sel.sum().item()
        il0 = intent_logits(policy, logits[:, 0]).log_softmax(-1)
        m0 = ~torch.isin(lab0, ign)
        ice0 += -(il0.gather(-1, policy.intent_of_label[lab0][:, None])[:, 0])[m0].sum().item()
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
    m = {'ce0': ce0 / n0, 'ce': ce_all / nall, 'intent_ce0': ice0 / n0, 'label_acc0': acc0 / n0,
         'label_acc': acc_all / nall, 'intent_acc0': iacc0 / n0, 'intent_bal_acc0': recall.mean().item(),
         'done_acc': done_acc / nd, 'x_mirror_flip0': flips[0] / max(flips[1], 1)}
    for ax in 'xy':     # balanced: mean of the + and - recalls (0.5 = no information, whatever the label prior)
        rec = [c / n for c, n in (dir_ok[ax, 1], dir_ok[ax, -1]) if n]
        m[f'{ax}_sign_acc0'] = float(np.mean(rec)) if rec else float('nan')
    m['sign_err0'] = 1 - float(np.nanmean([m['x_sign_acc0'], m['y_sign_acc0']]))   # for --select: direction errors
    return {f'{prefix}/{k}': v for k, v in m.items()}, conf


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
    if a.val_episodes is not None:
        val_eps = sorted(a.val_episodes)
    else:
        val_eps = val_episodes(a.data_dir, a.val_frac, a.seed) if a.val_frac > 0 else []
    train_eps = [e for e in range(n_eps) if e not in val_eps]
    img_h = a.obs_horizon if a.img_horizon is None else a.img_horizon
    state_h = a.obs_horizon if a.state_horizon is None else a.state_horizon
    kw = dict(obs_fields=a.obs_fields, cond_steps=max(img_h, state_h), img_cond_steps=img_h,
              horizon_steps=a.chunk, done_steps=a.done_steps, pad_end=a.pad_end, device='cpu')
    train_ds = IntentSequenceDataset(a.data_dir, episodes=train_eps, aux=bool(a.aux_weight), **kw)
    images = torch.as_tensor(load_images(a.data_dir), device=device)
    soft_frames = None
    if a.loss == 'soft_frame':
        soft_frames = np.load(a.soft_frames)
        assert soft_frames.shape == (len(train_ds.labels), len(label_names)), (soft_frames.shape, len(train_ds.labels))
        assert np.allclose(soft_frames.sum(1), 1, atol=1e-4), 'rows of --soft_frames must be distributions'
    loader = GpuBatches(train_ds, images, a.batch_size, True, device, soft_frames=soft_frames)
    val_loaders = {}
    if val_eps:
        val_loaders['val_in'] = GpuBatches(IntentSequenceDataset(a.data_dir, episodes=val_eps, **kw), images, 256, False, device)
    if a.val_dir:
        with h5py.File(pathlib.Path(a.val_dir) / 'dataset.h5', 'r') as f:
            assert list(f['metadata'].attrs['intent_label_names']) == label_names, f'{a.val_dir} labels differently'
            assert f['metadata'].attrs.get('phase', a.phase) == a.phase, f'{a.val_dir} is not a {a.phase} dataset'
        val_loaders['val'] = GpuBatches(IntentSequenceDataset(a.val_dir, **kw),
                                        torch.as_tensor(load_images(a.val_dir), device=device), 256, False, device)
    assert val_loaders, 'nothing to validate on: --val_frac 0 and no --val_dir'
    sel_key = f"{'val' if 'val' in val_loaders else 'val_in'}/{a.select}"
    print(f'{a.phase}: {len(train_eps)} train episodes ({len(train_ds)} chunks); held out {val_eps}'
          + (f'; validation set {a.val_dir} ({len(val_loaders["val"].frames)} chunks)' if a.val_dir else '')
          + f'; best checkpoint by {sel_key}')

    policy = IntentPolicy(label_names, intent_names, state_dim=train_ds.obs_dim, obs_fields=a.obs_fields,
                          obs_horizon=a.obs_horizon, chunk=a.chunk, hidden=a.hidden, dropout=a.dropout,
                          shift_pad=a.shift_pad, pretrained=a.pretrained and not a.init_encoder, framerate=train_ds.framerate,
                          phase=a.phase, aux_dim=6 if a.aux_weight else 0,
                          img_norm='none' if a.init_encoder else 'imagenet',
                          img_horizon=img_h, state_horizon=state_h, state_enc=a.state_enc).to(device)
    if a.init_encoder:
        policy.load_vision_from(a.init_encoder)
        print(f'ResNet from {a.init_encoder}' + (' (frozen)' if a.freeze_encoder else ''))
    if a.freeze_encoder:
        assert a.init_encoder, '--freeze_encoder needs --init_encoder'
        policy.vision.requires_grad_(False)
    aux_scale = None
    if a.aux_weight:            # per-dimension std of the displacement targets (training chunks, inside episodes)
        aux_scale = torch.as_tensor(train_ds.aux[train_ds.aux_mask].std(0), device=device).clamp_min(1e-6)
        print('aux displacement std (m, rad):', aux_scale.cpu().numpy().round(4))
    # state normalization from the training episodes' frames
    tr_frames = np.concatenate([np.arange(s, s + n) for s, n in
                                zip(np.r_[0, np.cumsum(train_ds.lengths)][train_eps], train_ds.lengths[train_eps])])
    policy.set_norm_stats(train_ds.obs[tr_frames].min(0), train_ds.obs[tr_frames].max(0))
    if a.init_ckpt:
        # fine-tune: the checkpoint's weights and the normalization they were trained against
        ck = torch.load(a.init_ckpt, map_location=device, weights_only=False)
        diff = {k: (v, policy.config.get(k)) for k, v in ck['config'].items()
                if k not in ('pretrained',) and policy.config.get(k) != v}
        assert not diff, f'{a.init_ckpt} config differs from this run (ckpt, run): {diff}'
        policy.load_state_dict(ck['model_state_dict'])
        lo, hi = policy.state_min.cpu().numpy(), policy.state_max.cpu().numpy()
        obs = train_ds.obs[tr_frames].astype(np.float32)
        print(f'Fine-tuning from {a.init_ckpt}: {((obs < lo) | (obs > hi)).any(1).mean():.2%} of training frames '
              f'fall outside its normalization range')

    counts = np.bincount(train_ds.labels[tr_frames], minlength=len(label_names)).astype(float)
    class_w = None
    if a.class_weight == 'sqrt':
        w = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1)), 0.)
        class_w = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32, device=device)
    print('train label frames:', {label_names[i]: int(c) for i, c in enumerate(counts) if c > 0})

    soft_q = None
    if a.loss == 'soft':
        soft_q, covered, tau = soft_targets(a.soft_sim, a.soft_key, a.soft_mass, label_names, counts > 0)
        soft_q = soft_q.to(device)
        np.save(ckpt_dir / 'soft_targets.npy', soft_q.cpu().numpy())
        print(f'soft targets from {a.soft_key} (tau {tau:.4g}); true-label mass per label:',
              {k: round(soft_q[label_names.index(k), label_names.index(k)].item(), 3) for k in covered})

    ema = EMAModel(parameters=policy.parameters(), power=a.ema_power)
    opt = torch.optim.AdamW([q for q in policy.parameters() if q.requires_grad], lr=a.lr, weight_decay=a.weight_decay)
    sched = get_scheduler('cosine', optimizer=opt, num_warmup_steps=len(loader),
                          num_training_steps=len(loader) * a.epochs)
    logger = setup_logger(use_wandb=a.use_wandb, project='realrobot-learning', name=a.name)
    logger.log_config({**policy.config, **{k: v for k, v in vars(a).items() if k not in policy.config}})
    (ckpt_dir / 'run.json').write_text(json.dumps(dict(args=vars(a), val_episodes=val_eps), indent=1))
    extra = {} if aux_scale is None else {'aux_scale': aux_scale.cpu()}

    best, step = np.inf, 0
    pbar = tqdm(range(a.epochs))
    for epoch in pbar:
        policy.train()
        ep_loss = []
        for b in loader:
            loss, parts = losses(policy, b, a, class_w, aux_scale, soft_q)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step(); sched.step(); ema.step(policy.parameters())
            step += 1; ep_loss.append(loss.item())
            if step % a.log_interval == 0:
                logger.log({'train/loss': loss.item(), **{f'train/{k}': v.item() for k, v in parts.items()},
                            'train/lr': sched.get_last_lr()[0], 'train/epoch': epoch}, step=step)
        ema_policy = copy.deepcopy(policy)
        ema.copy_to(ema_policy.parameters())
        metrics, confs = {}, {}
        for name, vl in val_loaders.items():
            m, confs[name] = validate(ema_policy, vl, device, prefix=name)
            metrics.update(m)
        conf = confs['val' if 'val' in confs else 'val_in']
        logger.log({**metrics, 'val/epoch': epoch}, step=step)
        pre = sel_key.split('/')[0]
        pbar.set_postfix(loss=f'{np.mean(ep_loss):.3f}', ce0=f"{metrics[f'{pre}/ce0']:.3f}",
                         iacc0=f"{metrics[f'{pre}/intent_acc0']:.2f}", xsign=f"{metrics[f'{pre}/x_sign_acc0']:.2f}",
                         xflip=f"{metrics[f'{pre}/x_mirror_flip0']:.2f}")
        if metrics[sel_key] < best:
            best = metrics[sel_key]
            save(ema_policy, ckpt_dir / 'ckpt_best.pth', epoch=epoch, metrics=metrics, intent_confusion=conf.cpu(), **extra)
        if epoch % a.save_interval == 0:
            save(ema_policy, ckpt_dir / f'ckpt_ep_{epoch}.pth', epoch=epoch, metrics=metrics, **extra)
    save(ema_policy, ckpt_dir / 'ckpt_final.pth', epoch=a.epochs - 1, metrics=metrics, intent_confusion=conf.cpu(), **extra)
    print(f'best {sel_key} {best:.3f}; final {json.dumps({k: round(v, 3) for k, v in metrics.items()})}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Intent policy training (one phase)')
    p.add_argument('--phase', required=True, choices=['pickup', 'insert'])
    p.add_argument('--data_dir', required=True, help='phase dataset with intent fields (split_dataset.py --intents)')
    p.add_argument('--ckpt_dir', default='../ckpts')
    p.add_argument('--name', default=None, help='run name (default: intent-<phase>)')
    p.add_argument('--obs_fields', nargs='+', default=['pose', 'gripper_width'],
                   help="state fields; 'force', or 'log_stiffness target_offset' (the controller's K and spring offset)")
    p.add_argument('--obs_horizon', type=int, default=1, help='frames of images + state history')
    p.add_argument('--img_horizon', type=int, default=None, help='images seen (default --obs_horizon)')
    p.add_argument('--state_horizon', type=int, default=None,
                   help='states seen, 1 / framerate apart (default --obs_horizon)')
    p.add_argument('--state_enc', default='flat', choices=['flat', 'conv'],
                   help='state history embedding: MLP over the flattened history, or StateHistoryEncoder')
    p.add_argument('--chunk', type=int, default=16, help='future labels predicted per step')
    p.add_argument('--done_steps', type=int, default=None, help='last frames of an episode labelled done (default: --chunk)')
    p.add_argument('--pad_end', action=argparse.BooleanOptionalAction, default=True,
                   help='chunks start at every frame, padded past the episode end (IntentSequenceDataset)')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--shift_pad', type=int, default=8, help='random-shift augmentation [px of 128]; 0 = off')
    p.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                   help='ImageNet ResNet18 initialization')
    p.add_argument('--init_encoder', default=None,
                   help="DiffusionPolicy checkpoint whose ResNet initializes this one (implies unnormalized images, "
                        "overrides --pretrained)")
    p.add_argument('--freeze_encoder', action='store_true', help='with --init_encoder: keep the ResNet fixed')
    p.add_argument('--init_ckpt', default=None,
                   help='IntentPolicy checkpoint to fine-tune (same architecture and labels); keeps its normalization')
    p.add_argument('--class_weight', default='none', choices=['none', 'sqrt'],
                   help='cross-entropy class weights: none, or 1 / sqrt(train frames)')
    p.add_argument('--loss', default='flat', choices=['flat', 'hier', 'soft', 'soft_frame'],
                   help='flat: cross-entropy over intent[arg] labels; hier: -log P(intent) - arg_weight log P(arg | intent); '
                        'soft: cross-entropy against similarity-smoothed targets (--soft_*); soft_frame: per-frame '
                        'targets (--soft_frames, --soft_lambda)')
    p.add_argument('--soft_frames', default=None, help='--loss soft_frame: (n_frames, n_labels) .npy aligned with --data_dir')
    p.add_argument('--soft_lambda', type=float, default=0.5, help='--loss soft_frame: weight of the per-frame distribution')
    p.add_argument('--soft_sim', default=None, help='--loss soft: label similarity npz (intent-similarity/analyze.py)')
    p.add_argument('--soft_key', default='M_rate', help="--loss soft: matrix in --soft_sim, or 'uniform'")
    p.add_argument('--soft_mass', type=float, default=0.75, help='--loss soft: mean target probability of the true label')
    p.add_argument('--arg_weight', type=float, default=0.5, help='--loss hier: weight of the argument term')
    p.add_argument('--aux_weight', type=float, default=0.,
                   help='weight of the auxiliary target-displacement regression (0 = off)')
    p.add_argument('--label_smoothing', type=float, default=0.05)
    p.add_argument('--done_weight', type=float, default=1.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--ema_power', type=float, default=0.75)
    p.add_argument('--val_frac', type=float, default=0.1, help='episodes of --data_dir held out (val_in/); 0 = none')
    p.add_argument('--val_episodes', type=int, nargs='+', default=None,
                   help='explicit held-out episode indices of --data_dir (overrides --val_frac)')
    p.add_argument('--val_dir', default=None,
                   help='separate validation dataset of the same phase (val/), e.g. another day; selects ckpt_best')
    p.add_argument('--select', default='ce0', choices=['ce0', 'intent_ce0', 'sign_err0'],
                   help='metric ckpt_best minimizes; sign_err0 = 1 - mean balanced x / y direction-sign accuracy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--use_wandb', action='store_true')
    p.add_argument('--log_interval', type=int, default=10)
    p.add_argument('--save_interval', type=int, default=20)
    a = p.parse_args(argv)
    a.name = a.name or f'intent-{a.phase}'
    return a


if __name__ == '__main__':
    args = parse_args()
    torch.manual_seed(args.seed)
    train(args)
