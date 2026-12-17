"""
Data for DAgger on insert intent classifiers (agent/eval/dagger_intents.py --dagger override), shared by
train_dagger_intents.py (offline) and train_dagger.py (online, on the robot computer).

A bundle (scripts/export_dagger_bundle.py) holds everything the loop needs besides the recordings, so it runs where
the robot logs are written:
    bundle.json             the base run's training arguments (run.json), its held-out demos, label names
    demo/                   the base run's demo dataset, images pre-resized to 128 px (paths relative), soft targets
    kernel_meta.npy         the demo soft targets' per-mode label columns and widths (kernel_targets.py)
    vocab.json              the prototypes the kernel targets are over
    lib/                    the labeller (intents_lib.py, intents_lib_taps.py) and kernel_targets.py
    base.pth                the base checkpoint

An episode record (make_record) is what training needs from one DAgger episode, written next to it as
<episode>/dagger_record/: record.npz (per frame of the insert window: the dataset fields, label, intent, contact,
soft target, operator flag) and the window's frames at 128 px. The window runs from the insert start +
INSERT_MARGIN_S to the seat + seated_steps frames, as split_dataset.py --insert_end seated cuts the demos. The seat
is not the claim: in override mode the policy can only claim --release_s after the operator lets go, and the plug
has usually sat seated for 0.5-2 s by then; those frames would be labelled not done while identical ones after
the claim are done. So the seat is where TCP z reached the height of the confirmed claim (within SEAT_TOL_MM) and
stayed there until the claim; frames
where the operator had control get the taps labeller's label and kernel targets from the executed command, frames
where the policy drove get 'scripted' (no label loss) but keep their done label.
end='network' (for full-insert classifiers, whose done is the network coming up) runs the window on to the network:
through the confirm wait and eval_seated's scripted push, both 'scripted' (the operator does not steer after the
claim), into <episode>/dagger_record_network/. With a bundle whose vocabulary has scripts/seated_vocab.py's seated[..]
labels, operator frames from the seat on are relabelled as seated_vocab does to the demos, and get the kernel
targets of the 'seated' mode.
"""
import importlib.util
import json
import os
import pathlib
import shutil

import h5py
import numpy as np
import torch
from PIL import Image

from agent.dataset.sequence import IMAGE_SIZE
from agent.utils.robot_utils import INSERT_MARGIN_S
from scripts.seated_vocab import has_seated, seated_label

FIELDS = ['pose', 'force', 'gripper_width', 'gripper_force', 'target_pose', 'stiffness', 'damping', 'mass']
LABEL_FIELDS = ['intent_label', 'intent', 'contact']
GRIP_META = ['grip_width_mm', 'grip_force_n', 'grip_speed_mmps', 'grip_pullback_mm']
GRIP_STATS = [10., 40., 50., 10.]       # eval_intents' teleop gripper settings (teleoperation.py)
RECORD_VERSION = 2              # 2: the window ends at the seat (z), not at the claim
RECORD_DIRS = {'seat': 'dagger_record', 'network': 'dagger_record_network'}     # make_record's end -> record dir
SEAT_TOL_MM = 0.5               # the seat: where z comes within this of the confirmed height, to stay until the claim


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resize(img):
    """RGB uint8 (H, W, 3) -> (IMAGE_SIZE, IMAGE_SIZE, 3), as StitchedSequenceDataset.getimage / load_images."""
    return np.asarray(Image.fromarray(np.asarray(img)).resize((IMAGE_SIZE, IMAGE_SIZE)))


# ============================================================ bundle
def export_bundle(base_dir, out, labeller, kernel_targets):
    """Write a bundle (module docstring) from a trained checkpoint dir whose run used --loss soft_frame."""
    base_dir, out = pathlib.Path(base_dir), pathlib.Path(out)
    run_json = json.load(open(base_dir / 'run.json'))
    run = run_json['args']
    assert run['loss'] == 'soft_frame', f'{base_dir} was not trained on per-frame soft targets'
    demo = pathlib.Path(run['data_dir'])
    (out / 'demo' / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'lib').mkdir(exist_ok=True)
    with h5py.File(demo / 'dataset.h5', 'r') as f, h5py.File(out / 'demo' / 'dataset.h5', 'w') as g:
        paths = [p.decode() for p in f['images'][:]]
        rel = []
        for i, p in enumerate(paths):
            r = f'images/{i:06d}.png'
            dst = out / 'demo' / r
            if not dst.exists():
                Image.fromarray(resize(Image.open(p if os.path.isabs(p) else demo / p))).save(dst)
            rel.append(r)
        for k in f.keys():
            if k not in ('images', 'metadata'):
                g.create_dataset(k, data=f[k][()])
        g.create_dataset('images', data=rel, dtype=h5py.string_dtype())
        g['images'].attrs['stored_as'] = 'filepath'
        md = g.create_group('metadata')
        for k, v in f['metadata'].items():
            md.create_dataset(k, data=v[()])
        for k, v in f['metadata'].attrs.items():
            md.attrs[k] = v
        vocab = str(f['metadata'].attrs['intent_vocab'])
        names = [str(x) for x in f['metadata'].attrs['intent_label_names']]
        intent_names = [str(x) for x in f['metadata'].attrs['intent_names']]
        framerate = float(f['metadata'].attrs['framerate'])
    shutil.copy(run['soft_frames'], out / 'demo' / 'soft_frames.npy')
    shutil.copy(run['soft_frames'].replace('_post_kernel.npy', '_kernel_meta.npy'), out / 'kernel_meta.npy')
    shutil.copy(vocab, out / 'vocab.json')
    labeller = pathlib.Path(labeller)
    for p in {labeller, labeller.with_name('intents_lib.py')}:
        shutil.copy(p, out / 'lib' / p.name)
    shutil.copy(kernel_targets, out / 'lib' / 'kernel_targets.py')
    shutil.copy(base_dir / 'ckpt_best.pth', out / 'base.pth')
    json.dump(dict(run=run, val_episodes=run_json['val_episodes'], labeller=labeller.name, names=names,
                   intent_names=intent_names, framerate=framerate, base=str(base_dir.resolve())),
              open(out / 'bundle.json', 'w'), indent=1)
    return out


class Bundle:
    def __init__(self, path):
        self.path = pathlib.Path(path).resolve()
        b = json.load(open(self.path / 'bundle.json'))
        self.run, self.demo_val = b['run'], b['val_episodes']
        self.names, self.intent_names, self.framerate = b['names'], b['intent_names'], b['framerate']
        self.demo = self.path / 'demo'
        self.base_ckpt = self.path / 'base.pth'
        self.km = np.load(self.path / 'kernel_meta.npy', allow_pickle=True).item()
        self.protos = json.load(open(self.path / 'vocab.json'))['labels']
        self.lib = load_module('labeller', self.path / 'lib' / b['labeller'])
        self.kt = load_module('kernel_targets', self.path / 'lib' / 'kernel_targets.py')
        with h5py.File(self.demo / 'dataset.h5', 'r') as f:
            lab = f['intent_label'][:]
        # demo label frequency per mode, for the kernel targets' tie groups (zero-twist holds)
        self.freq = {(mname, u): int((lab == u).sum()) for mname, m in self.km['meta'].items() for u in m['use']}
        self.scripted = self.names.index('scripted')


# ============================================================ episode records
def episode_status(ep, end='seat'):
    """None if the episode can be recorded, else why not."""
    ep = pathlib.Path(ep)
    if not all((ep / f).exists() for f in ('rawdata.h5', 'phases.json', 'dagger.npz')):
        return 'incomplete'
    j = json.load(open(ep / 'phases.json'))
    if not any(g.get('answer') == 'seated' for g in j.get('gate', [])):
        return 'no accepted seated claim'
    if end == 'network' and not any(p.get('end') == 'network' for p in j['phases']):
        return 'the network never came up'
    return None


def kernel_rows(x, lab, mode, bundle):
    """Kernel targets (kernel_targets.py --cmd corpus) for commands x (n, 6), operator labels and modes, with the
    bundle's per-mode label columns and widths; rows whose label is not a column of its mode, or without a command,
    stay one-hot."""
    names, km, kt = bundle.names, bundle.km, bundle.kt
    post = np.eye(len(names), dtype=np.float32)[lab]
    use_all, X_all = kt.proto_matrix(names, bundle.protos, km['w_scale'])
    for mname, m in km['meta'].items():
        use, tau = list(m['use']), m['tau']
        rows = np.where((mode == mname) & np.isin(lab, use) & ~np.isnan(x[:, 0]))[0]
        if not len(rows):
            continue
        X = X_all[[use_all.index(u) for u in use]]
        xs = x[rows].copy()
        if mname in ('zforce', 'seated'):
            xs[:, 2] = 0.
        groups = {}
        for j, k in enumerate(tuple(np.round(r, 6)) for r in X):
            groups.setdefault(k, []).append(j)
        qr = kt.responsibilities(xs, X[[g[0] for g in groups.values()]], tau)
        opj = np.array([use.index(l) for l in lab[rows]])
        q = np.zeros((len(rows), len(use)))
        for gi, g in enumerate(groups.values()):
            top = max(g, key=lambda j: bundle.freq.get((mname, use[j]), 0))
            q[np.arange(len(rows)), np.where(np.isin(opj, g), opj, top)] += qr[:, gi]
        post[rows] = 0
        post[np.ix_(rows, use)] = q
    return post


def make_record(ep, bundle, seated_steps=16, force=False, end='seat'):
    """<ep>/dagger_record/ (end 'seat') or <ep>/dagger_record_network/ (module docstring); returns its directory, or
    None with the reason printed."""
    from scripts.rawdata_to_dataset import proc_h5
    ep = pathlib.Path(ep)
    out = ep / RECORD_DIRS[end]
    if (out / 'record.npz').exists() and not force:
        z = np.load(out / 'record.npz')
        # records hold label indices: reuse one only with the same label list (version 2 seat records predate it)
        same_names = (list(z['label_names']) == bundle.names if 'label_names' in z
                      else end == 'seat' and not has_seated(bundle.names))
        if int(z['version']) == RECORD_VERSION and int(z['seated_steps']) == seated_steps and same_names:
            return out
    why = episode_status(ep, end)
    if why:
        print(f'  {ep.name}: not recorded ({why})')
        return None
    lib, fr = bundle.lib, bundle.framerate
    j = json.load(open(ep / 'phases.json'))
    d = np.load(ep / 'dagger.npz')
    t0 = next(p['t_start'] for p in j['phases'] if p['phase'] == 'insert') + INSERT_MARGIN_S
    t_claim = next(g['t'] for g in j['gate'] if g.get('answer') == 'seated')
    data = proc_h5(ep / 'rawdata.h5', framerate=fr)
    tf = (np.arange(len(data.images)) + 1) / fr                        # rawdata_to_dataset's sample times
    z = np.asarray(data.poses)[:, 2] * 1e3
    c = int(np.searchsorted(tf, t_claim))                              # first frame at or after the claim
    z_seat = np.median(z[c:c + seated_steps])                          # the confirmed height (the claim's hold)
    k = c
    while k > 0 and tf[k - 1] >= t0 and abs(z[k - 1] - z_seat) < SEAT_TOL_MM:
        k -= 1
    t_seat = tf[k]
    if end == 'network':
        t_end = next(p['t_end'] for p in j['phases'] if p.get('end') == 'network')
    else:
        t_end = t_seat + seated_steps / fr
    idx = np.where((tf >= t0) & (tf < t_end))[0]
    t = tf[idx]
    i = np.clip(np.searchsorted(d['t_raw'], t, side='right') - 1, 0, len(d['t_raw']) - 1)
    human = d['human'][i] & (t >= d['t_raw'][0])
    if end == 'network':
        human &= t < t_claim            # dagger.npz ends at the claim; after it the gate and the scripted push run
    sig = lib.load_signals(str(ep / 'rawdata.h5'))
    df = lib.label_intents(sig)
    tl = df['t'].to_numpy()
    k = np.clip(np.searchsorted(tl, t - sig['T0'], side='right') - 1, 0, len(df) - 1)
    lab_name = np.where(human, df['label'].to_numpy()[k], 'scripted').astype(object)
    mode = df['mode'].to_numpy()[k].astype(object)
    if has_seated(bundle.names):
        after = t >= t_seat
        lab_name[human & after] = [seated_label(x) for x in lab_name[human & after]]
        mode[after & (mode == 'zforce')] = 'seated'
    unknown = set(lab_name) - set(bundle.names)
    assert not unknown, f'{ep}: labels outside the dataset vocabulary: {unknown}'
    lab = np.array([bundle.names.index(x) for x in lab_name])
    U = df[[f'u_{c}' for c in ('x', 'y', 'z', 'rx', 'ry', 'rz')]].to_numpy() * bundle.kt.FULL_STICK
    x = np.full((len(t), 6), np.nan)
    ahead = bundle.km['ahead'] / fr
    for r in np.where(human)[0]:
        sel = (tl >= t[r] - sig['T0']) & (tl < t[r] - sig['T0'] + ahead)
        if sel.sum() >= 3:
            x[r] = np.median(U[sel], 0)
    x[:, 3:] *= bundle.km['w_scale']
    soft = kernel_rows(x, lab, mode, bundle)
    out.mkdir(exist_ok=True)
    for n, r in enumerate(idx):
        Image.fromarray(resize(data.images[r])).save(out / f'{n:05d}.png')
    np.savez(out / 'record.npz', version=RECORD_VERSION, seated_steps=seated_steps, end=end, label_names=bundle.names,
             t=t, human=human, soft=soft,
             intent_label=lab, intent=np.array([bundle.intent_names.index(x.split('[')[0]) for x in lab_name]),
             contact=df['contact'].to_numpy()[k].astype(bool) & human,
             pose=np.asarray(data.poses)[idx], force=np.asarray(data.forces)[idx],
             gripper_width=np.asarray(data.gripper_widths)[idx], gripper_force=np.asarray(data.gripper_forces)[idx],
             target_pose=data.target_poses[idx], stiffness=data.stiffness[idx], damping=data.damping[idx],
             mass=data.mass[idx], id=int(ep.name.removeprefix('episode')), t_start=t0, t_seat=t_seat, t_claim=t_claim,
             t_end=t_end, source=f'dagger:{ep.parent.parent.name}/{ep.parent.name}')
    print(f'  {ep.name}: recorded {len(idx)} frames to the {end}, operator {human.sum()} ({human.mean():.0%}); '
          f'seated {t_claim - t_seat:.2f} s before the claim')
    return out


# ============================================================ datasets
def build_dataset(bundle, records, out_dir, repeat=3, held=()):
    """Bundle demos + records (dagger_record dirs) -> out_dir/dataset.h5 and soft_frames.npy. Records in `held`
    (dirs) are held out; the others are added repeat times more. Returns (soft_frames path, held-out episode
    indices: the bundle's demos and the held records)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    held = {pathlib.Path(h).resolve() for h in held}
    with h5py.File(bundle.demo / 'dataset.h5', 'r') as f:
        n_demo = int(f['num_episodes'][()])
        cols = {k: [f[k][:]] for k in FIELDS + LABEL_FIELDS}
        images = [str(bundle.demo / p.decode()) for p in f['images'][:]]
        meta = {k: [f[f'metadata/{k}'][:]] for k in ['length', 'id', 't_start', 't_end'] + GRIP_META}
        sources = [s.decode() for s in f['metadata/source'][:]]
        attrs = dict(f['metadata'].attrs)
    soft = [np.load(bundle.demo / 'soft_frames.npy')]
    recs = [pathlib.Path(r).resolve() for r in records]
    order = [(r, r in held) for r in recs] + [(r, False) for r in recs if r not in held for _ in range(repeat)]
    val, n = list(bundle.demo_val), n_demo
    for r, is_held in order:
        z = np.load(r / 'record.npz')
        for k in cols:
            cols[k].append(z[k])
        L = len(z['t'])
        images += [str(r / f'{i:05d}.png') for i in range(L)]
        soft.append(z['soft'])
        for k in ('id', 't_start', 't_end'):
            meta[k].append(np.array([z[k]]))
        meta['length'].append(np.array([L]))
        for k, v in zip(GRIP_META, GRIP_STATS):
            meta[k].append(np.array([v]))
        sources.append(str(z['source']))
        if is_held:
            val.append(n)
        n += 1
    with h5py.File(out_dir / 'dataset.h5', 'w') as f:
        f.create_dataset('num_episodes', data=n)
        for k, v in cols.items():
            f.create_dataset(k, data=np.concatenate(v))
        f.create_dataset('images', data=images, dtype=h5py.string_dtype())
        f['images'].attrs['stored_as'] = 'filepath'
        g = f.create_group('metadata')
        for k, v in meta.items():
            g.create_dataset(k, data=np.concatenate(v))
        g.create_dataset('source', data=sources, dtype=h5py.string_dtype())
        for k, v in attrs.items():
            g.attrs[k] = v
    np.save(out_dir / 'soft_frames.npy', np.concatenate(soft).astype(np.float32))
    return out_dir / 'soft_frames.npy', sorted(val)


def train_argv(bundle, data_dir, soft_path, val, name, ckpt_dir, init_ckpt=None, epochs=None):
    """train_intent.py arguments: the bundle's base run with this data, held-out split and (optional) init."""
    run = bundle.run
    argv = ['--phase', run['phase'], '--data_dir', str(data_dir), '--ckpt_dir', str(ckpt_dir), '--name', name,
            '--soft_frames', str(soft_path), '--val_episodes', *map(str, val)]
    skip = {'phase', 'data_dir', 'ckpt_dir', 'name', 'soft_frames', 'val_episodes', 'val_dir', 'init_ckpt',
            'init_encoder', 'freeze_encoder', 'use_wandb'}
    for k, v in run.items():
        if k in skip or v is None:
            continue
        if k == 'epochs' and epochs:
            v = epochs
        if v is False:
            if k in ('pretrained', 'pad_end'):
                argv.append(f'--no-{k}')
        elif v is True:
            argv.append(f'--{k}')
        elif isinstance(v, list):
            argv += [f'--{k}', *map(str, v)]
        else:
            argv += [f'--{k}', str(v)]
    if init_ckpt:
        argv += ['--init_ckpt', str(init_ckpt)]
    return argv


# ============================================================ the check before a model goes on the robot
@torch.no_grad()
def done_check(ckpt, data_dir, episodes, device='cuda', images=None):
    """On `episodes` of data_dir: done at chunk step 0 on the done frames (the last chunk of each episode: the
    confirmed seat) and on the others (the share above 0.5: claims where none should be), the share of not-done
    frames whose steps 8-15 average above 0.5 (claims under the default chunk blending), and the label cross-entropy
    against the soft targets on labelled frames. Per group: 'demo' and 'dagger' (metadata/source)."""
    from agent.model.intent_policy import IntentPolicy
    from agent.pretrain.train_intent import GpuBatches, IntentSequenceDataset, load_images
    data_dir = pathlib.Path(data_dir)
    pol = IntentPolicy.from_checkpoint(ckpt, device).eval()
    images = torch.as_tensor(load_images(data_dir), device=device) if images is None else images
    soft = torch.as_tensor(np.load(data_dir / 'soft_frames.npy'))
    with h5py.File(data_dir / 'dataset.h5', 'r') as f:
        src = [s.decode() for s in f['metadata/source'][:]]
        labels = f['intent_label'][:]
    out = {}
    for grp in ('demo', 'dagger'):
        eps = [e for e in episodes if src[e].startswith('dagger:') == (grp == 'dagger')]
        if not eps:
            continue
        ds = IntentSequenceDataset(data_dir, episodes=eps, obs_fields=pol.config['obs_fields'],
                                   cond_steps=pol.obs_horizon, img_cond_steps=max(pol.img_horizon, 1),
                                   horizon_steps=pol.chunk, pad_end=True, device='cpu')
        fr, end = np.asarray(ds.indices)[:, 0], np.asarray(ds.indices)[:, 2]
        P, D0, Dl = [], [], []
        for b in GpuBatches(ds, images, 256, False, device):
            p, d = pol.predict(b['cond'])
            P.append(p[:, 0].cpu()); D0.append(d[:, 0].cpu()); Dl.append(d[:, 8:].mean(1).cpu())
        P, D0, Dl = torch.cat(P), torch.cat(D0).numpy(), torch.cat(Dl).numpy()
        seat = fr >= end - pol.chunk
        lab = torch.as_tensor(labels[fr])
        m = lab != pol.label_names.index('scripted')
        ce = -(soft[fr][m] * P[m].clamp_min(1e-9).log()).sum(1).mean().item() if m.any() else float('nan')
        out[grp] = dict(episodes=len(eps), done_seat=float(D0[seat].mean()), false_step0=float((D0[~seat] > .5).mean()),
                        false_blend=float((Dl[~seat] > .5).mean()), label_ce=ce)
    return out
