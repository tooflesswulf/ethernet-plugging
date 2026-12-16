"""
Datasets labelled with operator intents: every frame of the demos gets the discrete intent and
the intent[arg] label of ~/analysis/primitive-axes/intents_lib.py (label_intents, the offline
labeller and source of truth; robot/intents.py is its online port).

    python scripts/intent_dataset.py \\
        --source ../data/ethernet-impedance --source ../data/ethernet-impedance-v2 \\
        --source ../data/ethernet-impedance-v3 --output ../data/ethernet-impedance-v1v2v3-intent_dataset

Frames come from the already-processed `<raw>_dataset` of each source (scripts/rawdata_to_dataset.py),
whose frame k was sampled at t = (k + 1) / framerate on the rawdata.h5 clock -- nothing is
resampled and no images are rewritten; image paths are stored absolute, as split_dataset.py does,
so the source dataset directories must stay where they are. Episodes are matched to
`<raw>/episode*` in sorted order (as rawdata_to_dataset.py lists them) and checked by length.

The labeller runs on each rawdata.h5 at 100 Hz; a frame takes the label of the last 10 ms sample
at or before its time, as rawdata_to_dataset.py samples every other field. New per-frame fields:
    intent          int, index into metadata attr intent_names: 'scripted' (move_to_port and the
                    unplug, not intents: the phase machinery runs them), the 8 vocabulary intents,
                    then the rare extras (press, rotate)
    intent_label    int, index into metadata attr intent_label_names: 'scripted', then
                    robot/intents.py VOCABULARY + EXTRA (the primitive-teleop labels), then
                    press[up | down] (offline only)
    contact         bool, z-force contact (latched until force mode ends)
plus metadata/source (dataset/episode per episode) and attrs intent_labeller / intent_labeller_md5.
--vocab <json> (a robot/intents.py vocabulary file, e.g. robot/vocab_taps.json for intents_lib_taps.py's
slide[wait]) takes intent_label_names from its 'vocabulary' instead: 'scripted', the vocabulary, then the
offline-only labels; attrs intent_vocab / intent_vocab_md5 record it.
All other per-frame fields common to every source are copied.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys

import h5py
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot.intents import VOCABULARY, EXTRA     # noqa: E402

GRIP_RANGE_ATTR = 'grip_width_range'   # agent/dataset/sequence.py
SCRIPTED = 'scripted'
OFFLINE_LABELS = ['press[up]', 'press[down]']    # intents_lib only: setpoint changes in contact


def load_labeller(path):
    spec = importlib.util.spec_from_file_location('intents_lib', path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


def frame_count(raw_h5, framerate):
    """Frames rawdata_to_dataset.py makes from this episode (its sample_times)."""
    with h5py.File(raw_h5, 'r') as f:
        tf = max(f['robot_obs/time'][-1], f['gripper_obs/time'][-1], f['camera_obs/time'][-1])
    return len(np.arange(1 / framerate, tf, 1 / framerate))


def label_frames(lib, raw_h5, n, framerate):
    """(label, intent, contact) per frame k, from the labeller's 10 ms sample at or before t = (k + 1) / framerate."""
    sig = lib.load_signals(str(raw_h5))
    df = lib.label_intents(sig)
    t = np.arange(1, n + 1) / framerate - sig['T0']          # frame times on the labeller's clock (s from T0)
    i = np.clip(np.searchsorted(sig['t'], t, side='right') - 1, 0, len(df) - 1)
    return df['label'].to_numpy()[i], df['intent'].to_numpy()[i], df['contact'].to_numpy()[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--source', action='append', required=True,
                    help='raw demo directory (episode*/rawdata.h5); its <source>_dataset must exist. Repeatable.')
    ap.add_argument('--output', required=True, help='output dataset directory')
    ap.add_argument('--labeller', default=os.path.expanduser('~/analysis/primitive-axes/intents_lib.py'))
    ap.add_argument('--vocab', default=None,
                    help='vocabulary file (robot/intents.py Prototypes) whose label list replaces VOCABULARY + EXTRA')
    a = ap.parse_args()

    lib = load_labeller(a.labeller)
    md5 = hashlib.md5(Path(a.labeller).read_bytes()).hexdigest()
    intent_names = [SCRIPTED] + list(lib.INTENTS) + list(lib.EXTRA)
    if a.vocab:
        vocab = json.loads(Path(a.vocab).read_text())['vocabulary']
        label_names = [SCRIPTED] + [x for x in vocab if x not in OFFLINE_LABELS] + OFFLINE_LABELS
    else:
        label_names = [SCRIPTED] + VOCABULARY + EXTRA + OFFLINE_LABELS
    intent_idx = {k: i for i, k in enumerate(intent_names)}
    label_idx = {k: i for i, k in enumerate(label_names)}

    # every source dataset's per-frame fields (first dim = its total frames), less the images
    srcs = []
    for s in a.source:
        raw = Path(s).expanduser().resolve()
        ds = raw.parent / (raw.name + '_dataset')
        with h5py.File(ds / 'dataset.h5', 'r') as f:
            total = int(f['metadata/length'][:].sum())
            assert f['images'].attrs['stored_as'] == 'filepath', f'{ds}: h5 images not supported'
            fields = {k for k, v in f.items() if isinstance(v, h5py.Dataset) and v.shape[:1] == (total,)} - {'images'}
            srcs.append((raw, ds, fields))
    fields = sorted(set.intersection(*[fl for *_, fl in srcs]))
    dropped = set.union(*[fl for *_, fl in srcs]) - set(fields)
    if dropped:
        print(f"Warning: fields not in every source are dropped: {', '.join(sorted(dropped))}")

    out = {k: [] for k in fields + ['images', 'intent', 'intent_label', 'contact']}
    meta, sources, framerate, widths, unknown = {}, [], None, [], {}
    for raw, ds, _ in srcs:
        eps = sorted(p for p in raw.iterdir() if p.name.startswith('episode'))
        with h5py.File(ds / 'dataset.h5', 'r') as f:
            fr = float(f['metadata'].attrs['framerate'])
            assert framerate in (None, fr), f'{ds}: framerate {fr}, expected {framerate}'
            framerate = fr
            lengths = f['metadata/length'][:]
            assert len(lengths) == len(eps), f'{ds}: {len(lengths)} episodes, {raw} has {len(eps)}'
            w = f['gripper_width'][:]          # range of the full source (split_dataset.grip_width_range)
            widths.append(f['metadata'].attrs[GRIP_RANGE_ATTR] if GRIP_RANGE_ATTR in f['metadata'].attrs
                          else [w.min(), w.max()])
            data = {k: f[k][:] for k in fields}
            images = [p.decode() for p in f['images'][:]]
            for k, v in f['metadata'].items():
                if isinstance(v, h5py.Dataset):
                    meta.setdefault(k, []).append(v[:])
        starts = np.r_[0, np.cumsum(lengths)]
        for e, ep in enumerate(tqdm(eps, desc=raw.name)):
            n = int(lengths[e])
            assert frame_count(ep / 'rawdata.h5', framerate) == n, f'{ep}: frame count differs from {ds} episode {e}'
            lab, intent, contact = label_frames(lib, ep / 'rawdata.h5', n, framerate)
            for x in set(lab) - set(label_idx):
                unknown[x] = unknown.get(x, 0) + 1
            sl = slice(starts[e], starts[e + 1])
            for k in fields:
                out[k].append(data[k][sl])
            out['images'] += [str(ds / p) if not Path(p).is_absolute() else p for p in images[sl]]
            out['intent'].append(np.array([intent_idx[x] for x in intent], np.int16))
            out['intent_label'].append(np.array([label_idx.get(x, -1) for x in lab], np.int16))
            out['contact'].append(contact.astype(bool))
            sources.append(f'{raw.name}/{ep.name}')
    if unknown:
        raise ValueError(f'labels outside intent_label_names (episodes with them): {unknown}')

    # per-episode metadata common to every source
    common = {k: v for k, v in meta.items() if len(v) == len(srcs)}
    if len(common) < len(meta):
        print(f"Warning: metadata not in every source is dropped: {', '.join(sorted(set(meta) - set(common)))}")

    outdir = Path(a.output).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    with h5py.File(outdir / 'dataset.h5', 'w') as f:
        f.create_dataset('num_episodes', data=len(sources))
        for k in fields + ['intent', 'intent_label', 'contact']:
            f.create_dataset(k, data=np.concatenate(out[k], axis=0))
        f.create_dataset('images', data=out['images'], dtype=h5py.string_dtype())
        f['images'].attrs['stored_as'] = 'filepath'
        g = f.create_group('metadata')
        for k, v in common.items():
            g.create_dataset(k, data=np.concatenate(v, axis=0))
        g.create_dataset('source', data=sources, dtype=h5py.string_dtype())
        g.attrs['framerate'] = framerate
        g.attrs[GRIP_RANGE_ATTR] = [float(min(w[0] for w in widths)), float(max(w[1] for w in widths))]
        g.attrs['intent_names'] = intent_names
        g.attrs['intent_label_names'] = label_names
        g.attrs['intent_labeller'] = str(Path(a.labeller).resolve())
        g.attrs['intent_labeller_md5'] = md5
        if a.vocab:
            g.attrs['intent_vocab'] = str(Path(a.vocab).resolve())
            g.attrs['intent_vocab_md5'] = hashlib.md5(Path(a.vocab).read_bytes()).hexdigest()

    intent = np.concatenate(out['intent']); label = np.concatenate(out['intent_label'])
    print(f'{len(sources)} episodes, {len(intent)} frames -> {outdir / "dataset.h5"}')
    for i, k in enumerate(intent_names):
        print(f'  {k:10s} {np.mean(intent == i):6.1%}')
    used = np.bincount(label, minlength=len(label_names))
    print(f'  {np.sum(used[1:] > 0)} of {len(label_names) - 1} intent labels occur')


if __name__ == '__main__':
    main()
