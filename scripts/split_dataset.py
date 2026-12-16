"""
Split teleoperation episodes into a PICKUP and an INSERT dataset, dropping the scripted
motions in between (teleoperation.py), for agent/eval/eval_split.py:

    pickup     teleop: start of episode -> DpadDown (operator triggers move_to_port)
    transport  scripted: move_relative up 2 cm, move_to(port_pose)         (dropped)
    insert     teleop: transport done -> network up (teleop autodetects the plug)
    unplug     scripted: unplug_and_release                                (dropped)

Segment boundaries come from each episode's rawdata.h5: the first DpadDown press, the
end of transport (the scripted stiffness, fdcc.toml [scripted], is restored when the
last MotionStep converges), and the first network_status = True. Frames come from the
already-processed `<raw>_dataset` (scripts/rawdata_to_dataset.py), whose frame k was
sampled at t = (k + 1) / framerate on the rawdata.h5 clock -- nothing is resampled and
no images are rewritten; image paths are stored absolute, as concat_datasets.py does,
so the source dataset directories must stay where they are.

Episodes recorded by agent/eval/eval_splits.py or eval_residual.py (e.g. the insert DAgger
rollouts of experiments/dagger_insert.py) carry the boundaries in phases.json instead: the
end of pickup, the start of insert (transport done) and its end, kept if it ended on the
network; an insert where the policy commanded the gripper open before the network came up
(the plug seated, the link not up yet) ends just before that command instead. Other
episodes without the scripted markers (e.g. DAgger rollouts from
teleoperation_rl.py) are skipped with a warning. --phases insert writes only the insert
dataset (the pickups of policy rollouts are no demonstrations).

--insert_end seated --stages <csv> ends insert at the plug seating instead of the network: at t_seated +
--seated_steps frames (the trainers label the last chunk of an episode done, so done = seated, and the push-in
leaves insert). The csv (~/analysis/insert-policies/seated_times.py) has key (<raw dir name>/<episode dir name>) and
t_seated on the rawdata.h5 clock; episodes not in it are skipped. Labels are not changed, only where insert ends.

--intents <dir> also carries the operator-intent fields (intent, intent_label, contact) and their
name attrs from a dataset made by scripts/intent_dataset.py over the same sources: its episodes
are found by metadata/source (<raw dir name>/<episode dir name>) and checked by frame count.

Example:
    python scripts/split_dataset.py \\
        --source ../data/ethernet-impedance-v2 --source ../data/ethernet-impedance-v3 \\
        --output ../data/ethernet-impedance-v2v3
    # -> ../data/ethernet-impedance-v2v3-pickup_dataset, ../data/ethernet-impedance-v2v3-insert_dataset
"""
from dataclasses import dataclass
import argparse
import pathlib
import json
import h5py
import numpy as np

STITCHED_FIELDS = ['pose', 'force', 'gripper_width', 'gripper_force',
                   'target_pose', 'stiffness', 'damping', 'mass']
GRIP_OPEN = 0          # robot/env.py: commands/des_gripper
SCRIPTED_K = 2999.     # fdcc.toml [scripted] stiffness is 3000 N/m; teleop runs at 300
PHASES = ('pickup', 'insert')
GRIP_RANGE_ATTR = 'grip_width_range'   # agent/dataset/sequence.py
# scripts/intent_dataset.py: per-frame fields and the metadata attrs that give them meaning
INTENT_FIELDS = ['intent', 'intent_label', 'contact']
INTENT_ATTRS = ['intent_names', 'intent_label_names', 'intent_labeller', 'intent_labeller_md5']


def grip_width_range(f: h5py.File) -> np.ndarray:
    """[min, max] gripper width of a full (unsplit) dataset: its attr, or its own widths."""
    if GRIP_RANGE_ATTR in f['metadata'].attrs:
        return np.asarray(f['metadata'].attrs[GRIP_RANGE_ATTR], dtype=float)
    w = f['gripper_width'][:]
    return np.array([w.min(), w.max()], dtype=float)


@dataclass
class Segments:
    t_down: float           # DpadDown: pickup ends, transport starts
    t_transport_end: float  # scripted gains restored at the port pose
    t_net: float            # network up (or, in phases.json episodes, the first gripper-open command): insert ends
    t_final: float          # last sample of any stream (rawdata_to_dataset's tf)


def rising_edges(t, x):
    x = np.asarray(x, bool)
    return t[1:][x[1:] & ~x[:-1]]


def falling_edges(t, x):
    x = np.asarray(x, bool)
    return t[1:][~x[1:] & x[:-1]]


def find_segments(raw_h5: pathlib.Path) -> Segments:
    """Phase boundaries of one episode, on the rawdata.h5 clock. Raises ValueError if missing."""
    with h5py.File(raw_h5, 'r') as f:
        down = rising_edges(f['dualsense/time'][:], f['dualsense/DpadDown'][:])
        net_t, net = f['network/time'][:], f['network/status'][:]
        kt, kx = f['control/time'][:], f['control/K'][:, 0]
        t_final = max(f['robot_obs/time'][-1], f['gripper_obs/time'][-1], f['camera_obs/time'][-1])
    if len(down) == 0:
        raise ValueError('no DpadDown press (no scripted transport)')
    if not net.any():
        raise ValueError('network never came up (no insertion)')
    t_down, t_net = float(down[0]), float(net_t[np.argmax(net)])
    if t_net < t_down:
        raise ValueError(f'network up at {t_net:.1f} s, before DpadDown at {t_down:.1f} s')
    # Transport is two MotionSteps, each stiffening then restoring; the last restore
    # before the plug goes in ends it. (Cross's stiff z only touches base z, not K[0].)
    restores = falling_edges(kt, kx >= SCRIPTED_K)
    restores = restores[(restores > t_down) & (restores < t_net)]
    if len(restores) == 0:
        raise ValueError('no scripted-gain restore between DpadDown and network up')
    return Segments(t_down, float(restores[-1]), t_net, float(t_final))


def phases_json_segments(ep_dir: pathlib.Path) -> Segments:
    """find_segments for an episode with phases.json (eval_splits.py), whose times are on the
    rawdata.h5 clock. Raises ValueError if insert did not end on the network. If the policy
    commanded the gripper open during insert, insert ends at the first such command: the
    network lags the plug seating, and the policy let go in between."""
    with open(ep_dir / 'phases.json') as f:
        phases = {p['phase']: p for p in json.load(f)['phases']}
    if 'insert' not in phases or phases['insert'].get('end') != 'network':
        raise ValueError(f'insert ended on {phases.get("insert", {}).get("end")!r}, not the network')
    t0, t1 = float(phases['insert']['t_start']), float(phases['insert']['t_end'])
    with h5py.File(ep_dir / 'rawdata.h5', 'r') as f:
        t_final = max(f['robot_obs/time'][-1], f['gripper_obs/time'][-1], f['camera_obs/time'][-1])
        ct, grip = f['commands/time'][:], f['commands/des_gripper'][:]
    opens = ct[(ct >= t0) & (ct < t1) & (grip == GRIP_OPEN)]
    return Segments(float(phases['pickup']['t_end']), t0, float(opens[0]) if len(opens) else t1, float(t_final))


def load_intents(intent_dir: pathlib.Path):
    """An intent dataset (scripts/intent_dataset.py): its INTENT_FIELDS, the frame slice of each
    episode by '<raw dir name>/<episode dir name>', and its INTENT_ATTRS."""
    with h5py.File(intent_dir / 'dataset.h5', 'r') as f:
        data = {k: f[k][:] for k in INTENT_FIELDS}
        offsets = np.r_[0, np.cumsum(f['metadata/length'][:])]
        names = [s.decode() for s in f['metadata/source'][:]]
        attrs = {k: f['metadata'].attrs[k] for k in INTENT_ATTRS + ['intent_vocab', 'intent_vocab_md5']
                 if k in f['metadata'].attrs}
    return data, {n: slice(offsets[i], offsets[i + 1]) for i, n in enumerate(names)}, attrs


def phase_windows(seg: Segments, margin: float, t_insert_end=None) -> dict:
    """Time window [t0, t1) of each phase. `margin` skips the gain ramp after transport; `t_insert_end` (if
    earlier) ends insert before the network comes up."""
    t1 = seg.t_net if t_insert_end is None else min(seg.t_net, t_insert_end)
    return {'pickup': (0., seg.t_down),
            'insert': (seg.t_transport_end + margin, t1)}


def load_seated(csv_path):
    """{'<raw dir name>/<episode dir name>': t_seated} from a seated_times.csv."""
    import csv
    with open(csv_path) as f:
        return {r['key']: float(r['t_seated']) for r in csv.DictReader(f)}


def split(sources, out_prefix: pathlib.Path, margin: float, min_transport_s: float,
          max_transport_s: float, grip_open_mm: float, force: bool, phases=PHASES, grip_stats=None,
          intent_dir=None, seated=None, seated_steps=16):
    outs = {p: out_prefix.parent / f'{out_prefix.name}-{p}_dataset' for p in phases}
    for d in outs.values():
        if (d / 'dataset.h5').exists() and not force:
            raise SystemExit(f'{d / "dataset.h5"} already exists; pass --force to overwrite')

    intents = load_intents(pathlib.Path(intent_dir)) if intent_dir else None
    fields = STITCHED_FIELDS + (INTENT_FIELDS if intents else [])
    collected = {p: {k: [] for k in fields + ['images']} for p in PHASES}
    meta = {p: {k: [] for k in ('length', 'id', 'grip_width_mm', 'grip_force_n',
                                'grip_speed_mmps', 'grip_pullback_mm', 't_start', 't_end')}
            for p in PHASES}
    source_names = {p: [] for p in PHASES}
    framerate = None
    # The phases are trimmed (insert never opens the gripper), so they keep the full sources'
    # range for the gripper label threshold.
    grip_range = np.array([np.inf, -np.inf])

    for raw_dir in sources:
        raw_dir = pathlib.Path(raw_dir).resolve()
        ds_dir = raw_dir.parent / (raw_dir.name + '_dataset')
        episodes = sorted(p for p in raw_dir.iterdir() if p.name.startswith('episode'))
        with h5py.File(ds_dir / 'dataset.h5', 'r') as f:
            fr = float(f['metadata'].attrs['framerate'])
            assert framerate in (None, fr), f'framerate mismatch: {ds_dir} is {fr}, expected {framerate}'
            framerate = fr
            assert f['images'].attrs['stored_as'] == 'filepath', f'{ds_dir}: h5 images not supported'
            lengths = f['metadata/length'][:]
            assert len(lengths) == len(episodes), \
                f'{ds_dir} has {len(lengths)} episodes, {raw_dir} has {len(episodes)}'
            offsets = np.r_[0, np.cumsum(lengths)]
            data = {k: f[k][:] for k in STITCHED_FIELDS}
            images = f['images'][:]
            ds_meta = {k: f[f'metadata/{k}'][:] for k in meta['pickup'] if f'metadata/{k}' in f}
            src_range = grip_width_range(f)
            grip_range = np.array([min(grip_range[0], src_range[0]), max(grip_range[1], src_range[1])])

        n_kept = {p: 0 for p in phases}
        for i, ep in enumerate(episodes):
            try:
                seg = phases_json_segments(ep) if (ep / 'phases.json').exists() else find_segments(ep / 'rawdata.h5')
            except ValueError as e:
                print(f'  skip {raw_dir.name}/{ep.name}: {e}')
                continue
            # dataset episode i is the i-th sorted episode dir (metadata/id can be stale when
            # an episode was re-recorded with --id); check it by its frame count
            n_frames = len(np.arange(1 / framerate, seg.t_final, 1 / framerate))
            if n_frames != lengths[i]:
                raise ValueError(f'{ds_dir} episode {i} has {lengths[i]} frames, {ep} gives {n_frames}')
            if intents:
                key = f'{raw_dir.name}/{ep.name}'
                if key not in intents[1]:
                    raise ValueError(f'{intent_dir} has no episode {key}')
                isl = intents[1][key]
                if isl.stop - isl.start != lengths[i]:
                    raise ValueError(f'{intent_dir} {key} has {isl.stop - isl.start} frames, {ds_dir} {lengths[i]}')
            transport = seg.t_transport_end - seg.t_down
            if not min_transport_s <= transport <= max_transport_s:
                print(f'  skip {raw_dir.name}/{ep.name}: transport took {transport:.1f} s')
                continue
            t_insert_end = None
            if seated is not None:
                key = f'{raw_dir.name}/{ep.name}'
                if key not in seated:
                    print(f'  skip {key}: no seated time')
                    continue
                if not seg.t_transport_end < seated[key] < seg.t_net:
                    print(f'  skip {key}: seated at {seated[key]:.1f} s, outside insert '
                          f'({seg.t_transport_end:.1f}-{seg.t_net:.1f} s)')
                    continue
                t_insert_end = seated[key] + seated_steps / framerate
            frame_t = (np.arange(lengths[i]) + 1) / framerate      # rawdata_to_dataset sample times
            for phase, (t0, t1) in phase_windows(seg, margin, t_insert_end).items():
                if phase not in phases:
                    continue
                idx = offsets[i] + np.where((frame_t >= t0) & (frame_t < t1))[0]
                # The cable must be held where a phase hands over to a scripted motion: a
                # DpadDown before the fingers closed (v2 ep 47, 48) labels 'done' while open;
                # an operator release before the network came up (v2 ep 5) teaches opening.
                held = data['gripper_width'][idx] < grip_open_mm
                if not (held[-1] if phase == 'pickup' else held.all()):
                    print(f'  skip {raw_dir.name}/{ep.name} {phase}: gripper open '
                          f'{"at the end" if phase == "pickup" else "during insertion"}')
                    continue
                for k in STITCHED_FIELDS:
                    collected[phase][k].append(data[k][idx])
                for k in INTENT_FIELDS if intents else []:
                    collected[phase][k].append(intents[0][k][isl.start + idx - offsets[i]])
                collected[phase]['images'].append(
                    [str(ds_dir / p.decode()) for p in images[idx]])
                meta[phase]['length'].append(len(idx))
                meta[phase]['t_start'].append(t0)
                meta[phase]['t_end'].append(t1)
                meta[phase]['id'].append(int(ep.name.removeprefix('episode')))
                for j, k in enumerate(('grip_width_mm', 'grip_force_n', 'grip_speed_mmps', 'grip_pullback_mm')):
                    if k in ds_meta:
                        meta[phase][k].append(ds_meta[k][i])
                    elif grip_stats is not None:
                        meta[phase][k].append(grip_stats[j])
                    else:
                        raise SystemExit(f'{ds_dir} has no metadata/{k} (an eval recording?): pass --grip_stats')
                source_names[phase].append(raw_dir.name)
                n_kept[phase] += 1
        print(f'{raw_dir}: kept ' + ', '.join(f'{n}/{len(episodes)} {p}' for p, n in n_kept.items()))

    for phase, out_dir in outs.items():
        out_dir.mkdir(parents=True, exist_ok=True)
        c, m = collected[phase], meta[phase]
        with h5py.File(out_dir / 'dataset.h5', 'w') as f:
            f.create_dataset('num_episodes', data=len(m['length']))
            for k in fields:
                f.create_dataset(k, data=np.concatenate(c[k], axis=0))
            f.create_dataset('images', data=sum(c['images'], []), dtype=h5py.string_dtype())
            f['images'].attrs['stored_as'] = 'filepath'
            g = f.create_group('metadata')
            for k, v in m.items():
                g.create_dataset(k, data=np.asarray(v))
            g.create_dataset('source', data=source_names[phase], dtype=h5py.string_dtype())
            g.attrs['framerate'] = framerate
            g.attrs['phase'] = phase
            g.attrs[GRIP_RANGE_ATTR] = grip_range
            if seated is not None and phase == 'insert':
                g.attrs['insert_end'] = 'seated'
                g.attrs['seated_steps'] = seated_steps
            for k, v in (intents[2] if intents else {}).items():
                g.attrs[k] = v
        L = np.asarray(m['length'])
        print(f'Wrote {out_dir / "dataset.h5"}: {len(L)} episodes, {L.sum()} steps '
              f'(length {L.min()}-{L.max()}, median {np.median(L):.0f})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Split teleop episodes into pickup / insert datasets around the scripted motions.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('--source', action='append', required=True,
                        help='raw episode directory (with episode*/rawdata.h5); its processed dataset '
                             'must be next to it as <source>_dataset. Repeat for several.')
    parser.add_argument('--output', type=str, required=True,
                        help='output prefix: writes <output>-pickup_dataset and <output>-insert_dataset')
    parser.add_argument('--margin', type=float, default=0.2,
                        help='seconds dropped at the start of insert, while the gains ramp back from '
                             'the scripted stiffness (fdcc.toml gain_ramp_s = 0.1)')
    parser.add_argument('--min_transport_s', type=float, default=2.0)
    parser.add_argument('--max_transport_s', type=float, default=10.0)
    parser.add_argument('--grip_open_mm', type=float, default=20.0,
                        help='gripper width above which the cable counts as not held')
    parser.add_argument('--phases', nargs='+', choices=PHASES, default=list(PHASES),
                        help='which datasets to write')
    parser.add_argument('--grip_stats', type=float, nargs=4, default=None,
                        metavar=('WIDTH_MM', 'FORCE_N', 'SPEED_MMPS', 'PULLBACK_MM'),
                        help='gripper settings for episodes that did not record them (eval_splits.py '
                             'recordings ran with the pickup policy\'s grip_stats)')
    parser.add_argument('--intents', type=str, default=None,
                        help='intent dataset (scripts/intent_dataset.py) over the same sources: carry its '
                             'intent, intent_label and contact fields into the outputs')
    parser.add_argument('--insert_end', choices=['network', 'seated'], default='network',
                        help='where insert ends: the network coming up, or the plug seating (needs --stages)')
    parser.add_argument('--stages', type=str, default=None,
                        help='seated_times.csv (key, t_seated on the rawdata.h5 clock) for --insert_end seated')
    parser.add_argument('--seated_steps', type=int, default=16,
                        help='frames kept after seating: the trainers\' done chunk (--chunk / --end_steps)')
    parser.add_argument('--force', action='store_true', help='overwrite existing outputs')
    args = parser.parse_args()
    if (args.insert_end == 'seated') != (args.stages is not None):
        parser.error('--insert_end seated goes with --stages')
    split(args.source, pathlib.Path(args.output), args.margin,
          args.min_transport_s, args.max_transport_s, args.grip_open_mm, args.force, args.phases, args.grip_stats,
          args.intents, load_seated(args.stages) if args.stages else None, args.seated_steps)
