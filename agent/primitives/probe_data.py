"""
Excitation-probe episodes (experiments/excitation_probe.py) as per-trial segments.

scripts/rawdata_to_dataset.py rejects these (tool-frame, anisotropic gains), so they get
their own loader. Every array is at the control rate (~490 Hz, raw timestamps kept: the
loop has gaps up to ~30 ms) and in the controller's coordinates, the body frame of the
TCP (fdcc.py: compliance point at the TCP, frame 'tool'):

    t       [N]    s, since the segment start
    pose    [N,6]  actual TCP pose, UR [p; rotvec] in base
    V       [N,6]  measured TCP twist, body [v; w] (forward difference of pose)
    F       [N,6]  filtered wrench on the tool, body at the TCP, NOT deadbanded/clamped
    F_c     [N,6]  the wrench the controller used (deadband 1.5 N / 0.4 Nm, clamp)
    xi      [N,6]  spring error to the held target, body (the controller's xi)
    V_cmd   [N,6]  commanded twist, body (the controller's V)
    target  [N,6]  held target (the pose the spring pulls toward), UR pose in base
    K, D, M [N,6]  gains as applied, tool axes
    phase   [N]    index into PHASES (-1 outside a phase, e.g. after an abort)

and meta: episode, session, trial, anchor, the trial's record from probe.json (K asked,
zeta, active axes, drift, guard, aborted), guard_t (s into the segment or None).
Feedforward is off in every trial (V_t = 0), the controller this is meant to model.

    segs = load_probe('~/excitation-probe')
"""
from pathlib import Path
import json

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

PHASES = ('settle', 'ramp_in', 'excite', 'hold', 'ramp_out', 'rest')
TCP_FIELDS = ('pose', 'V', 'F', 'F_c', 'xi', 'V_cmd', 'target', 'K', 'D', 'M')


def body_twist(t, pose):
    """Forward-difference body twist of a UR pose sequence; the last row repeats."""
    Rm = R.from_rotvec(pose[:, 3:])
    dt = np.diff(t)[:, None]
    v = Rm[:-1].inv().apply(np.diff(pose[:, :3], axis=0)) / dt
    w = (Rm[:-1].inv() * Rm[1:]).as_rotvec() / dt
    V = np.r_['1', v, w]
    return np.r_[V, V[-1:]]


def wrench_to_tcp(pose, wrench, tcp_offset, sign=1.0):
    """
    getActualTCPForce (base axes, moment about the flange) -> body wrench at the TCP,
    as fdcc.py step 1 computes it before filtering. Assumes the TCP offset is a pure
    translation (fdcc.toml: [0, 0, 0.1537, 0, 0, 0]).
    """
    assert np.allclose(tcp_offset[3:], 0), tcp_offset
    Rm = R.from_rotvec(pose[:, 3:])
    f = Rm.inv().apply(sign * wrench[:, :3])          # flange and TCP axes coincide
    m = Rm.inv().apply(sign * wrench[:, 3:])
    return np.r_['1', f, m - np.cross(tcp_offset[:3], f)]   # moment moved flange -> TCP


def held_target(target, hold):
    """control/target moved by control/hold: [base shift; rotvec on the target's axes]."""
    p = target[:, :3] + hold[:, :3]
    rot = R.from_rotvec(target[:, 3:]) * R.from_rotvec(hold[:, 3:])
    return np.r_['1', p, rot.as_rotvec()]


def load_episode(path, pad_s=0.0):
    """Segments of one episode directory: one per trial that reached its excitation."""
    path = Path(path).expanduser()
    probe = json.loads((path / 'probe.json').read_text())
    with h5py.File(path / 'rawdata.h5', 'r') as f:
        t = f['control/time'][:]
        assert np.array_equal(t, f['robot_obs/time'][:]), 'control and robot_obs rows differ'
        tcp_offset = f['config/tcp_offset'][:]
        pose = f['robot_obs/actual_pose'][:]
        raw = dict(pose=pose,
                   V=body_twist(t, pose),
                   F=wrench_to_tcp(pose, f['robot_obs/filtered_force'][:], tcp_offset),
                   F_c=f['control/F_c'][:], xi=f['control/xi'][:], V_cmd=f['control/V'][:],
                   target=held_target(f['control/target'][:], f['control/hold'][:]),
                   K=f['control/K'][:], D=f['control/D'][:], M=f['control/M'][:])
        frame_base = f['control/frame_base'][:]
        V_t = f['control/V_t'][:]

    segs = []
    for si, sess in enumerate(probe['sessions']):
        for tr in sess['trials']:
            pt = tr['phase_times']
            if 'excite' not in pt:
                continue                    # aborted before the excitation: no data worth having
            t0 = pt['settle'] - pad_s
            t1 = pt.get('end', pt.get('abort'))
            if t1 is None:                  # session cut off mid-trial (exit): to the last phase seen
                t1 = max(pt.values())
            m = (t >= t0) & (t < t1 + pad_s)
            assert not frame_base[m].any(), 'probe gains are on tool axes'
            assert np.abs(V_t[m]).max() < 1e-9, 'feedforward should be off in trials'
            tt = t[m]
            phase = np.full(len(tt), -1)
            for k, name in enumerate(PHASES):
                if name in pt:
                    phase[tt >= pt[name]] = k
            if 'abort' in pt:
                phase[tt >= pt['abort']] = -1
            phase[tt >= pt.get('end', np.inf)] = -1
            seg = {k: raw[k][m] for k in TCP_FIELDS}
            seg.update(t=tt - tt[0], phase=phase,
                       episode=path.name, session=si, trial=tr['idx'], anchor=np.array(sess['anchor']),
                       record=tr, guard_t=None if not tr.get('guard') else tr['guard']['t'] - tt[0])
            segs.append(seg)
    return segs


def load_probe(root='~/excitation-probe', pad_s=0.0):
    """Segments of every episode under root that has a probe.json."""
    root = Path(root).expanduser()
    return [s for ep in sorted(root.glob('episode*')) if (ep / 'probe.json').exists()
            for s in load_episode(ep, pad_s)]
