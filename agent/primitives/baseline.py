"""
How much of the probe data does the impedance law explain on its own?

    python -m agent.primitives.baseline [--root ~/excitation-probe]

  1. controller replay: fdcc.py's step 4 from the logged F_c, xi and gains reproduces V_cmd
     (checks the loader's frames and alignment);
  2. plant: measured body twist against V_cmd, by delay (the arm as a velocity source);
  3. rollouts over H seconds, in the window-start frame (small-angle: offsets here are
     <= 2 cm / 0.1 rad), of the law (M dV + D V = F_c + K xi, fdcc's clamps, feedforward
     off) driven by the logged held target, with the wrench from
       oracle  the logged F_c: how well motion is explained GIVEN the wrench;
       linear  a linear environment, F = a + Ke x + Be V on anchor-frame pose x, fit per
               session on the OTHER trials (leave-one-trial-out) and applied as an
               increment from the window's starting wrench, then low-passed,
               deadbanded and clamped as the controller does: the full parametric
               forward model from command + gains + state, the baseline a learned
               model has to beat;
       frozen  the wrench held at its window-start value (the linear model with W = 0);
     scored against the actual pose and wrench at the window end, as a fraction of the
     persistence error (predict "nothing changes"): < 1 is better than persistence.
"""
import argparse

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as R

from agent.primitives.probe_data import load_probe
from robot.fdcc import ImpedanceParams, load_config

DT = 0.002
EXCITED = (1, 2, 3, 4)          # ramp_in .. ramp_out
LIN, ROT = slice(0, 3), slice(3, 6)


def local(pose, ref):
    """UR poses -> [p; rotvec] of ref^-1 pose, body axes of ref (ref: one pose)."""
    Rr = R.from_rotvec(ref[3:])
    return np.r_['1', Rr.inv().apply(pose[:, :3] - ref[:3]),
                 (Rr.inv() * R.from_rotvec(pose[:, 3:])).as_rotvec()]


def clamp_halves(x, lin, ang):
    """fdcc._clamp_halves over a batch [..., 6]."""
    out = x.copy()
    for sl, lim in ((LIN, lin), (ROT, ang)):
        n = np.linalg.norm(x[..., sl], axis=-1, keepdims=True)
        out[..., sl] *= np.minimum(1.0, lim / np.maximum(n, 1e-12))
    return out


def deadband_halves(x, fdb, tdb):
    out = x.copy()
    for sl, db in ((LIN, fdb), (ROT, tdb)):
        n = np.linalg.norm(x[..., sl], axis=-1, keepdims=True)
        out[..., sl] *= np.maximum(n - db, 0.0) / np.maximum(n, 1e-12)
    return out


# ------------------------------------------------------------------ 1, 2

def controller_replay(segs):
    errs = []
    for s in segs:
        V, M, D, K = s['V_cmd'], s['M'], s['D'], s['K']
        pred = (M[1:] * V[:-1] + DT * (s['F_c'][1:] + K[1:] * s['xi'][1:])) / (M[1:] + D[1:] * DT)
        errs.append(np.abs(pred - V[1:]) / (np.abs(V).max(0) + 1e-9))
    e = np.concatenate(errs)
    return np.percentile(e, [50, 99, 99.9], axis=0)


def plant_delay(segs, delays=range(0, 16, 2)):
    sos = butter(2, 20, fs=1 / DT, output='sos')
    out = {}
    for d in delays:
        num = den = 0
        for s in segs:
            ex = s['phase'] == 2
            if ex.sum() < 500:
                continue
            Vm, Vc = sosfiltfilt(sos, s['V'], axis=0)[ex], s['V_cmd'][ex]
            if d:
                Vm, Vc = Vm[d:], Vc[:-d]
            num, den = num + ((Vm - Vc) ** 2).sum(0), den + (Vm ** 2).sum(0)
        out[d] = num / den
    return out


# ------------------------------------------------------------------ environment

def env_features(x, V):
    return np.c_[np.ones(len(x)), x, V]


def fit_env(segs, ridge=1e-6):
    """F = [1, x, V] W per session, x the anchor-frame pose. Least squares, tiny ridge."""
    X = np.concatenate([env_features(local(s['pose'], s['anchor']), s['V']) for s in segs])
    F = np.concatenate([s['F'] for s in segs])
    sd = X.std(0) + 1e-9
    sd[0] = 1.0
    Xs = X / sd
    W = np.linalg.solve(Xs.T @ Xs + ridge * len(X) * np.eye(Xs.shape[1]), Xs.T @ F)
    return W / sd[:, None]


# ------------------------------------------------------------------ rollouts

def windows(s, H, stride):
    nH = int(round(H / DT))
    ok = np.isin(s['phase'], EXCITED)
    return [i for i in range(0, len(s['t']) - nH, int(round(stride / DT))) if ok[i:i + nH + 1].all()], nH


def rollout(segs_w, starts, nH, p, env=None):
    """
    Batched rollout over windows. segs_w[j] is the segment of window j, starts[j] its
    first sample. env None = oracle F_c; else (W per window [B, 13, 6]) linear environment.
    Returns predicted (x_end in the window-start frame, F_end).
    """
    B = len(starts)
    sl = lambda key, j: segs_w[j][key][starts[j]:starts[j] + nH + 1]
    tgt = np.stack([local(sl('target', j), segs_w[j]['pose'][starts[j]]) for j in range(B)])  # [B,T,6]
    K, D, M = (np.stack([sl(k, j) for j in range(B)]) for k in ('K', 'D', 'M'))
    dt = np.stack([np.diff(segs_w[j]['t'][starts[j]:starts[j] + nH + 1]) for j in range(B)])
    Fc_log = np.stack([sl('F_c', j) for j in range(B)])
    Vc = np.stack([segs_w[j]['V_cmd'][starts[j]] for j in range(B)])
    x = np.zeros((B, 6))
    if env is not None:
        anc = np.stack([local(segs_w[j]['pose'][starts[j]][None], segs_w[j]['anchor'])[0] for j in range(B)])
        Ranc = R.from_rotvec(anc[:, 3:])
        F_filt = np.stack([segs_w[j]['F'][starts[j]] for j in range(B)])
        # incremental: F0 + (phi(x, V) - phi(x0, V0)) W -- the absolute level (F/T bias,
        # preload, where the contact stuck) does not transfer between trials; stiffness might
        F0, phi0 = F_filt.copy(), np.c_[np.ones(B), anc, Vc]
        alpha = 1.0 - np.exp(-2 * np.pi * p.lowpass_hz * DT)
    F_env = None
    for k in range(nH):
        x = x + dt[:, k, None] * Vc                 # velocity source; body ~ local coords
        if env is None:
            Fc = Fc_log[:, k + 1]
        else:
            xa = np.c_[anc[:, :3] + Ranc.apply(x[:, :3]), (Ranc * R.from_rotvec(x[:, 3:])).as_rotvec()]
            F_env = F0 + np.einsum('bf,bfo->bo', np.c_[np.ones(B), xa, Vc] - phi0, env)
            F_filt = F_filt + alpha * (F_env - F_filt)
            Fc = clamp_halves(deadband_halves(F_filt, *p.deadband), *p.clamp)
        xi = tgt[:, k + 1] - x
        Vn = (M[:, k + 1] * Vc + DT * (Fc + K[:, k + 1] * xi)) / (M[:, k + 1] + D[:, k + 1] * DT)
        Vn = clamp_halves(Vn, *p.speed)
        Vc = Vc + clamp_halves(Vn - Vc, p.accel[0] * DT, p.accel[1] * DT)
    return x, F_env


def evaluate(segs, H, stride, p):
    by_session = {}
    for s in segs:
        by_session.setdefault((s['episode'], s['session']), []).append(s)
    rows = []
    for key, ss in by_session.items():
        for s in ss:
            st, nH = windows(s, H, stride)
            if not st:
                continue
            others = [o for o in ss if o is not s]
            W = fit_env(others) if others else None
            segs_w = [s] * len(st)
            x_or, _ = rollout(segs_w, st, nH, p)
            x_lin, F_lin = rollout(segs_w, st, nH, p, env=np.repeat(W[None], len(st), 0)) if W is not None else (None, None)
            x_pf, _ = rollout(segs_w, st, nH, p, env=np.zeros((len(st), 13, 6)))   # wrench frozen at F0
            for j, i in enumerate(st):
                x_true = local(s['pose'][i + nH][None], s['pose'][i])[0]
                F0, F1 = s['F'][i], s['F'][i + nH]
                rows.append(dict(contact=np.linalg.norm(s['F'][i:i + nH + 1, :3], axis=1).mean() > 3.0,
                                 x_true=x_true, x_or=x_or[j], x_pf=x_pf[j], x_lin=None if x_lin is None else x_lin[j],
                                 F_true=F1, F_persist=F0, F_lin=None if F_lin is None else F_lin[j]))
    return rows


def score(rows, which):
    """RMS error / RMS persistence error, translation, rotation, force, torque."""
    rows = [r for r in rows if r[which] is not None]
    if not rows:
        return None
    if which.startswith('F'):
        e = np.array([r[which] - r['F_true'] for r in rows])
        base = np.array([r['F_persist'] - r['F_true'] for r in rows])
    else:
        e = np.array([r[which] - r['x_true'] for r in rows])
        base = np.array([r['x_true'] for r in rows])
    f = lambda a, sl: np.sqrt((np.linalg.norm(a[:, sl], axis=1) ** 2).mean())
    return f(e, LIN) / f(base, LIN), f(e, ROT) / f(base, ROT), f(base, LIN), f(base, ROT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='~/excitation-probe')
    ap.add_argument('--horizons', type=float, nargs='+', default=[0.25, 0.5, 1.0])
    ap.add_argument('--stride', type=float, default=0.25)
    a = ap.parse_args()
    p = ImpedanceParams.from_config(load_config())
    segs = load_probe(a.root)
    print(f'{len(segs)} trial segments, {sum(s["t"][-1] for s in segs) / 60:.1f} min')

    q = controller_replay(segs)
    print('\n1. controller replay |err| / max|V|, percentiles 50 / 99 / 99.9, axes x y z rx ry rz')
    for name, row in zip(('p50', 'p99', 'p99.9'), q):
        print(f'   {name:6s}', np.array2string(row, precision=4))

    print('\n2. plant: unexplained variance of measured twist (20 Hz low-pass) by command delay')
    for d, u in plant_delay(segs).items():
        print(f'   {2 * d:3d} ms', np.array2string(u, precision=3))

    print('\n3. rollouts: RMS error / RMS persistence error at the window end   [persistence RMS]')
    for H in a.horizons:
        rows = evaluate(segs, H, a.stride, p)
        for c, cname in ((False, 'free   '), (True, 'contact')):
            rr = [r for r in rows if r['contact'] == c]
            o, l, pf = score(rr, 'x_or'), score(rr, 'x_lin'), score(rr, 'x_pf')
            fl = score(rr, 'F_lin')
            print(f'   H {H:4.2f} s {cname} n={len(rr):4d}  motion oracle-F  pos {o[0]:.2f} rot {o[1]:.2f}'
                  f'  | frozen-F  pos {pf[0]:.2f} rot {pf[1]:.2f}  | linear-env  pos {l[0]:.2f} rot {l[1]:.2f}  F {fl[0]:.2f} tau {fl[1]:.2f}'
                  f'   [{1e3 * o[2]:.1f} mm, {1e3 * o[3]:.0f} mrad, {fl[2]:.1f} N, {fl[3]:.2f} Nm]')


if __name__ == '__main__':
    main()
