"""
THROWAWAY (2026-12-03): is the 27-31 Hz ringing a structural mode the motion excites, or a loop?

Holds the arm at fixed poses at stiff, heavy gains (the M 15 reference, stable everywhere so far)
and adds a chirp straight onto the speedL command, one tool axis at a time, by monkey-patching
env.imp.step (the admittance never sees the chirp; it only sees what the F/T reads back). From
the injected velocity u (known exactly, rebuilt from the env clock) to the raw F/T and the
encoder motion, the frequency response per pose: a peak at the same ~27-31 Hz at every pose and
M is a structural mode (no force-path change removes it); one that moves with M / the gains, or
only appears at the episode000007 pose, is the loop / pose.

Chirp: log sweep --f0 -> --f1 Hz over --T s, constant ACCELERATION amplitude (--a_lin m/s^2 on
x/y/z, --a_ang rad/s^2 on rx/ry/rz; velocity amplitude a / 2 pi f, 0.5 s cosine tapers), so
the payload's inertial force (~1.55 kg x a_lin) is the same at every frequency and speedL's 2 m/s^2
(and rad/s^2) acceleration limit is never reached. Twists on the TCP point, tool axes.

Poses: --poses are times into the source demo's target (0 = its anchor); default the anchor, 17.0 s
(just before the rotation, Euler z ~89 deg) and 17.5 s (Euler z ~78, where 24/25 of episode000007's
low-M trials rang). --M runs each pose at each linear M (rotational 0.6); keep 15 unless the 15 kg
results ask for more. Guard: stops the chirp and goes on with the next one if the controller's own
V rings (--ring_abort mm/s, as the replays) or |F_c| / |tau_c| exceed --abort_F / --abort_tau.

    # teleop near the demo's anchor, DpadRight starts, DpadLeft stops, Square exits
    python experiments/chirp_id.py --note "chirp id at ep7 poses"
    python experiments/chirp_id.py --analyze ../data/excitation-replay/episode0000NN
    # at any free-space pose: teleop there, DpadRight; only z light, x / y held at 15
    python experiments/chirp_id.py --here --poses 0 --axes z --light_axes z --M 10 7
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from excitation_replay import ExcitationReplay, absolute, base_gains, ramp_time, ramp_poses, FS
from robot.robot_execution import RobotExecution
from robot.util import URPose

AXES = ('x', 'y', 'z', 'rx', 'ry', 'rz')
SOURCES = ('../data/excitation-replay/episode000007', '~/excitation-replay/episode000007')


# ---------------------------------------------------------------------- the chirp

def chirp(tau, f0, f1, T, a_amp, taper=0.5):
    """Injected velocity at tau [s] into a segment (array ok): log sweep, constant acceleration amplitude."""
    tau = np.asarray(tau, float)
    r = f1 / f0
    x = np.clip(tau / T, 0.0, 1.0)
    f = f0 * r ** x
    phase = 2 * np.pi * f0 * T / np.log(r) * (r ** x - 1)
    w = np.ones_like(tau)
    w = np.where(tau < taper, 0.5 - 0.5 * np.cos(np.pi * np.clip(tau, 0, None) / taper), w)
    w = np.where(tau > T - taper, 0.5 - 0.5 * np.cos(np.pi * np.clip(T - tau, 0, None) / taper), w)
    inside = (tau >= 0) & (tau <= T)
    return np.where(inside, w * a_amp / (2 * np.pi * f) * np.sin(phase), 0.0)


class Injector:
    """Adds the active segment's chirp to imp.step's output twist (base axes, TCP point)."""

    def __init__(self, env):
        self.env = env
        self.seg = None
        imp = env.imp
        orig = imp.step

        def step(pose, wrench, pose_target, twist_target=None):
            v = orig(pose, wrench, pose_target, twist_target)
            s = self.seg                    # one read: the main thread swaps it
            if s is None:
                return v
            u = float(chirp(time.time() - self.env.t0 - s['t0'], s['f0'], s['f1'], s['T'], s['a']))
            e = np.zeros(3)
            e[s['axis'] % 3] = u
            d = R.from_rotvec(np.asarray(pose, float)[3:]).apply(e)    # tool -> base axes
            v = np.array(v, float)
            v[3 * (s['axis'] // 3):3 * (s['axis'] // 3) + 3] += d
            return v
        imp.step = step


# ---------------------------------------------------------------------- session

class ChirpSession:
    """Steps: ('move', a, b) min-jerk, ('hold', pose, s), ('chirp', pose, axis). One target per tick."""

    def __init__(self, app, steps):
        self.app, self.env, self.cfg = app, app.env, app.args
        self.inj = app.injector
        self.steps = steps
        self.log = []
        self.i = -1
        self.done = False
        self.stop_reason = None
        self._V = []
        self._next()

    def clock(self):
        return time.time() - self.env.t0

    def _set_M(self, M_lin):
        M = np.r_[[15.0] * 3, [0.6] * 3]                 # axes not in --light_axes stay at 15
        for ax in self.cfg.light_axes:
            M['xyz'.index(ax)] = M_lin
        K, D = base_gains(self.cfg, M)
        self.env.set_gains(K=K, D=D, M=M, frame='tool', ramp_s=self.cfg.gain_ramp_s)

    def _next(self):
        self.inj.seg = None
        self.i += 1
        if self.i >= len(self.steps):
            self.done = True
            return
        s = self.steps[self.i]
        self.t_step = time.perf_counter()
        rec = dict(kind=s['kind'], t_start=self.clock(), pose_t=s.get('pose_t'), M=s.get('M'))
        if s['kind'] == 'hold' and s.get('M') is not None:
            self._set_M(s['M'])
        if s['kind'] == 'chirp':
            c = self.cfg
            a = c.a_lin if s['axis'] < 3 else c.a_ang
            seg = dict(axis=s['axis'], t0=self.clock() + 0.05, f0=c.f0, f1=c.f1, T=c.T, a=a)
            rec.update(axis=AXES[s['axis']], seg=seg, aborted=None)
            self._V = []
            self.inj.seg = seg
            print(f"\nchirp: pose {s['pose_t']} s, M {s['M']}, axis {AXES[s['axis']]}, {c.f0}-{c.f1} Hz, a {a}")
        self.log.append(rec)

    def _guard(self):
        last = self.env.imp.last
        V, F = last.get('V'), last.get('F_c')
        if V is None or F is None:
            return None
        if np.linalg.norm(F[:3]) > self.cfg.abort_F or np.linalg.norm(F[3:]) > self.cfg.abort_tau:
            return f'|F_c| {np.linalg.norm(F[:3]):.1f} N |tau_c| {np.linalg.norm(F[3:]):.2f} Nm'
        h = self._V
        h.append(np.asarray(V[:3], float))
        if len(h) > 34:
            del h[0]
        if len(h) == 34:
            v = np.array(h)
            hp = v[2:-2] - np.mean([v[k:len(v) - 4 + k] for k in range(5)], axis=0)
            rms = 1e3 * float(np.sqrt((np.linalg.norm(hp, axis=1) ** 2).mean()))
            if rms > self.cfg.ring_abort:
                return f'ringing {rms:.1f} mm/s'
        return None

    def request_stop(self, reason):
        if self.stop_reason is not None:
            return
        self.stop_reason = reason
        self.inj.seg = None
        if self.log and self.log[-1]['kind'] == 'chirp' and 't_end' not in self.log[-1]:
            self.log[-1].update(t_end=self.clock(), t_abort=self.clock(), aborted=reason)
        self._set_M(15.0)
        p = np.asarray(self.env.get_obs()['state']['actual_pose'], float)
        a = self.app.anchor_src
        self.steps = self.steps[:self.i + 1] + [dict(kind='move', a=p, b=a)]
        self.log[-1].setdefault('t_end', self.clock())
        self._next()
        print(f'\nchirp: stopping ({reason}), back to the anchor')

    def tick(self):
        s = self.steps[self.i]
        el = time.perf_counter() - self.t_step
        if s['kind'] == 'chirp':
            why = self._guard()
            if why is not None and self.inj.seg is not None:
                self.inj.seg = None
                self.log[-1].update(aborted=why, t_abort=self.clock())
                print(f'\nchirp: {AXES[s["axis"]]} stopped: {why}')
            dur = self.cfg.T + 0.05 + self.cfg.gap
        elif s['kind'] == 'move':
            dur = s.setdefault('dur', ramp_time(s['a'], s['b'], self.cfg, 0.5))
        else:
            dur = s['dur']
        if s['kind'] == 'move':
            n = max(int(dur * FS), 2)
            pose = ramp_poses(s['a'], s['b'], n)[min(int(el * FS), n - 1)]
        else:
            pose = s['pose']
        if el >= dur:
            self.log[-1].setdefault('t_end', self.clock())
            self._next()
        return URPose(*pose)


class ChirpApp(ExcitationReplay):
    def __init__(self, args, anchor, pose_of):
        self.anchor_src, self.pose_of = anchor, pose_of
        self.injector = None
        self.chirp = None
        self.chirps = []
        super().__init__(args)

    def pre_run(self):
        a = self.args
        print('============ CHIRP ID (throwaway) ============')
        print(f'poses {a.poses} s into {a.source} demo {a.demo_session}, M {a.M}, axes {a.axes}, '
              f'{a.f0}-{a.f1} Hz over {a.T} s, a {a.a_lin} m/s^2 / {a.a_ang} rad/s^2')
        if a.here:
            print('--here: teleop to the pose to chirp, in free space, then DpadRight. DpadLeft stops.')
        else:
            print(f'teleop within {a.max_start_mm:.0f} mm / {a.max_start_deg:.0f} deg of the anchor '
                  f'{np.round(self.anchor_src[:3] * 1e3)} mm, in free space, then DpadRight. DpadLeft stops.')
        print(f'light axes {a.light_axes} at M {a.M}, the other linear axes at 15')
        print('==============================================')

    def _steps(self):
        a = self.args
        steps, prev = [], self.anchor_src
        for _ in range(a.reps):
            for pt in a.poses:
                p = self.pose_of(pt)
                steps.append(dict(kind='move', a=prev, b=p, pose_t=pt))
                prev = p
                for M in a.M:
                    steps.append(dict(kind='hold', pose=p, dur=a.settle, pose_t=pt, M=M))
                    for ax in a.axes:
                        steps.append(dict(kind='chirp', pose=p, axis=AXES.index(ax), pose_t=pt, M=M))
        steps.append(dict(kind='hold', pose=prev, dur=a.settle, pose_t=None, M=15.0))
        steps.append(dict(kind='move', a=prev, b=self.anchor_src))
        steps.append(dict(kind='hold', pose=self.anchor_src, dur=0.5))
        return steps

    def _start(self):
        p = np.asarray(self.env.get_obs()['state']['actual_pose'], float)
        a = self.anchor_src
        d_mm = 1e3 * np.linalg.norm(p[:3] - a[:3])
        d_deg = np.degrees(np.linalg.norm((R.from_rotvec(p[3:]).inv() * R.from_rotvec(a[3:])).as_rotvec()))
        if self.args.here:                      # chirp where the operator left the arm
            self.anchor_src = p.copy()
            self.pose_of = lambda t, p=p.copy(): p.copy()
        elif d_mm > self.args.max_start_mm or d_deg > self.args.max_start_deg:
            print(f'\nchirp: {d_mm:.0f} mm / {d_deg:.0f} deg from the anchor: teleop closer first')
            return
        if self.injector is None:
            self.injector = Injector(self.env)
        self._controller_for_session()
        steps = [dict(kind='move', a=p, b=self.anchor_src)] + self._steps()
        self.chirp = ChirpSession(self, steps)
        n = sum(s['kind'] == 'chirp' for s in steps)
        print(f'\nchirp: started, {n} chirps, ~{(n * (self.args.T + self.args.gap)) / 60:.1f} min of chirping')

    def _end(self):
        self.injector.seg = None
        self.chirps.append(dict(stop_reason=self.chirp.stop_reason, steps=self.chirp.log))
        self.iface.targ_pose = np.asarray(self.anchor_src, float).copy()
        self.chirp = None
        self._restore_controller()
        self.save_log()
        print('\nchirp: done. Teleop.')

    def save_log(self):
        path = getattr(self.env, 'epi_path', None)
        if path is None:
            return
        recs = self.chirps + ([dict(stop_reason=None, steps=self.chirp.log)] if self.chirp is not None else [])
        tmp = Path(path) / 'chirp.json.tmp'
        tmp.write_text(json.dumps({'config': vars(self.args), 'sessions': recs}, default=float))
        os.replace(tmp, Path(path) / 'chirp.json')

    def get_action(self):
        st = self.iface.dualsense.state
        right, left = st.DpadRight, st.DpadLeft
        press_r, press_l = right and not self._last_dpad[0], left and not self._last_dpad[1]
        self._last_dpad = (right, left)
        if self.chirp is not None:
            if press_l or self.env.fdcc_halt is not None:
                self.chirp.request_stop('operator' if press_l else f'FDCC halt: {self.env.fdcc_halt}')
            pose = self.chirp.tick()
            if self.chirp.done:
                self._end()
            return pose, self.iface.gripper_state, False, 0.
        if press_r:
            self._start()
            if self.chirp is not None:
                return self.get_action()
        return RobotExecution.get_action(self)

    def close(self):
        if self.chirp is not None:
            self.chirp.stop_reason = self.chirp.stop_reason or 'exit'
            self._end()
        super().close()


# ---------------------------------------------------------------------- analysis

def analyze(ep, bands):
    import h5py
    from scipy.signal import csd, welch, coherence
    ep = Path(ep).expanduser()
    log = json.loads((ep / 'chirp.json').read_text())
    with h5py.File(ep / 'rawdata.h5') as f:
        t = f['control/time'][:]
        P = f['robot_obs/actual_pose'][:]
        W = f['robot_obs/actual_force'][:]
    fs = 500.0
    rows = []
    for sess in log['sessions']:
        for st in sess['steps']:
            if st['kind'] != 'chirp' or 't_end' not in st:
                continue
            s = st['seg']
            ax = AXES.index(st['axis'])
            end = st['t_end'] if st['aborted'] is None else st['t_abort'] - 0.3     # before the guard's window
            m = (t >= s['t0']) & (t <= min(s['t0'] + s['T'], end))
            if m.sum() < 500:
                continue
            g = np.arange(t[m][0], t[m][-1], 1 / fs)
            u = chirp(g - s['t0'], s['f0'], s['f1'], s['T'], s['a'])
            pose = np.stack([np.interp(g, t[m], P[m, k]) for k in range(6)], 1)
            Rm = R.from_rotvec(pose[:, 3:])
            w = np.stack([np.interp(g, t[m], W[m, k]) for k in range(6)], 1)
            Ft, Tt = Rm.inv().apply(w[:, :3]), Rm.inv().apply(w[:, 3:])      # tool axes (moment about the flange)
            vm = Rm.inv().apply(np.gradient(pose[:, :3], 1 / fs, axis=0))  # encoder TCP velocity, tool axes
            resp = {f'F{AXES[k]}': Ft[:, k] for k in range(3)} | {f'T{AXES[k]}': Tt[:, k] for k in range(3)}
            resp[f'v{AXES[ax]}'] = vm[:, ax] if ax < 3 else np.zeros(len(g))
            for name, y in resp.items():
                if not y.any():
                    continue
                fq, Pxy = csd(u, y, fs=fs, nperseg=512)
                _, Pxx = welch(u, fs=fs, nperseg=512)
                _, C = coherence(u, y, fs=fs, nperseg=512)
                H = Pxy / np.maximum(Pxx, 1e-30)
                f_end = s['f0'] * (s['f1'] / s['f0']) ** (min(g[-1] - s['t0'], s['T']) / s['T'])
                ok = (fq >= s['f0']) & (fq <= f_end)       # an aborted chirp never reached the rest
                # force per injected ACCELERATION (kg or kg m): |H_v->y| * ... a = 2 pi f v
                G = np.abs(H) / (2 * np.pi * np.maximum(fq, 1e-9))
                pk = ok & (fq >= bands[0]) & (fq <= bands[1]) & (C > 0.5)
                f_pk = fq[pk][np.argmax(G[pk])] if pk.any() else np.nan
                row = dict(pose_t=st['pose_t'], M=st['M'], inj=st['axis'], resp=name,
                           aborted=(st['aborted'] or '')[:20], f_pk=f_pk,
                           G_pk=G[pk].max() if pk.any() else np.nan, coh=C[ok].mean())
                for b in (8, 15, 22, 27, 31, 36, 45):
                    i = np.argmin(np.abs(fq - b))
                    row[f'{b}Hz'] = G[i] if C[i] > 0.3 and ok[i] else np.nan
                rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    print('G = |response / injected acceleration| (N per m/s^2 = kg for forces; per rad/s^2 for rotations), '
          'NaN where coherence < 0.3; f_pk = peak of G in the band with coherence > 0.5')
    # the strongest responses per chirp: its own axis and the coupled ones
    top = df.sort_values('G_pk', ascending=False).groupby(['pose_t', 'M', 'inj']).head(3)
    print(top.sort_values(['inj', 'pose_t', 'M']).round(3).to_string(index=False))
    print('\npeak frequency of the strongest coherent response, per injected axis x pose:')
    best = df[df.coh > 0.4].sort_values('G_pk', ascending=False).groupby(['inj', 'pose_t', 'M']).head(1)
    print(best.pivot_table(index='inj', columns=['pose_t', 'M'], values='f_pk', aggfunc='first').round(1).to_string())


# ---------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description='Throwaway: chirp the speedL command at fixed poses, read the F/T.')
    p.add_argument('--analyze', type=str, default=None, help='episode dir: print the responses and exit')
    p.add_argument('--band', type=float, nargs=2, default=[15.0, 45.0], help='[Hz] where --analyze looks for the peak')
    p.add_argument('--path', type=str, default='../data/excitation-replay')
    p.add_argument('--id', type=int, default=None)
    p.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--note', type=str, default='chirp id')
    p.add_argument('--source', type=str, default=None, help='episode dir with replay.json + replay_demo<N>.npz')
    p.add_argument('--demo_session', type=int, default=0)
    p.add_argument('--poses', type=float, nargs='+', default=[0.0, 17.0, 17.5], help='[s] into the demo; 0 = anchor')
    p.add_argument('--M', type=float, nargs='+', default=[15.0], help='[kg] linear virtual mass(es) per pose')
    p.add_argument('--axes', nargs='+', default=list(AXES), choices=AXES)
    p.add_argument('--light_axes', nargs='+', default=['x', 'y', 'z'], choices=['x', 'y', 'z'],
                   help='linear axes that get --M; the others stay at 15 kg')
    p.add_argument('--here', action='store_true',
                   help='chirp at the pose the arm is in at DpadRight (no anchor check); needs --poses 0')
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--f0', type=float, default=5.0)
    p.add_argument('--f1', type=float, default=60.0)
    p.add_argument('--T', type=float, default=10.0, help='[s] per chirp')
    p.add_argument('--a_lin', type=float, default=1.0, help='[m/s^2] acceleration amplitude, x/y/z')
    p.add_argument('--a_ang', type=float, default=1.5, help='[rad/s^2] acceleration amplitude, rx/ry/rz')
    p.add_argument('--settle', type=float, default=1.5, help='[s] hold before a pose / M block')
    p.add_argument('--gap', type=float, default=1.0, help='[s] quiet after each chirp')
    p.add_argument('--ring_abort', type=float, default=5.0)
    p.add_argument('--abort_F', type=float, default=25.0, help='[N] |F_c| stops the chirp')
    p.add_argument('--abort_tau', type=float, default=2.5, help='[Nm] |tau_c| stops the chirp')
    p.add_argument('--max_start_mm', type=float, default=100.0)
    p.add_argument('--max_start_deg', type=float, default=30.0)
    a = p.parse_args()

    if a.analyze:
        analyze(a.analyze, a.band)
        return
    if max(a.a_lin, a.a_ang) >= 2.0:
        sys.exit('keep --a_lin / --a_ang under speedL\'s 2 m/s^2 (rad/s^2) acceleration argument')
    if a.here and a.poses != [0.0]:
        sys.exit('--here chirps at one pose: pass --poses 0')
    if min(a.M) < 4.0:
        sys.exit('M < 4 kg rang near the anchor in episode000008: not for a chirp')

    src = Path(a.source).expanduser() if a.source else next(
        (Path(s).expanduser() for s in SOURCES if (Path(s).expanduser() / 'replay.json').exists()), None)
    if src is None:
        sys.exit(f'no source episode found in {SOURCES}; pass --source')
    rep = json.loads((src / 'replay.json').read_text())
    d = np.load(src / f'replay_demo{a.demo_session}.npz')
    anchor = np.asarray(rep['sessions'][a.demo_session]['anchor'], float)
    tgt = absolute(anchor, d['target'])

    def pose_of(t_demo):
        return anchor.copy() if t_demo <= 0 else tgt[min(int(round(t_demo * FS)), len(tgt) - 1)].copy()

    cfg = argparse.Namespace(**rep['config'])           # the fields ExcitationReplay's helpers read
    for k, v in vars(a).items():
        if k != 'analyze':
            setattr(cfg, k, v)
    cfg.images, cfg.seed, cfg.source = False, None, str(src)
    if cfg.id is None and not cfg.debug:
        idx = [int(x.removeprefix('episode')) for x in os.listdir(cfg.path)
               if x.startswith('episode') and x.removeprefix('episode').isdigit()] if os.path.exists(cfg.path) else []
        cfg.id = max(idx, default=0) + 1
        print(f'Auto-selected episode ID: {cfg.id}')
    ChirpApp(cfg, anchor, pose_of).run()


if __name__ == '__main__':
    main()
