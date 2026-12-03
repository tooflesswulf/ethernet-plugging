"""
THROWAWAY (2026-12-02/03): A/B the FDCC force path at the pose where episode000007 rang.

Replays a recorded excitation_replay demo (default: episode000007 session 0, the 25 s demo whose
rotation rang 24 of 25 low-M trials at Euler ~(178, -33, 78) deg) at fixed gain sets, switching
the force path per trial by monkey-patching env.imp (no fdcc.py / fdcc.toml change).
A variant is '+'-joined parts:

    base        the toml's first-order 30 Hz low-pass (what every episode so far ran)
    notch       a biquad notch (--notch_hz, --notch_q) on the raw wrench
    nolp        low-pass off (imp.alpha = 1)
    comp:S:N    payload inertia compensation: add S * m_payload * a_com back to the raw wrench
                (and its moment about the flange), a_com = the COMMANDED acceleration of the
                payload's CoG, N control cycles old. e.g. comp:1:3, notch+comp:0.75:3

Why comp (episode000008): the raw F/T reads the tool's own acceleration as F ~ -m a (phase
~170 deg, 1.0-2.0 kg per axis at 3-15 Hz, 0-10 ms behind the measured acceleration), so the
force loop carries ~m_payload / M of gain; the notch only moved the ringing (27 -> 23 Hz at M 4.4).
The commanded acceleration (diff of imp.step's output twist) is used, not the measured one: the
encoder pose's second difference is ~2.5 m/s^2 rms after the 30 Hz low-pass (~4 N at 1.55 kg,
over the 1.5 N deadband), the command's is ~0.04. N is the command -> F/T delay: in episode000008
-F follows the commanded acceleration by 8 cycles (16 ms) at 15-35 Hz, 9 (18 ms) at 8-25 Hz,
r 0.3-0.4 (the rest of the F/T's motion is the arm's own, uncommanded). A toy loop (fake arm with
a 30 Hz mode) rang less with N at or above the true delay and MORE than no comp with N below it. The compensating mass is capped at --comp_max_frac x
the trial's linear M: comp feeds the command's own acceleration back with gain m / M, which
must stay under 1 if the cancellation is off.

The variant is switched on at the trial's 'arm' phase (with the trial gains) and back to base at
ramp_out / abort / the next settle, so returns and the hold between trials always run the base
filter at the base gains. The ringing guard (--ring_abort, linear V) stays on.

Gain sets: 'base' (the M 15 reference) plus episode trials named SESSION:IDX (their K, D, M).
Order: for each rep, for each gain set, the variants shuffled.

    # teleop near the demo's anchor, then DpadRight starts; DpadLeft stops; Square exits
    python experiments/notch_ab.py --note "inertia comp A/B on ep7 demo"
    python experiments/notch_ab.py --variants base notch nolp          # episode000008's run
    python experiments/notch_ab.py --analyze ../data/excitation-replay/episode000008
"""
from pathlib import Path
import argparse
import json
import os
import time
import sys

import numpy as np
from collections import deque

from scipy.signal import iirnotch, freqz
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from excitation_replay import (ExcitationReplay, ReplaySession, Trial, Demo, absolute, base_gains)
from robot.robot_execution import RobotExecution


def parse_variant(v):
    """'notch+comp:0.75:3' -> dict(notch=True, nolp=False, comp=(0.75, 3) or None)."""
    out = dict(notch=False, nolp=False, comp=None)
    for part in v.split('+'):
        if part == 'base':
            continue
        if part in ('notch', 'nolp'):
            out[part] = True
        elif part.startswith('comp:'):
            _, scale, n = part.split(':')
            out['comp'] = (float(scale), int(n))
            if out['comp'][1] < 1:
                raise ValueError(f'{v}: comp delay must be >= 1 cycle (the command is only known after the step)')
        else:
            raise ValueError(f'unknown variant part {part!r} in {v!r}')
    return out

SOURCES = ('../data/excitation-replay/episode000007', '~/excitation-replay/episode000007')


# ---------------------------------------------------------------------- the patch

class Biquad:
    """Direct form II transposed, 6 channels, started at steady state on the first sample."""

    def __init__(self, b, a):
        self.b, self.a = b / a[0], a / a[0]
        self.z = None

    def __call__(self, x):
        x = np.asarray(x, float)
        b0, b1, b2 = self.b
        _, a1, a2 = self.a
        if self.z is None:          # DC gain 1: y = x at rest
            self.z = [(1 - b0) * x, (b2 - a2) * x]
        z1, z2 = self.z
        y = b0 * x + z1
        self.z = [b1 * x - a1 * y + z2, b2 * x - a2 * y]
        return y


class InertiaComp:
    """
    Adds m a_com (and (R cog) x m a_com, the moment about the flange) to the raw wrench, base
    axes: the F/T reads the payload's acceleration as -m a. a_com is the commanded acceleration
    of the payload's CoG (imp.step's output twist, TCP point, base axes, moved to the CoG),
    `delay` cycles old. The tool's rotational inertia (I alpha) is not compensated.
    """

    def __init__(self, m, delay, cog_flange, tcp_xyz, dt, a_max):
        self.m, self.delay, self.dt, self.a_max = m, delay, dt, a_max
        self.cog = np.asarray(cog_flange, float)                    # flange frame
        self.r_tcp_cog = self.cog - np.asarray(tcp_xyz, float)      # tool frame (no TCP rotation)
        self.hist = deque(maxlen=delay)     # hist[0]: `delay` cycles old once full
        self.v_prev = None

    def compensate(self, pose, w):
        if len(self.hist) < self.delay:
            return w
        a = self.hist[0]
        n = np.linalg.norm(a)
        if n > self.a_max:                  # a twist jump (reset, reanchor) is not a payload force
            a = a * (self.a_max / n)
        Rm = R.from_rotvec(np.asarray(pose, float)[3:])
        f = self.m * a
        return np.r_[w[:3] + f, w[3:] + np.cross(Rm.apply(self.cog), f)]

    def observe(self, pose, v):
        v = np.asarray(v, float)
        Rm = R.from_rotvec(np.asarray(pose, float)[3:])
        v_com = v[:3] + np.cross(v[3:], Rm.apply(self.r_tcp_cog))
        self.hist.append(np.zeros(3) if self.v_prev is None else (v_com - self.v_prev) / self.dt)
        self.v_prev = v_com


class FilterPatch:
    def __init__(self, imp, notch_hz, notch_q, payload_kg, cog_flange, tcp_xyz, comp_max_frac, comp_a_max):
        self.imp = imp
        self.alpha_base = imp.alpha
        self.fs = 1.0 / imp.p.dt
        self.b, self.a = iirnotch(notch_hz, notch_q, self.fs)
        self.payload_kg, self.cog, self.tcp_xyz = payload_kg, cog_flange, tcp_xyz
        self.comp_max_frac, self.comp_a_max = comp_max_frac, comp_a_max
        self.notch = None
        self.comp = None
        self.variant = 'base'
        self.m_comp = 0.0
        orig = imp.step

        def step(pose, wrench, pose_target, twist_target=None):
            n, c = self.notch, self.comp    # one read each: the main thread swaps them
            w = np.asarray(wrench, float)
            if c is not None:
                w = c.compensate(pose, w)
            if n is not None:
                w = n(w)
            v = orig(pose, w, pose_target, twist_target)
            if c is not None:
                c.observe(pose, v)
            return v
        imp.step = step                     # instance attribute: env's imp.step(...) finds it

    def apply(self, variant, M_lin=None):
        """Returns the compensating mass used (0 without comp)."""
        if variant == self.variant:
            return self.m_comp
        spec = parse_variant(variant)
        self.notch = Biquad(self.b, self.a) if spec['notch'] else None
        self.imp.alpha = 1.0 if spec['nolp'] else self.alpha_base
        self.m_comp = 0.0
        if spec['comp'] is not None and M_lin is not None:
            scale, n = spec['comp']
            m = scale * self.payload_kg
            cap = self.comp_max_frac * M_lin
            if m > cap:
                print(f'\ncomp: {m:.2f} kg capped to {cap:.2f} (--comp_max_frac x M {M_lin:.1f})')
                m = cap
            self.m_comp = m
            self.comp = InertiaComp(m, n, self.cog, self.tcp_xyz, 1.0 / self.fs, self.comp_a_max)
        else:
            self.comp = None
        self.variant = variant
        return self.m_comp

    def describe(self):
        f = np.array([2, 5, 10, 15, 20, 25, 30, 35, 40, 60.])
        _, h = freqz(self.b, self.a, worN=f, fs=self.fs)
        a = self.alpha_base
        lp = a / (1 - (1 - a) * np.exp(-2j * np.pi * f / self.fs))
        print('   f Hz   notch dB  notch deg  delay ms |  LP30 dB  LP30 deg')
        for fi, hi, li in zip(f, h, lp):
            ph = np.angle(hi)
            print(f'  {fi:5.0f}  {20 * np.log10(abs(hi) + 1e-12):8.1f}  {np.degrees(ph):8.1f}  {-1e3 * ph / (2 * np.pi * fi):7.1f}'
                  f'  | {20 * np.log10(abs(li)):7.1f}  {np.degrees(np.angle(li)):7.1f}')


# ---------------------------------------------------------------------- session

class NotchTrial(Trial):
    def record(self):
        return dict(super().record(), variant=self.variant, gain_set=self.gain_set, m_comp=self.m_comp)


class NotchSession(ReplaySession):
    def __init__(self, rexec, demo, cfg, rng, plan, patch):
        self.plan, self.patch = plan, patch
        super().__init__(rexec, demo, cfg, rng)

    def _set_base_gains(self):
        super()._set_base_gains()
        self.patch.apply('base')

    def _start_trial(self):
        idx = len(self.trials)
        spec = self.plan[idx]
        # cfg.ref_every = 1: built as a reference (raw, no shift, no K budget), then given the set's gains
        tr = NotchTrial(idx, self.rng, self.cfg, self.demo, self.M, self.ref)
        tr.K, tr.D, tr.M = (np.array(spec[k], float) for k in ('K', 'D', 'M'))
        tr.zeta = spec['zeta']
        tr.reference = spec['name'] == 'base'
        tr.variant, tr.gain_set = spec['variant'], spec['name']
        tr.filter_on = False
        tr.m_comp = 0.0
        self.trials.append(tr)
        self._set_base_gains()
        self._V_hist = []
        self.state, self.t_state = 'trial', time.perf_counter()
        print(f'\nab: trial {idx}/{len(self.plan)}  {tr.variant:14s} gains {tr.gain_set:6s} '
              f'M {tr.M[0]:.1f} / {tr.M[3]:.2f}  K [{" ".join(f"{k:.0f}" for k in tr.K)}]')

    def tick(self):
        pose = super().tick()
        tr = self.trial
        if (self.state == 'trial' and tr is not None and not tr.filter_on and tr.aborted is None
                and 'arm' in tr.times and 'ramp_out' not in tr.times):
            tr.m_comp = self.patch.apply(tr.variant, float(tr.M[0]))
            tr.filter_on = True
            tr.times['filter_on'] = self.clock()
        return pose


class NotchAB(ExcitationReplay):
    def __init__(self, args, demo_npz, anchor, plan):
        self.demo_npz, self.anchor_src, self.plan = demo_npz, anchor, plan
        self.patch = None
        super().__init__(args)

    def pre_run(self):
        a = self.args
        print('============ FORCE PATH A/B (throwaway) ============')
        print(f'demo: {a.source} session {a.demo_session}, {len(self.plan)} trials, variants {a.variants}')
        print(f'anchor {np.round(self.anchor_src[:3] * 1e3)} mm: teleop within {a.max_start_mm:.0f} mm / '
              f'{a.max_start_deg:.0f} deg of it, in free space, then DpadRight. DpadLeft stops.')
        print('====================================================')

    def _load_demo(self):
        d = self.demo_npz
        demo = Demo(self.anchor_src)
        demo.rows = dict(t=list(d['t_wall']), target=list(absolute(self.anchor_src, d['target'])),
                         pose=list(absolute(self.anchor_src, d['pose'])), F_c=list(d['F_c']), xi=list(d['xi']))
        demo.finish(self.args.contact_N)
        return demo

    def _start(self):
        st = self.env.get_obs()['state']
        p = np.asarray(st['actual_pose'], float)
        d_mm = 1e3 * np.linalg.norm(p[:3] - self.anchor_src[:3])
        d_deg = np.degrees(np.linalg.norm((R.from_rotvec(p[3:]).inv() * R.from_rotvec(self.anchor_src[3:])).as_rotvec()))
        if d_mm > self.args.max_start_mm or d_deg > self.args.max_start_deg:
            print(f'\nab: {d_mm:.0f} mm / {d_deg:.0f} deg from the anchor: teleop closer first')
            return
        if self.patch is None:
            a = self.args
            a.payload_kg = float(self.env.recv.getPayload())
            a.payload_cog = [float(x) for x in self.env.recv.getPayloadCog()]       # flange frame [m]
            a.tcp_offset = [float(x) for x in self.env.ctrl.getTCPOffset()]
            print(f'ab: payload {a.payload_kg:.3f} kg, CoG {np.round(a.payload_cog, 4)} m (flange), TCP {np.round(a.tcp_offset, 4)}')
            if np.allclose(a.payload_cog, 0) and any('comp' in v for v in a.variants):
                print('ab: WARNING: payload CoG is zero (not set on the pendant?): comp puts the mass at the flange')
            if np.any(np.abs(a.tcp_offset[3:]) > 1e-6):
                print('ab: WARNING: the TCP is rotated relative to the flange; comp assumes it is not')
            self.patch = FilterPatch(self.env.imp, a.notch_hz, a.notch_q, a.payload_kg, a.payload_cog,
                                     a.tcp_offset[:3], a.comp_max_frac, a.comp_a_max)
            if any('notch' in v for v in a.variants):
                self.patch.describe()
        self._controller_for_session()
        demo = self._load_demo()
        self.session = NotchSession(self, demo, self.args, self.rng, self.plan, self.patch)
        path = getattr(self.env, 'epi_path', None)
        if path is not None:
            demo.save(Path(path) / f'replay_demo{len(self.sessions)}.npz')
        print(f'\nab: session {len(self.sessions)} started ({d_mm:.0f} mm / {d_deg:.0f} deg from the anchor)')

    def get_action(self):
        st = self.iface.dualsense.state
        right, left = st.DpadRight, st.DpadLeft
        press_r, press_l = right and not self._last_dpad[0], left and not self._last_dpad[1]
        self._last_dpad = (right, left)
        if self.session is not None:
            if press_l:
                self.session.request_stop('operator')
            pose = self.session.tick()
            if self.session.done:
                self._end_session()
                if self.patch is not None:
                    self.patch.apply('base')
            return pose, self.iface.gripper_state, False, 0.
        if press_r:
            self._start()
            if self.session is not None:
                return self.get_action()
        return RobotExecution.get_action(self)


# ---------------------------------------------------------------------- analysis

def analyze(ep, win):
    import h5py
    from scipy.signal import welch
    ep = Path(ep).expanduser()
    rep = json.loads((ep / 'replay.json').read_text())
    with h5py.File(ep / 'rawdata.h5') as f:
        t = f['control/time'][:]
        V = f['control/V'][:, :3]
        to = f['robot_obs/time'][:]
        Fr = f['robot_obs/actual_force'][:, :3]

    def hf(tt, x, a, b):
        m = (tt >= a) & (tt < b)
        if m.sum() < 100:
            return np.nan, np.nan, np.nan
        g = np.arange(tt[m][0], tt[m][-1], 0.002)
        y = np.stack([np.interp(g, tt[m], x[m, k]) for k in range(3)], 1)
        fq, P = welch(y, fs=500, nperseg=min(256, len(g)), axis=0)
        P = P.sum(1)
        band, ring = (fq >= 10) & (fq <= 60), (fq >= 22) & (fq <= 38)
        df = fq[1] - fq[0]
        return np.sqrt(P[band].sum() * df), np.sqrt(P[ring].sum() * df), fq[band][np.argmax(P[band])]

    rows = []
    for s in rep['sessions']:
        for tr in s['trials']:
            pt = tr['phase_times']
            if 'play' not in pt:            # aborted on the way to the play's start
                if tr['aborted']:
                    rows.append(dict(idx=tr['idx'], variant=tr.get('variant', '?'), gains=tr.get('gain_set', '?'),
                                     abort_s=round(pt['abort'] - pt.get('ramp_in', pt['settle']), 2), where='ramp_in'))
                continue
            a, end = pt['play'] + win[0], pt.get('abort', pt.get('ramp_out', np.inf))
            b = min(pt['play'] + win[1], end)
            v = hf(t, V, a, b)
            fr = hf(to, Fr, a, b)
            rows.append(dict(idx=tr['idx'], variant=tr.get('variant', '?'), gains=tr.get('gain_set', '?'),
                             abort_s=round(pt['abort'] - pt['play'], 2) if tr['aborted'] else None, where='play',
                             V_10_60=1e3 * v[0], V_22_38=1e3 * v[1], F_10_60=fr[0], F_22_38=fr[1], f_pk=v[2]))
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(f'window play +{win[0]}..{win[1]} s (cut at abort); V mm/s rms, F = raw F/T N rms')
    print(df.round(2).to_string(index=False))
    print('\nmedians by gain set x variant (aborts counted):')
    g = df.groupby(['gains', 'variant'])
    print(pd.concat([g[['V_22_38', 'F_22_38']].median().round(2),
                     g['abort_s'].apply(lambda x: f'{x.notna().sum()}/{len(x)}').rename('aborts')], axis=1).to_string())


# ---------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description='Throwaway: A/B the FDCC force filter on a recorded demo.')
    p.add_argument('--analyze', type=str, default=None, help='episode dir: print the comparison and exit')
    p.add_argument('--window', type=float, nargs=2, default=[16.0, 22.0], help='[s from play] for --analyze')
    p.add_argument('--path', type=str, default='../data/excitation-replay')
    p.add_argument('--id', type=int, default=None)
    p.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--note', type=str, default='notch A/B')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--source', type=str, default=None, help='episode dir with replay.json + replay_demo<N>.npz')
    p.add_argument('--demo_session', type=int, default=0)
    p.add_argument('--gain_trials', nargs='*', default=['0:5', '0:12'],
                   help="SESSION:IDX of the source's trials whose K, D, M to use (plus 'base')")
    p.add_argument('--no_base', action='store_true', help="leave out the M 15 'base' gain set")
    p.add_argument('--variants', nargs='+', default=['base', 'comp:1:6', 'comp:1:9', 'comp:0.75:9'],
                   help="'+'-joined parts: base, notch, nolp, comp:SCALE:DELAY_CYCLES (see the docstring)")
    p.add_argument('--reps', type=int, default=2)      # 3 gain sets x 4 variants x 2 = 24 trials, ~12 min
    p.add_argument('--notch_hz', type=float, default=30.0)
    p.add_argument('--notch_q', type=float, default=2.0, help='bandwidth = notch_hz / Q (2: ~22-38 Hz)')
    p.add_argument('--comp_max_frac', type=float, default=0.8,
                   help="cap the compensating mass at this x the trial's linear M")
    p.add_argument('--comp_a_max', type=float, default=3.0, help='[m/s^2] clip the commanded acceleration comp uses')
    p.add_argument('--ring_abort', type=float, default=5.0)
    p.add_argument('--max_start_mm', type=float, default=100.0)
    p.add_argument('--max_start_deg', type=float, default=30.0)
    a = p.parse_args()

    if a.analyze:
        analyze(a.analyze, a.window)
        return
    for v in a.variants:
        parse_variant(v)                # fail before the robot moves

    src = Path(a.source).expanduser() if a.source else next(
        (Path(s).expanduser() for s in SOURCES if (Path(s).expanduser() / 'replay.json').exists()), None)
    if src is None:
        sys.exit(f'no source episode found in {SOURCES}; pass --source')
    rep = json.loads((src / 'replay.json').read_text())
    demo_npz = np.load(src / f'replay_demo{a.demo_session}.npz')
    anchor = np.asarray(rep['sessions'][a.demo_session]['anchor'], float)

    # the source's config: every field excitation_replay's classes read
    cfg = argparse.Namespace(**rep['config'])
    for k in ('path', 'id', 'debug', 'note', 'seed', 'ring_abort'):
        setattr(cfg, k, getattr(a, k))
    cfg.images = False
    cfg.ref_every = 1
    cfg.conditions = ['raw']
    cfg.session_s = 1e9
    cfg.source, cfg.demo_session, cfg.variants = str(src), a.demo_session, a.variants
    cfg.gain_trials, cfg.notch_hz, cfg.notch_q, cfg.reps = a.gain_trials, a.notch_hz, a.notch_q, a.reps
    cfg.max_start_mm, cfg.max_start_deg = a.max_start_mm, a.max_start_deg
    cfg.comp_max_frac, cfg.comp_a_max = a.comp_max_frac, a.comp_a_max

    sets = []
    if not a.no_base:
        M0 = np.r_[[15.0] * 3, [0.6] * 3]       # fdcc.toml mass; the session re-reads it from imp
        K0, D0 = base_gains(cfg, M0)
        sets.append(dict(name='base', K=K0.tolist(), D=D0.tolist(), M=M0.tolist(), zeta=None))
    for s in a.gain_trials:
        si, ti = (int(x) for x in s.split(':'))
        tr = next(t for t in rep['sessions'][si]['trials'] if t['idx'] == ti)
        sets.append(dict(name=s, K=tr['K'], D=tr['D'], M=tr['M'], zeta=tr['zeta']))
    rng = np.random.default_rng(a.seed)
    plan = []
    for _ in range(a.reps):
        for g in sets:
            for v in rng.permutation(a.variants):
                plan.append(dict(g, variant=str(v)))
    cfg.trials = len(plan)
    cfg.plan = [dict(name=x['name'], variant=x['variant']) for x in plan]

    if cfg.id is None and not cfg.debug:
        idx = [int(d.removeprefix('episode')) for d in os.listdir(cfg.path)
               if d.startswith('episode') and d.removeprefix('episode').isdigit()] if os.path.exists(cfg.path) else []
        cfg.id = max(idx, default=0) + 1
        print(f'Auto-selected episode ID: {cfg.id}')
    NotchAB(cfg, demo_npz, anchor, plan).run()


if __name__ == '__main__':
    main()
