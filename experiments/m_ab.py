"""
THROWAWAY (2026-12-03): is a light virtual mass at the impact worth having as a policy output?

Record one contact demo (as excitation_replay.py: DpadRight starts, DpadRight stops and the
session starts at once), then replay it raw at the base gains (K 1500 / 50, zeta 1, M 15 / 0.6,
feedforward off), in shuffled A/B pairs:

    A   base gains throughout (the reference)
    B   the same, but --light_axes get M --M_light from --lead s before the demo's contact
        onset (smoothstep over --ramp s), and the base M again --back_after s after the onset
        (over --back_ramp s). --d_mode fixD keeps D at its base value (zeta rises);
        zeta keeps zeta, so D drops with M -- that also shrinks the approach lag D v / K and
        speeds the arm up just before contact, which confounds the comparison.

Onset = the demo's first tick with |F_c| (linear, after the deadband) over --onset_N. M-only
changes don't touch the FDCC gain-change hold (it runs on K changes only).

Which axes may go light depends on the pose (chirps, ~/analysis/m-schedule/gain_margin.py):
at the insertion orientation (rotvec ~[1.73, 1.57, -0.80]) tool x stays clean down to M 5
(|L| 0.2) while z / y ring near 5 / 4 kg; at the episode000007 anchor x / y ring near 8 kg.
The default (x at 5 kg) is for the insertion orientation only. The ringing guard
(--ring_abort) and the force abort stay on. Demo: start in free space a few cm off the
surface, approach at teleop speed, press LIGHTLY (a few N) and hold ~1 s, retreat. A firm
press hides the spike: in episode000004 the impact peak (18 N) was barely over the force held
after it (17 N). --analyze reports both the peak and the overshoot (peak - held force).

    python experiments/m_ab.py --note "M A/B, cardboard, insertion orientation"
    python experiments/m_ab.py --analyze ../data/excitation-replay/episode0000NN
"""
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from excitation_replay import ExcitationReplay, ReplaySession, Trial, base_mass, make_parser, FS


class ABTrial(Trial):
    def record(self):
        return dict(super().record(), arm=self.arm, ab=self.ab)


class ABSession(ReplaySession):
    def __init__(self, rexec, demo, cfg, rng, plan, i_onset):
        self.plan, self.i_onset = plan, i_onset
        super().__init__(rexec, demo, cfg, rng)
        c = cfg
        self.M_light = self.M.copy()
        for ax in c.light_axes:
            self.M_light['xyz'.index(ax)] = c.M_light
        K, D = self.base
        self.D_light = D.copy() if c.d_mode == 'fixD' else 2 * c.base_zeta * np.sqrt(self.M_light * K)
        self.i_switch = max(i_onset - int(round(c.lead * FS)), 0)
        self.i_back = i_onset + int(round(c.back_after * FS))

    def _start_trial(self):
        idx = len(self.trials)
        tr = ABTrial(idx, self.rng, self.cfg, self.demo, self.M, self.ref)   # cfg.ref_every = 1: base gains, raw
        tr.arm = self.plan[idx]
        tr.reference = tr.arm == 'A'
        c = self.cfg
        tr.ab = None if tr.arm == 'A' else dict(
            light_axes=c.light_axes, M_light=self.M_light.tolist(), D_light=self.D_light.tolist(), d_mode=c.d_mode,
            lead=c.lead, ramp=c.ramp, back_after=c.back_after, back_ramp=c.back_ramp,
            i_onset=self.i_onset, i_switch=self.i_switch, i_back=self.i_back)
        self.trials.append(tr)
        self._set_base_gains()
        self._V_hist = []
        self.state, self.t_state = 'trial', time.perf_counter()
        what = 'A  base' if tr.arm == 'A' else (f'B  M {c.M_light:g} on {"".join(c.light_axes)} '
                                                f'from -{1e3 * c.lead:.0f} ms ({c.d_mode})')
        print(f'\nab: trial {idx + 1}/{len(self.plan)}  {what}')

    def tick(self):
        tr = self.trial
        i = None
        if self.state == 'trial' and tr is not None:
            i = int((time.perf_counter() - self.t_state) * FS) - tr.phase_start['play']
        pose = super().tick()
        # after the base class: an abort or ramp_out there has already put the base gains back
        if (i is None or tr.arm != 'B' or self.state != 'trial' or self.trial is not tr
                or tr.aborted is not None or 'play' not in tr.times or 'ramp_out' in tr.times):
            return pose
        if 'switch' not in tr.times and i >= self.i_switch:
            self.env.set_gains(M=self.M_light, D=self.D_light, frame='tool', ramp_s=self.cfg.ramp)
            tr.times['switch'] = self.clock()
        elif 'switch' in tr.times and 'switch_back' not in tr.times and i >= self.i_back:
            self.env.set_gains(M=self.M, D=self.base[1], frame='tool', ramp_s=self.cfg.back_ramp)
            tr.times['switch_back'] = self.clock()
        return pose


class MassAB(ExcitationReplay):
    def pre_run(self):
        a = self.args
        print('============ M A/B (throwaway) ============')
        print('Teleop as teleoperation.py. DpadRight: record a contact demo (start in free space a few cm off,')
        print('approach at teleop speed, press LIGHTLY (a few N) and hold ~1 s, retreat); DpadRight again: the A/B replays.')
        print(f'{a.pairs} A/B pairs. B: M {a.M_light} on tool {a.light_axes}, {1e3 * a.lead:.0f} ms before the '
              f'onset (ramp {1e3 * a.ramp:.0f} ms), base M again {1e3 * a.back_after:.0f} ms after it, D {a.d_mode}')
        print('===========================================')

    def _start_session(self, demo):
        a = self.args
        demo.finish(a.contact_N)
        on = np.flatnonzero(np.linalg.norm(demo.F_c[:, :3], axis=1) > a.onset_N)
        if not len(on):
            print(f'\nab: demo discarded: no contact (|F_c| never over {a.onset_N} N)')
            self._restore_controller()
            return False
        i_on = int(on[0])
        if i_on < int((a.lead + 0.2) * FS):
            print(f'\nab: demo discarded: contact {i_on / FS:.2f} s in; start further off the surface '
                  f'(need > lead + 0.2 = {a.lead + 0.2:.2f} s of free space)')
            self._restore_controller()
            return False
        if a.demo_max_F > 0 and demo.F_max > a.demo_max_F:
            print(f'\nab: demo discarded: sustained |F| {demo.F_max:.1f} N > --demo_max_F {a.demo_max_F} N. Press lighter.')
            self._restore_controller()
            return False
        # where the push points in tool axes, and the virtual mass the impact sees along it (A vs B)
        push = R.from_rotvec(demo.pose[i_on, 3:]).inv().apply(-demo.normal)
        M_a = base_mass(self.env.imp)[:3]
        M_b = M_a.copy()
        for ax in a.light_axes:
            M_b['xyz'.index(ax)] = a.M_light
        m_n = lambda M: 1.0 / float(push ** 2 @ (1.0 / M))
        v_on = demo.V[max(i_on - 3, 0):i_on, :3].mean(0) if len(demo.V) else np.zeros(3)
        rng = self.rng
        plan = [str(x) for _ in range(a.pairs) for x in rng.permutation(['A', 'B'])]
        a.trials = len(plan)
        self.session = ABSession(self, demo, a, rng, plan, i_on)
        k = len(self.sessions)
        path = getattr(self.env, 'epi_path', None)
        if path is not None:
            demo.save(Path(path) / f'replay_demo{k}.npz')
        print(f'\nab: session {k}: demo {demo.t[-1]:.1f} s, onset at {i_on / FS:.2f} s, sustained |F| {demo.F_max:.1f} N '
              f'(peak {demo.F_peak:.1f}); approach {1e3 * np.linalg.norm(v_on):.0f} mm/s')
        print(f'ab: push in tool axes {np.round(push, 2).tolist()}: virtual mass along it {m_n(M_a):.1f} kg (A) '
              f'vs {m_n(M_b):.1f} kg (B)')
        return True


# ---------------------------------------------------------------------- analysis

def analyze(ep):
    import h5py
    import pandas as pd
    from scipy.signal import butter, sosfiltfilt
    ep = Path(ep).expanduser()
    rep = json.loads((ep / 'replay.json').read_text())
    with h5py.File(ep / 'rawdata.h5') as f:
        t = f['control/time'][:]
        F = f['robot_obs/actual_force'][:, :3]
        P = f['robot_obs/actual_pose'][:, :3]
        Ml = f['control/M'][:, :3]
    fs = 1 / np.median(np.diff(t))
    ring = sosfiltfilt(butter(4, [22, 38], 'bandpass', fs=fs, output='sos'), F, axis=0)
    rows = []
    for si, s in enumerate(rep['sessions']):
        n = np.asarray(s['demo']['normal'], float)          # surface pushes the tool along +n (base)
        for tr in s['trials']:
            pt, arm = tr['phase_times'], tr.get('arm', '?')
            row = dict(session=si, idx=tr['idx'], arm=arm, aborted=(tr['aborted'] or '')[:24])
            if 'play' not in pt:
                rows.append(row)
                continue
            end = pt.get('abort', pt.get('ramp_out', t[-1]))
            base = F[(t >= pt['play'] - 0.2) & (t < pt['play'])].mean(0)
            m = np.flatnonzero((t >= pt['play']) & (t < end))
            fn = (F[m] - base) @ n
            fs5 = np.convolve(fn, np.ones(5) / 5, 'same')
            on = np.flatnonzero(fs5 > 2.0)
            if not len(on):
                rows.append(dict(row, contact=False))
                continue
            k0 = on[0]; i0 = m[k0]; t0 = t[i0]
            w = slice(k0, min(k0 + int(0.4 * fs), len(m)))
            kp = k0 + int(np.argmax(fn[w]))
            vin = -np.gradient(P[m] @ n, t[m])
            pre = slice(max(k0 - int(0.03 * fs), 0), k0)
            after = slice(kp, min(kp + int(0.2 * fs), len(m)))
            hold = (t[m] >= t0 + 0.5) & (t[m] < t0 + 0.9)
            r_post = (t >= t0) & (t < min(t0 + 0.5, end))
            r_pre = (t >= t0 - 0.2) & (t < t0)
            F_hold = np.median(fn[hold]) if hold.any() else np.nan
            row.update(contact=True, t_onset=t0 - pt['play'], peak_N=fn[kp], t_peak_ms=1e3 * (t[m[kp]] - t0),
                       v_in_mm_s=1e3 * vin[pre].mean(), bounce=bool((fs5[after] < 0.5).any()),
                       F_hold_N=F_hold, overshoot_N=fn[kp] - F_hold,
                       ring_pre_N=np.sqrt((np.linalg.norm(ring[r_pre], axis=1) ** 2).mean()),
                       ring_post_N=np.sqrt((np.linalg.norm(ring[r_post], axis=1) ** 2).mean()),
                       M_at_onset=' '.join(f'{x:.0f}' for x in Ml[i0]),
                       lead_ms=1e3 * (t0 - pt['switch']) if 'switch' in pt else np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    print('per trial (F along the demo normal, raw F/T minus the 0.2 s before the play; onset = 10 ms mean > 2 N; '
          'hold = median 0.5-0.9 s after the onset, overshoot = peak - hold; '
          'ring = 22-38 Hz |F| rms, 0.2 s before / 0.5 s after the onset; lead = onset - switch command):')
    print(df.round(2).to_string(index=False))
    if 'contact' not in df:
        return
    ok = df[df.contact == True]
    if ok.empty:
        return
    print('\nby arm (aborted trials counted, not in the medians):')
    g = df.groupby('arm')
    summ = pd.concat([g.size().rename('n'), g['aborted'].apply(lambda x: (x != '').sum()).rename('aborts'),
                      ok.groupby('arm')[['peak_N', 'overshoot_N', 'v_in_mm_s', 't_peak_ms', 'F_hold_N', 'ring_pre_N', 'ring_post_N']].median(),
                      ok.groupby('arm')['bounce'].sum().rename('bounces')], axis=1)
    print(summ.round(2).to_string())
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(0)
    for col in ('peak_N', 'overshoot_N'):
        a, b = (ok[ok.arm == x][col].dropna().to_numpy() for x in ('A', 'B'))
        if len(a) < 3 or len(b) < 3:
            continue
        boot = [np.median(rng.choice(b, len(b))) / np.median(rng.choice(a, len(a))) for _ in range(5000)]
        lo, hi = np.percentile(boot, [5, 95])
        print(f'\n{col} B / A (medians): {np.median(b) / np.median(a):.2f}  [90% bootstrap {lo:.2f}-{hi:.2f}], '
              f'Mann-Whitney p {mannwhitneyu(a, b).pvalue:.3f}')
    print('check: v_in the same in both arms (else they hit at different speeds), M_at_onset shows the light M '
          'in place for B, and the ring / bounce / abort columns')


def main():
    p = make_parser('Throwaway: A/B a light virtual mass around the impact on one recorded demo.')
    p.add_argument('--analyze', type=str, default=None, help='episode dir: print the A/B and exit')
    g = p.add_argument_group('A/B')
    g.add_argument('--pairs', type=int, default=20, help='A/B pairs (shuffled within each pair)')
    g.add_argument('--light_axes', nargs='+', default=['x'], choices=['x', 'y', 'z'],
                   help='tool axes that go light in B (x: the insertion orientation; see the docstring)')
    g.add_argument('--M_light', type=float, default=5.0, help='[kg] their virtual mass in B')
    g.add_argument('--d_mode', choices=['fixD', 'zeta'], default='fixD',
                   help='fixD: D stays at the base value; zeta: D = 2 zeta sqrt(M K) (drops with M)')
    g.add_argument('--lead', type=float, default=0.2, help='[s] switch this long before the demo onset')
    g.add_argument('--ramp', type=float, default=0.02, help='[s] smoothstep of the switch')
    g.add_argument('--back_after', type=float, default=0.5, help='[s] after the onset, back to the base M')
    g.add_argument('--back_ramp', type=float, default=0.1)
    g.add_argument('--onset_N', type=float, default=3.0, help='[N] demo |F_c| (after the deadband) that marks the onset')
    a = p.parse_args()

    if a.analyze:
        analyze(a.analyze)
        return
    if a.M_light < 4.0:
        sys.exit('M < 4 kg rang near the anchor in episode000008: not for this run')
    if a.ramp < 0.002:
        sys.exit('--ramp must be at least one control cycle (0.002 s)')
    # every trial is built as a reference (base gains, raw, no shift); B differs only by the switch
    a.ref_every, a.conditions, a.shift_frac, a.session_s = 1, ['raw'], 0.0, 1e9
    a.trials = 2 * a.pairs
    if a.id is None and not a.debug:
        idx = [int(d.removeprefix('episode')) for d in os.listdir(a.path)
               if d.startswith('episode') and d.removeprefix('episode').isdigit()] if os.path.exists(a.path) else []
        a.id = max(idx, default=0) + 1
        print(f'Auto-selected episode ID: {a.id}')
    MassAB(a).run()


if __name__ == '__main__':
    main()
