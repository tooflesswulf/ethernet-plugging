"""
Excitation teleop: teleoperation.py's sticks, Circle gripper, Triangle z-force and DpadDown
move-to-port, with a continuous random excitation on top of the operator and the
feedforward OFF throughout. Cross (stiff z), DpadUp (unplug) and the plug-in autodetect
are disabled: their scripted gains and motions were artifacts in the data.

    python experiments/excitation_teleop.py --path ../data/excitation-teleop

The stream is a chain of segments, back to back. Each segment (--seg_s long):
    gains    new K (log-uniform per axis, or one value per half with --iso_frac), damping
             ratio from --zeta (D = 2 zeta sqrt(M K)), on TCP axes, ramped over
             --gain_ramp_s; --nominal_frac of segments keep the fdcc.toml gains
    dither   random-phase multisine on 1, 2 or all --axes, 1/f amplitudes (flat velocity
             spectrum) over --f_band, tapered to zero at both ends (the gains change at
             zero dither), scaled to --amp, --vmax and |K * offset| <= --budget
The dither is an offset on the operator's target, on the target's TCP axes: the operator
steers, the dither wiggles around wherever that is. The joystick target itself is not
touched (iface.target_pose never sees the dither).

z-force mode (Triangle) keeps running with the excitation:
    - base z is force controlled (env.zforce_target integrates the force error into the
      target z and overwrites the z it is given), so the dither's base-z component is
      blended out (over --fade_s) and that axis is excited through the FORCE SETPOINT
      instead: des_zforce + a multisine of up to min(--zf_amp, --zf_frac * |des_zforce|);
    - the loop is rescaled every tick to the gains in force: in contact the force settles
      with tau = 1 / (K_zz * gain), so gain = toml gain * K_toml / K_zz keeps the toml loop
      speed (0.33 s) at any K -- at K 3000 the unscaled loop would be 33 ms, faster than
      the 2.4 Hz filter on the force it reads; and in free space the arm meets the surface
      at ~D_zz * descent speed, so the speed cap is the toml cap * D_toml / D_zz (the toml
      ~10 N impact at any D). K_zz, D_zz: the gains along base z, from the TCP's
      orientation. At the toml gains both are exactly env's values.

Feedforward is off the whole run (env.set_feedforward(False) every tick: the scripted
sequences turn it back on when they end), so the arm follows every target, operator's
and dither's, through the spring alone: M dV + D V = F + K xi. Expect lag at soft,
overdamped gains (D/K is ~3 s at the fdcc.toml gains, up to ~10 s at K 200, zeta 8).

The excitation pauses (dither faded out over --fade_s, fdcc.toml gains back) and a fresh
segment starts --resume_s after the cause clears, for:
    the move-to-port sequence (DpadDown): it sets its own gains;
    filtered |F| > --abort_force or |tau| > --abort_torque, or a protective stop: the dither
        is dropped at once, and resumes after --cooldown_s.
Square exits (as always). The wrench clamp is raised to --wrench_clamp for the run (above
the abort limits, so the controller sees what the abort sees), as excitation_probe.py does.

Logged next to rawdata.h5 (whose commands/des_pose and des_zforce include the dither):
    excitation.json  config and one record per segment (gains asked and applied, axes,
                     amplitudes, frequencies, seed, env-clock start / end, why it ended)
    excitation.npz   per tick (env clock): t, operator (target before the dither), offset
                     (the dither actually sent, [dp; drotvec] on TCP axes), segment (-1 =
                     paused), envelope, adaptive, des_zforce (operator's), zf_offset (the
                     setpoint dither sent), zforce_gain, zforce_max_speed
"""
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from teleoperation import Teleoperation
from robot.env import URPose
from excitation_probe import AXES, FS, compose, multisine, taper


class Segment:
    """One segment's gains and its whole dither, one row per control tick."""

    def __init__(self, idx, rng, cfg, M, nominal):
        self.idx = idx
        self.seed = int(rng.integers(2 ** 31))
        r = np.random.default_rng(self.seed)
        self.nominal = nominal is not None
        if self.nominal:
            self.K, self.D, self.zeta = np.asarray(nominal[0], float), np.asarray(nominal[1], float), None
        else:
            K = np.empty(6)
            iso = r.random() < cfg.iso_frac
            for sl, (lo, hi) in ((slice(0, 3), cfg.k_lin), (slice(3, 6), cfg.k_rot)):
                K[sl] = np.exp(r.uniform(np.log(lo), np.log(hi), 1 if iso else 3))
            self.zeta = float(r.choice(cfg.zeta))
            self.K, self.D = K, 2 * self.zeta * np.sqrt(np.asarray(M, float) * K)

        allowed = [AXES.index(a) for a in cfg.axes]
        n_act = int(r.choice([1, 2, len(allowed)], p=[0.35, 0.3, 0.35]))
        self.active = sorted(r.choice(allowed, min(n_act, len(allowed)), replace=False).tolist())

        amp_max = np.r_[[cfg.amp[0]] * 3, [cfg.amp[1]] * 3]
        budget = np.r_[[cfg.budget[0]] * 3, [cfg.budget[1]] * 3]
        vmax = np.r_[[cfg.vmax[0]] * 3, [cfg.vmax[1]] * 3]
        amp = np.minimum(amp_max, budget / self.K)
        self.n = max(int(r.uniform(*cfg.seg_s) * FS), 2)
        self.offsets = np.zeros((self.n, 6))
        self.amp = np.zeros(6)
        self.freqs = {}
        for i in self.active:
            x, f = multisine(r, self.n, cfg.f_band[0], cfg.f_band[1], cfg.n_freq)
            x = x * taper(self.n, cfg.taper_s)
            s = min(amp[i] / np.max(np.abs(x)), vmax[i] / np.max(np.abs(np.gradient(x) * FS)))
            self.offsets[:, i] = s * x
            self.amp[i] = float(np.max(np.abs(self.offsets[:, i])))
            self.freqs[AXES[i]] = f.round(3).tolist()
        # force-setpoint dither for z-force mode, unit peak; scaled at run time by |des_zforce|
        x, f = multisine(r, self.n, cfg.f_band[0], cfg.f_band[1], cfg.n_freq)
        x = x * taper(self.n, cfg.taper_s)
        self.zf = x / np.max(np.abs(x))
        self.freqs['zforce'] = f.round(3).tolist()
        self.t_start = self.t_end = None
        self.K_applied = None
        self.ended = None           # 'done', or why it was cut short

    def record(self):
        return dict(idx=self.idx, seed=self.seed, nominal=self.nominal, zeta=self.zeta,
                    K=self.K.tolist(), D=self.D.tolist(),
                    K_applied=None if self.K_applied is None else self.K_applied.tolist(),
                    active=[AXES[i] for i in self.active], amp=self.amp.tolist(), freqs_hz=self.freqs,
                    duration_s=self.n / FS, t_start=self.t_start, t_end=self.t_end, ended=self.ended)


class Exciter:
    """
    The segment stream and its pauses; no robot I/O except env.set_gains / restore_gains
    and reading env.imp, so it can be driven by a stand-in env offline.
    tick(operator_pose, pause, adaptive, des_zforce) -> (pose, des_zforce) to send.
    """

    def __init__(self, env, cfg, rng, clock):
        self.env, self.cfg, self.rng, self.clock = env, cfg, rng, clock
        self.segments = []
        self.seg = None
        self.i = 0                      # tick within the segment
        self.env_level = 0.0            # dither envelope, 0..1
        self.z_level = 1.0              # weight of the dither's base-z part: 0 in z-force mode
        self.pause = 'start'            # why the stream is paused (None = running)
        self.t_clear = clock()          # when the pause cause cleared (resume_s after this)
        self.log = {k: [] for k in ('t', 'operator', 'offset', 'segment', 'envelope',
                                    'adaptive', 'des_zforce', 'zf_offset')}

    def _new_segment(self):
        p = self.env.imp.p
        nominal = (p.K, p.D) if self.rng.random() < self.cfg.nominal_frac else None
        self.seg = Segment(len(self.segments), self.rng, self.cfg, p.M, nominal)
        self.segments.append(self.seg)
        self.seg.t_start = self.clock()
        self.i = 0
        self.env.set_gains(K=self.seg.K, D=self.seg.D, frame='tool', ramp_s=self.cfg.gain_ramp_s)

    def _end_segment(self, why):
        if self.seg is not None:
            self.seg.t_end, self.seg.ended = self.clock(), why
            self.seg = None

    def drop(self, why):
        """Dither off at once, toml gains back (force abort, protective stop, a sequence)."""
        if self.seg is not None:
            self._end_segment(why)
            self.env.restore_gains()
        self.env_level = 0.0
        self.pause = why
        self.t_clear = self.clock() + self.cfg.cooldown_s

    def tick(self, operator_pose, pause=None, adaptive=False, des_zforce=0.0):
        now = self.clock()
        if pause is not None:
            if self.pause is None or not self.pause.startswith('abort'):
                self.pause = pause
            self.t_clear = max(self.t_clear, now)
        elif self.pause is not None and now >= self.t_clear + self.cfg.resume_s and self.env_level == 0.0:
            self.pause = None                           # cause gone long enough: go again

        fade = 1.0 / max(self.cfg.fade_s * FS, 1.0)
        if self.pause is not None:
            self.env_level = max(self.env_level - fade, 0.0)
            if self.env_level == 0.0 and self.seg is not None:
                self._end_segment(f'paused: {self.pause}')
                self.env.restore_gains()
        else:
            if self.seg is None or self.i >= self.seg.n:
                self._end_segment('done')
                self._new_segment()
            self.env_level = min(self.env_level + fade, 1.0)
            if self.i == int(self.cfg.gain_ramp_s * FS) and self.seg.K_applied is None:
                self.seg.K_applied = np.asarray(self.env.imp.K, float).copy()
        self.z_level = max(self.z_level - fade, 0.0) if adaptive else min(self.z_level + fade, 1.0)

        off, zf = np.zeros(6), 0.0
        if self.seg is not None:
            k = min(self.i, self.seg.n - 1)
            off = self.env_level * self.seg.offsets[k]
            if self.z_level < 1.0:                      # base z is force controlled: blend it out
                Rt = R.from_rotvec(np.asarray(operator_pose, float)[3:])
                dp = Rt.apply(off[:3])
                dp[2] *= self.z_level
                off[:3] = Rt.inv().apply(dp)
            if adaptive:                                # ... and excite it through the setpoint
                zf = (self.env_level * (1.0 - self.z_level) * self.seg.zf[k]
                      * min(self.cfg.zf_amp, self.cfg.zf_frac * abs(des_zforce)))
            self.i += 1
        L = self.log
        L['t'].append(now)
        L['operator'].append(np.asarray(operator_pose, float))
        L['offset'].append(off)
        L['segment'].append(-1 if self.seg is None else self.seg.idx)
        L['envelope'].append(self.env_level)
        L['adaptive'].append(bool(adaptive))
        L['des_zforce'].append(float(des_zforce))
        L['zf_offset'].append(zf)
        pose = URPose(*compose(operator_pose, off)) if off.any() else URPose(*operator_pose)
        return pose, des_zforce + zf

    def save(self, path, extra=None):
        if path is None:
            return
        path = Path(path)
        recs = [s.record() for s in self.segments]
        tmp = path / 'excitation.json.tmp'
        tmp.write_text(json.dumps(dict(config=vars(self.cfg), segments=recs), indent=1))
        os.replace(tmp, path / 'excitation.json')
        L = self.log
        arrays = dict(t=np.array(L['t']), operator=np.array(L['operator']).reshape(-1, 6),
                      offset=np.array(L['offset']).reshape(-1, 6), segment=np.array(L['segment']),
                      envelope=np.array(L['envelope']), adaptive=np.array(L['adaptive']),
                      des_zforce=np.array(L['des_zforce']), zf_offset=np.array(L['zf_offset']))
        arrays.update({k: np.array(v) for k, v in (extra or {}).items()})
        with open(path / 'excitation.npz.tmp', 'wb') as f:
            np.savez(f, **arrays)
        os.replace(path / 'excitation.npz.tmp', path / 'excitation.npz')


class ExcitationTeleop(Teleoperation):
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.exciter = None
        self._in_sequence = False
        self._pstops = 0
        self._saved_clamp = None
        self._zf_ref = None             # toml (K_z, D_z, gain, max speed) the z-force loop is tuned for
        self._zf_log = {'zforce_gain': [], 'zforce_max_speed': []}
        self._said = set()              # one-time notices
        self._last_save = time.perf_counter()
        super().__init__(args)

    def args2metadata(self, args):
        meta = super().args2metadata(args)
        meta['excitation'] = json.dumps(vars(args))
        return meta

    def clock(self):
        return time.time() - self.env.t0    # rawdata.h5's clock

    def say_once(self, key, msg):
        if key not in self._said:
            self._said.add(key)
            print(f'\n{msg}')

    def pre_run(self):
        env, imp = self.env, self.env.imp
        self._saved_clamp = np.array(imp.p.clamp, float)
        imp.p.clamp = np.array(self.args.wrench_clamp, float)
        env.set_feedforward(False)
        self._pstops = env.pstop_count
        p = imp.p
        assert p.frame == 'tool' and np.ptp(np.asarray(p.K)[:3]) == 0, 'z-force rescaling assumes isotropic toml gains'
        self._zf_ref = (float(np.asarray(p.K)[2]), float(np.asarray(p.D)[2]), env.zforce_gain, env.zforce_max_speed)
        self.exciter = Exciter(env, self.args, self.rng, self.clock)
        a = self.args
        print('============ EXCITATION TELEOP ============')
        print('Teleop as teleoperation.py; feedforward OFF; random gains + dither on top of you.')
        print('Cross, DpadUp and the plug-in autodetect are disabled. Triangle (z-force) keeps the excitation.')
        print(f'segments {a.seg_s[0]:.0f}-{a.seg_s[1]:.0f} s, K {a.k_lin[0]:.0f}-{a.k_lin[1]:.0f} N/m, '
              f'zeta {a.zeta}, dither <= {1e3 * a.amp[0]:.0f} mm / {a.amp[1]:.2f} rad, '
              f'{a.f_band[0]}-{a.f_band[1]} Hz, <= {a.budget[0]:.0f} N; z-force setpoint +-{a.zf_amp:.0f} N')
        print('===========================================')

    def _rescale_zforce(self):
        """z-force loop gain and descent speed for the gains in force now (see the docstring)."""
        K_ref, D_ref, gain_ref, speed_ref = self._zf_ref
        imp = self.env.imp
        K, D = np.asarray(imp.K, float), np.asarray(imp.D, float)
        if imp.frame == 'tool':
            pose = self.last_obs['state']['actual_pose'] if self.last_obs else None
            if pose is None:
                return
            z_in_tool = R.from_rotvec(np.asarray(pose, float)[3:]).inv().apply([0, 0, 1])   # base z on TCP axes
            K_zz, D_zz = float(K[:3] @ z_in_tool ** 2), float(D[:3] @ z_in_tool ** 2)
        else:
            K_zz, D_zz = K[2], D[2]
        self.env.zforce_gain = gain_ref * K_ref / K_zz
        self.env.zforce_max_speed = speed_ref * min(1.0, D_ref / D_zz)     # never faster than toml
        self._zf_log['zforce_gain'].append(self.env.zforce_gain)
        self._zf_log['zforce_max_speed'].append(self.env.zforce_max_speed)

    def get_action(self):
        if self._in_sequence:                           # a sequence just handed control back:
            self._in_sequence = False                   # its gains restore is in this cycle
            self.exciter.t_clear = self.clock()
        st = self.iface.dualsense.state
        if self.iface.act.get('toggle_stiff_z'):
            self.say_once('cross', 'excitation teleop: Cross (stiff z) is disabled')
        if st.DpadUp:
            self.say_once('dpadup', 'excitation teleop: DpadUp (unplug) is disabled')
        if self.last_obs and self.last_obs['network_status']:
            self.say_once('net', 'network up (plug-in autodetect / unplug disabled: carry on, Square to exit)')
        if st.DpadDown:
            act = self.move_to_port()
            if getattr(self, '_interrupt_sequence', None) is not None:
                # the sequence owns gains and target until it drains; get_action is not called
                # again until then (InterruptSequence shadows it)
                self.exciter.drop('sequence')
                self._in_sequence = True
                return act
        adaptive = self.iface.adaptive_mode
        pose, zforce = self.exciter.tick(URPose(*self.iface.target_pose), None, adaptive, self.iface.target_zforce)
        return pose, self.iface.gripper_state, adaptive, zforce

    def post_step(self, obs, action):
        self.env.set_feedforward(False)                 # sequences turn it back on when they end
        if self.exciter is None:
            return
        self._rescale_zforce()
        W = np.asarray(obs['state']['filtered_force'], float)
        f, tq = np.linalg.norm(W[:3]), np.linalg.norm(W[3:])
        if self.env.pstop_count != self._pstops or self.env.pstopped:
            self._pstops = self.env.pstop_count
            if self.exciter.seg is not None or self.exciter.env_level > 0:
                print('\nexcitation: protective stop, dither dropped')
            self.exciter.drop('abort: protective stop')
        elif (f > self.args.abort_force or tq > self.args.abort_torque) and self.exciter.seg is not None:
            print(f'\nexcitation: |F| {f:.1f} N |tau| {tq:.2f} Nm, dither dropped for {self.args.cooldown_s:.0f} s')
            self.exciter.drop(f'abort: |F| {f:.1f} N |tau| {tq:.2f} Nm')
        if time.perf_counter() - self._last_save > 10.0:
            self._last_save = time.perf_counter()
            self.save()

    def save(self):
        n = len(self.exciter.log['t'])
        extra = {k: (v + [np.nan] * n)[:n] for k, v in self._zf_log.items()}   # one per tick, like the log
        self.exciter.save(getattr(self.env, 'epi_path', None), extra)

    def runtime_info(self):
        e = self.exciter
        if e is None:
            return
        zf = '  z-force' if self.iface.adaptive_mode else ''
        if e.seg is not None:
            s = e.seg
            g = 'toml' if s.nominal else f'K {s.K[:3].round(0).astype(int).tolist()} zeta {s.zeta:g}'
            msg = f'seg {s.idx:3d} {e.i / FS:4.1f}/{s.n / FS:.1f} s  {g}  axes {[AXES[i] for i in s.active]}{zf}'
        else:
            msg = f'paused ({e.pause}){zf}'
        print(f'{msg:<100s}', end='\r')

    def close(self):
        if self.exciter is not None:
            self.exciter._end_segment('exit')
            self.save()
        if self._saved_clamp is not None:
            self.env.imp.p.clamp = self._saved_clamp
        if self._zf_ref is not None:
            self.env.zforce_gain, self.env.zforce_max_speed = self._zf_ref[2:]
        self.env.set_feedforward(True)
        super().close()


def main():
    parser = argparse.ArgumentParser(description='Teleop with random gains and a dither on top, feedforward off.')
    parser.add_argument('--path', type=str, default='../data/excitation-teleop', help='Base dataset directory')
    parser.add_argument('--id', type=int, default=None, help='Episode ID (default: next available)')
    parser.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--seed', type=int, default=None)
    g = parser.add_argument_group('gains (one draw per segment)')
    g.add_argument('--seg_s', type=float, nargs=2, default=[4.0, 8.0], help='segment length [s], uniform')
    g.add_argument('--k_lin', type=float, nargs=2, default=[200., 3000.], help='K range [N/m], log-uniform')
    g.add_argument('--k_rot', type=float, nargs=2, default=[5., 100.], help='K range [Nm/rad], log-uniform')
    g.add_argument('--zeta', type=float, nargs='+', default=[1.0, 2.0, 4.0, 8.0],
                   help='damping ratios to draw from (D = 2 zeta sqrt(M K)). fdcc.toml is ~7.5 linear, '
                        '~4 rotational; 1 is the lightly damped end')
    g.add_argument('--iso_frac', type=float, default=0.3, help='fraction of segments with K equal on each half')
    g.add_argument('--nominal_frac', type=float, default=0.15, help='fraction of segments at the fdcc.toml gains')
    g.add_argument('--gain_ramp_s', type=float, default=0.3)
    g = parser.add_argument_group('dither')
    g.add_argument('--axes', nargs='+', default=list(AXES), choices=AXES, help='TCP axes the dither may use')
    g.add_argument('--amp', type=float, nargs=2, default=[0.015, 0.08], help='max dither [m, rad]')
    g.add_argument('--budget', type=float, nargs=2, default=[15., 1.2],
                   help='[N, Nm]: amplitudes shrink so |K * dither| stays under this')
    g.add_argument('--vmax', type=float, nargs=2, default=[0.04, 0.4], help='dither speed limit [m/s, rad/s]')
    g.add_argument('--f_band', type=float, nargs=2, default=[0.2, 3.0],
                   help='multisine band [Hz]; spans the corners of the gain range (~0.04-2 Hz) as far as '
                        'a 4-8 s segment can')
    g.add_argument('--n_freq', type=int, default=12)
    g.add_argument('--taper_s', type=float, default=0.5, help='dither ramps in / out at segment ends')
    g.add_argument('--zf_amp', type=float, default=3.0, help='[N] z-force mode: max setpoint dither')
    g.add_argument('--zf_frac', type=float, default=0.5,
                   help='z-force mode: setpoint dither at most this fraction of |des_zforce| (no lift-off)')
    g = parser.add_argument_group('pauses and safety')
    g.add_argument('--fade_s', type=float, default=0.3, help='dither fade-out on a pause / base-z blend in z-force')
    g.add_argument('--resume_s', type=float, default=0.5, help='wait after a pause clears (lets gain ramps finish)')
    g.add_argument('--cooldown_s', type=float, default=2.0, help='no dither this long after an abort')
    g.add_argument('--abort_force', type=float, default=35.0, help='[N], filtered: drop the dither above')
    g.add_argument('--abort_torque', type=float, default=3.0, help='[Nm], filtered, about the flange')
    g.add_argument('--wrench_clamp', type=float, nargs=2, default=[60., 6.],
                   help='[N, Nm] fdcc input clamp for the run (fdcc.toml has 25 / 2); keep it above --abort_*')
    args = parser.parse_args()

    if args.id is None and not args.debug:
        indices = [int(d.removeprefix('episode')) for d in os.listdir(args.path)
                   if d.startswith('episode') and d.removeprefix('episode').isdigit()] if os.path.exists(args.path) else []
        args.id = max(indices, default=0) + 1
        print(f'Auto-selected episode ID: {args.id}')
    if not args.debug:
        os.makedirs(args.path, exist_ok=True)
    ExcitationTeleop(args).run()


if __name__ == '__main__':
    main()
