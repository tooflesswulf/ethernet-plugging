"""
Excitation replay: demonstrate a short motion by teleop, then let the robot repeat it at
randomized impedance gains, so every repeat is the same intent and only the gains (and a
deliberate geometry error) change. For learning which gains serve a motion -- including the
moment contact arrives -- without the operator in the loop (round 1, excitation_teleop.py:
the operator adapted to the gains, and the state at any moment already encoded them).

    python experiments/excitation_replay.py --path ../data/excitation-replay

Meant for simple direct contact (the bare end effector on cardboard, later metal): start
and end each demo in free space a little above the surface, touch / press / wiggle / slide
in between. Teleop is teleoperation.py's (sticks, Circle gripper, Triangle z-force, Cross
stiff z), without the plug-in autodetect. Then:

    DpadRight   start recording a demo at the current target (z-force mode is left first)
    DpadRight   stop recording: the replay session starts at once
    DpadLeft    stop recording / stop the session: back to the anchor, teleop resumes
    Square      exit (as always)

--demo_speed_scale (1 = off) slows the sticks while recording. Approach speed sets most of the
impact peak (cardboard replays: ~0.55 N per mm/s, plus ~11 N per decade of D at the same
speed; FDCC tap test on a hard surface: 1.5 N + 1.08 N per mm/s), but the impact at natural
teleop speed is what the gains are being searched for, so it is off by default.

The demo is recorded at the BASE gains (--base_k, --base_zeta: stiff, critically damped, so
teleop stays responsive) with the feedforward OFF (the controller the replay uses), so a 'raw'
repeat at the base gains is the demo again. Per tick: the target sent, the arm's pose, and
the wrench the controller used (F_c, body at the TCP). No z-force mode while recording.

Each repeat (trial): settle at the anchor at the base gains (the arm is at rest there within
~0.5 s -- at the toml gains and the feedforward off, D/K is ~3 s and a repeat would start
wherever the last one left the arm). The settle starts with env.reanchor(), which drops the
FDCC gain-change hold: every gain switch keeps the part of K xi the measured wrench balances,
and with the F/T bias drifting to 2-3 N at rest that offset ratcheted up trial after trial
(episode000001: up to 46 mm and 21 deg off the commanded path, nothing cleared it but an
abort). Every --zero_ft_every-th trial then re-zeros the F/T sensor at the anchor (free
space, at rest, checked) before the gains change; the demo is recorded on a fresh zero too.
Then switch to the trial's gains (K log-uniform per TCP axis or isotropic, zeta log-uniform,
D = 2 zeta sqrt(M K)) while still at rest in free space, ramp (min-jerk) to the play's
start, play, back to the base gains and ramp to the anchor, rest. The ramps last at least
--ramp_s and long enough for a peak speed under --ramp_speed (a slide ends far from where
it began). The
target played is, by --conditions (drawn per trial):
    raw     the demo's target, moved by delta
    invlaw  the demo's arm path p with the law inverted for the new gains:
            target = p (+) (M a + D v - F_demo) / K   (body axes at p),  moved by delta
            (F_demo smoothed over 0.2 s), zeta lowered until the leash can follow the target
            (else played as 'raw'; zeta_asked / invlaw_fallback logged)
            -- in free space the arm then follows the demo's path at any gains, in contact
            the spring holds the demo's force at any K (a stiff K gets a small offset, a soft
            K a deep one): the K / offset trade-off, at the same nominal outcome.
delta: with --shift_frac, a shift of the whole target along the demo's mean contact normal
(base axes, from F_demo where |F| > --contact_N), uniform in +-shift_mm: a geometry error,
the surface being where the demo did not find it. dF / delta against K is the stability-
against-geometry-error measure, measured instead of modelled. Without contact in the demo
the shift is along base z.
Every --ref_every-th trial is the reference: base gains, 'raw', no shift (drift check:
the cardboard compresses, things move).

Force budgets (the abort below catches the rest, but the filtered force it reads lags):
'raw' at a stiffer K than the demo's pushes harder by K * xi_demo, so K is scaled down per
axis until max |K xi_demo| <= --budget; 'invlaw' holds F_demo. delta adds up to K_n delta
(all of it on a stiff surface), so |delta| <= (budget - max |K xi_demo|) / K_n for 'raw' and
(budget - max |F_demo|) / K_n for 'invlaw'. Both logged.
A trial aborts above --abort_force / --abort_torque or on a protective stop: target to the
arm, base gains, min-jerk back to the anchor (as the ramps), next trial.

A demo whose sustained |F_c| (0.2 s smoothed; the impact spike does not count) is above
--demo_max_F is discarded: the invlaw shift room is
budget - F_max (episode000001's 32.5 N demo clipped every shift to 0), and a demo near the
abort force aborts its own references.

Logged next to rawdata.h5: replay.json (per session: anchor, demo summary, config; per trial:
gains asked / applied, condition, delta and normal, K scaling, phase times on the env clock,
abort, the hold cleared at the settle and the hold in force at the play, F/T zero) and replay_demo<N>.npz (the demo: t, target / pose relative to the anchor, F_c, xi).
"""
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R, Slerp

from teleoperation import Teleoperation
from robot.robot_execution import RobotExecution
from robot.interrupt_sequence import min_jerk
from robot.util import URPose, interpolate

FS = 100.0                  # control_freq of Teleoperation: one target per tick
AXES = ('x', 'y', 'z', 'rx', 'ry', 'rz')


# ---------------------------------------------------------------------- pose helpers

def compose_body(pose, off):
    """UR poses [N,6] moved by off [N,6] = [dp; drotvec] on each pose's own (body) axes."""
    Rp = R.from_rotvec(pose[:, 3:])
    return np.r_['1', pose[:, :3] + Rp.apply(off[:, :3]), (Rp * R.from_rotvec(off[:, 3:])).as_rotvec()]


def relative(anchor, pose):
    """UR poses [N,6] -> [p; rotvec] of anchor^-1 pose (on the anchor's axes)."""
    Ra = R.from_rotvec(anchor[3:])
    return np.r_['1', Ra.inv().apply(pose[:, :3] - anchor[:3]), (Ra.inv() * R.from_rotvec(pose[:, 3:])).as_rotvec()]


def absolute(anchor, rel):
    return compose_body(np.repeat(np.asarray(anchor, float)[None], len(rel), 0), rel)


def hold_vec(imp):
    """fdcc.Impedance.hold as [base shift; rotvec on the target's axes] (one tuple: a consistent read)."""
    hp, Rh = imp.hold
    return np.r_[hp, R.from_matrix(Rh).as_rotvec()].tolist()


def zero_ft_blocker(st, anchor, max_N, max_mm):
    """Why the F/T sensor must not be zeroed now (None = ok): only at rest in free space."""
    f = float(np.linalg.norm(np.asarray(st['filtered_force'], float)[:3]))
    if f > max_N:
        return f'|F| {f:.1f} N > {max_N} N'
    if anchor is not None:
        d = 1e3 * float(np.linalg.norm(np.asarray(st['actual_pose'], float)[:3] - anchor[:3]))
        if d > max_mm:
            return f'{d:.1f} mm from the anchor'
    return None


def ramp_poses(a, b, m):
    """m UR poses a -> b on a min-jerk profile, linear in position and slerp in rotation.
    Vectorized: a list of interpolate() calls held the GIL for 60-150 ms at every trial start
    (5 s ramps), stalling the 500 Hz control thread (episode000004)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    tau = np.linspace(0.0, 1.0, max(m, 2))[:m] if m > 1 else np.zeros(1)
    s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)
    rot = Slerp([0.0, 1.0], R.from_rotvec([a[3:], b[3:]]))(s).as_rotvec()
    return np.c_[a[:3] + s[:, None] * (b[:3] - a[:3]), rot]


def ramp_time(a, b, cfg, base_s=None):
    """
    Duration of a min-jerk move a -> b (UR poses) whose peak speed (1.875x the mean) stays
    under --ramp_speed. A fixed 0.5 s took a slide's 155 mm end back to the anchor at a
    ~580 mm/s peak: the leash held the target to 80 mm/s, the arm got back ~2 s late, and the
    next trial switched gains while it was still moving (episode000003, 90% of trials).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d_lin = np.linalg.norm(b[:3] - a[:3])
    d_ang = np.linalg.norm((R.from_rotvec(a[3:]).inv() * R.from_rotvec(b[3:])).as_rotvec())
    return max(cfg.ramp_s if base_s is None else base_s,
               1.875 * d_lin / cfg.ramp_speed[0], 1.875 * d_ang / cfg.ramp_speed[1])


def body_twist_acc(pose, win=9):
    """Smoothed body twist and its derivative of a pose sequence at FS (Savitzky-Golay)."""
    Rm = R.from_rotvec(pose[:, 3:])
    v = Rm[:-1].inv().apply(np.diff(pose[:, :3], axis=0)) * FS
    w = (Rm[:-1].inv() * Rm[1:]).as_rotvec() * FS
    V = np.r_[np.r_['1', v, w], np.zeros((1, 6))]
    if len(V) > win:
        V = savgol_filter(V, win, 2, axis=0)
        A = savgol_filter(V, win, 2, deriv=1, delta=1 / FS, axis=0)
    else:
        A = np.zeros_like(V)
    return V, A


# ---------------------------------------------------------------------- demo

class Demo:
    """What the operator did, relative to the anchor (the target where recording started)."""

    def __init__(self, anchor):
        self.anchor = np.asarray(anchor, float)
        self.rows = {'t': [], 'target': [], 'pose': [], 'F_c': [], 'xi': []}
        self.t0 = time.perf_counter()

    def add(self, target, pose, F_c, xi):
        r = self.rows
        r['t'].append(time.perf_counter() - self.t0)
        r['target'].append(np.asarray(target, float))
        r['pose'].append(np.asarray(pose, float))
        r['F_c'].append(np.asarray(F_c, float))
        r['xi'].append(np.asarray(xi, float))

    def __len__(self):
        return len(self.rows['t'])

    def finish(self, contact_N):
        """Arrays, the path's twist / acceleration, and the mean contact normal (base)."""
        r = {k: np.array(v) for k, v in self.rows.items()}
        self.t_wall = r['t']                        # the replay plays one sample per tick:
        self.t = np.arange(len(self)) / FS          # its timeline is the tick count
        self.target, self.pose, self.F_c, self.xi = r['target'], r['pose'], r['F_c'], r['xi']
        self.V, self.A = body_twist_acc(self.pose)
        # invlaw divides F by K: 1 N of filter noise is 7 mm of target jitter at K 140
        w = min(21, len(self) - (1 - len(self) % 2))
        self.F_s = savgol_filter(self.F_c, w, 2, axis=0) if w > 3 else self.F_c
        Fb = R.from_rotvec(self.pose[:, 3:]).apply(self.F_c[:, :3])            # base axes
        c = np.linalg.norm(Fb, axis=1) > contact_N
        self.contact_frac = float(c.mean())
        if c.any():
            n = Fb[c].mean(0)
            self.normal = n / np.linalg.norm(n)     # direction the surface pushes the tool
        else:
            self.normal = np.array([0.0, 0.0, 1.0])
        # F_max: the sustained force (0.2 s smoothing), what the budgets and --demo_max_F are
        # about; F_peak: with the impact spike, which is the thing under study, not a limit
        Fs = R.from_rotvec(self.pose[:, 3:]).apply(self.F_s[:, :3])
        self.F_max = float(np.linalg.norm(Fs, axis=1).max())
        self.F_peak = float(np.linalg.norm(Fb, axis=1).max())

    def summary(self):
        return dict(n=len(self), duration_s=float(self.t[-1]) if len(self) else 0.0,
                    contact_frac=self.contact_frac, normal=self.normal.tolist(), F_max=self.F_max,
                    F_peak=self.F_peak)

    def save(self, path):
        np.savez(path, t=self.t, t_wall=self.t_wall, anchor=self.anchor, target=relative(self.anchor, self.target),
                 pose=relative(self.anchor, self.pose), F_c=self.F_c, xi=self.xi, normal=self.normal)


# ---------------------------------------------------------------------- trials

def base_mass(imp):
    """fdcc.toml's virtual mass as 6 values: the base for every session, whatever imp.M is mid-ramp."""
    M = np.asarray(imp.p.M, float).ravel()
    return np.repeat(M, 3) if M.size == 2 else (np.full(6, M[0]) if M.size == 1 else M)


def base_gains(cfg, M):
    """(K, D) on the tool axes for demos, the hold between trials and the reference."""
    K = np.r_[[cfg.base_k[0]] * 3, [cfg.base_k[1]] * 3]
    return K, 2 * cfg.base_zeta * np.sqrt(np.asarray(M, float) * K)


class Trial:
    def __init__(self, idx, rng, cfg, demo, M, ref_gains):
        self.idx = idx
        self.seed = int(rng.integers(2 ** 31))
        r = np.random.default_rng(self.seed)
        M = np.asarray(M, float).copy()             # the session's (base) virtual mass
        self.reference = cfg.ref_every > 0 and idx % cfg.ref_every == 0
        if self.reference:
            self.K, self.D = (np.asarray(g, float).copy() for g in ref_gains)
            self.zeta, self.condition, self.delta = None, 'raw', 0.0
        else:
            # virtual mass (linear half): the impact peak on a stiff surface drops ~40% from
            # 15 to 2 kg at the measured ~4 ms speedL delay (1-D sim); 15 kg was set because
            # 10 kg rang at 25 Hz (fdcc.toml, 2026-09), not re-measured since. Drawn first
            # so --m_lin 15 15 leaves every other draw as before
            if cfg.m_lin[0] != cfg.m_lin[1]:
                M[:3] = np.exp(r.uniform(*np.log(cfg.m_lin)))
            # rotational inertia, drawn independently of M[:3] (ep 6: the ~30 Hz linear ringing
            # starts when the demo rotates); --m_rot 0.6 0.6 leaves the draws as before
            if cfg.m_rot[0] != cfg.m_rot[1]:
                M[3:] = np.exp(r.uniform(*np.log(cfg.m_rot)))
            K = np.empty(6)
            iso = r.random() < cfg.iso_frac
            for sl, (lo, hi) in ((slice(0, 3), cfg.k_lin), (slice(3, 6), cfg.k_rot)):
                K[sl] = np.exp(r.uniform(np.log(lo), np.log(hi), 1 if iso else 3))
            self.zeta = float(np.exp(r.uniform(*np.log(cfg.zeta))))
            self.K = K
            self.condition = str(r.choice(cfg.conditions))
            self.delta = float(r.uniform(-1, 1) * cfg.shift_mm * 1e-3) if r.random() < cfg.shift_frac else 0.0
        self.M = M
        self.K_scale = np.ones(6)
        self.delta_asked = self.delta
        n_b = demo.normal

        self.zeta_asked = self.zeta
        self.invlaw_fallback = None
        tgt = None
        if self.condition == 'invlaw':
            tgt = self._invlaw_target(cfg, demo, M)
            if tgt is None:
                self.condition = 'raw'
        if self.condition == 'raw':
            # a stiffer spring on the demo's target pushes harder by K * xi_demo: cap it
            if not self.reference:
                xi_max = np.abs(demo.xi).max(0)
                cap = np.r_[[cfg.budget[0]] * 3, [cfg.budget[1]] * 3] / np.maximum(xi_max, 1e-9)
                Kc = np.minimum(self.K, cap)
                self.K_scale = Kc / self.K
                self.K = Kc
            tgt = demo.target
            F_play = float(np.linalg.norm(self.K[:3] * demo.xi[:, :3], axis=1).max())    # spring force expected
        else:
            F_play = demo.F_max                                                         # the demo's, held
        # K_n along the normal (tool axes at the start) bounds the shift's extra force. Both
        # conditions: on cardboard the surface took up most of a raw shift, on metal all of
        # it is K_n delta (4 mm at 3000 N/m = 12 N on top of the demo's force)
        n_tool = R.from_rotvec(demo.pose[0, 3:]).inv().apply(n_b)
        K_n = float(self.K[:3] @ n_tool ** 2)
        room = max(cfg.budget[0] - F_play, 0.0) / K_n
        self.delta = float(np.clip(self.delta, -room, room))
        if self.zeta is not None:
            self.D = 2 * self.zeta * np.sqrt(M * self.K)
        tgt = tgt.copy()
        tgt[:, :3] += self.delta * n_b
        self.normal = n_b

        n = lambda s: max(int(s * FS), 1)
        anchor = demo.anchor
        start, end = tgt[0], tgt[-1]
        ramp_in = ramp_poses(anchor, start, n(ramp_time(anchor, start, cfg)))
        ramp_out = ramp_poses(end, anchor, n(ramp_time(end, anchor, cfg)))
        self.zero = cfg.zero_ft_every > 0 and idx % cfg.zero_ft_every == 0
        parts = [('settle', np.repeat(anchor[None], n(cfg.settle_s), 0))]
        if self.zero:
            parts.append(('zero', np.repeat(anchor[None], n(cfg.zero_s), 0)))
        parts += [
                 ('arm', np.repeat(anchor[None], n(cfg.gain_ramp_s + 0.1), 0)),     # trial gains ramp in
                 ('ramp_in', ramp_in),
                 ('play', tgt),
                 ('ramp_out', ramp_out),
                 ('rest', np.repeat(anchor[None], n(cfg.rest_s), 0))]
        self.targets = np.concatenate([p for _, p in parts])
        self.phase_start = dict(zip([name for name, _ in parts], np.cumsum([0] + [len(p) for _, p in parts[:-1]])))
        self.times = {}
        self.K_applied = None
        self.aborted = None
        self.hold_cleared = None            # [base shift; rotvec] dropped at the settle
        self.hold_play = None               # the hold in force when the play starts
        self.zero_ft = None                 # True, or why it was skipped

    def _invlaw_target(self, cfg, demo, M):
        """
        The invlaw target at the drawn gains, or at the largest zeta (down to --zeta's floor)
        whose target the leash can follow; None if none can (the trial falls back to 'raw').
        The target leads the path by (M a + D v - F) / K: at a soft K and a high zeta that
        lead moved at up to ~900 mm/s and the leash (80 mm/s, leash_N) held it back, so the
        arm missed the demo's path by 25-76 mm (episode000004, zeta > 3).
        """
        def build(zeta):
            D = 2 * zeta * np.sqrt(M * self.K)
            xi = (M * demo.A + D * demo.V - demo.F_s) / self.K
            w = min(21, len(xi) - (1 - len(xi) % 2))
            if w > 3:       # A is a second difference of the pose: its noise / K was ~70 mm/s of target speed
                xi = savgol_filter(xi, w, 2, axis=0)
            tgt = compose_body(demo.pose, xi)
            speed = np.linalg.norm(np.diff(tgt[:, :3], axis=0), axis=1).max() * FS
            force = np.linalg.norm(self.K[:3] * xi[:, :3], axis=1).max()
            return tgt, speed <= 0.8 * cfg.leash_speed and force <= cfg.invlaw_max_force, (speed, force)

        tgt, ok, why = build(self.zeta)
        if ok:
            return tgt
        lo, hi = np.log(cfg.zeta[0]), np.log(self.zeta)
        best, ok_lo, why_lo = build(np.exp(lo))
        if not ok_lo:
            self.invlaw_fallback = dict(zeta=self.zeta, speed=float(why_lo[0]), force=float(why_lo[1]))
            return None
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            t_mid, ok_mid, _ = build(np.exp(mid))
            if ok_mid:
                lo, best = mid, t_mid
            else:
                hi = mid
        self.zeta = float(np.exp(lo))
        return best

    def record(self):
        return dict(idx=self.idx, seed=self.seed, reference=self.reference, condition=self.condition,
                    M=self.M.tolist(), zeta=self.zeta, zeta_asked=self.zeta_asked, invlaw_fallback=self.invlaw_fallback, K=self.K.tolist(), D=self.D.tolist(), K_scale=self.K_scale.tolist(),
                    K_applied=None if self.K_applied is None else self.K_applied.tolist(),
                    delta=self.delta, delta_asked=self.delta_asked, normal=self.normal.tolist(),
                    phase_times=self.times, aborted=self.aborted, hold_cleared=self.hold_cleared,
                    hold_play=self.hold_play, zero_ft=self.zero_ft)


class ReplaySession:
    """Plays the trials, one target pose per tick (the probe's state machine)."""

    def __init__(self, rexec, demo, cfg, rng):
        self.rexec, self.env, self.cfg, self.rng = rexec, rexec.env, cfg, rng
        self.demo = demo
        self.anchor = demo.anchor
        self.M = base_mass(self.env.imp)
        self.base = self.ref = base_gains(cfg, self.M)
        self.trials = []
        self.state = 'prep'
        self.t_state = time.perf_counter()
        self.ret_from = None
        self._pstops = self.env.pstop_count
        self.stop_reason = None
        self.done = False
        self.t_start = self.clock()
        self.t0 = time.perf_counter()
        self.last_pose = URPose(*self.anchor)

    def clock(self):
        return time.time() - self.env.t0    # rawdata.h5's clock

    @property
    def trial(self):
        return self.trials[-1] if self.trials else None

    def request_stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            print(f'\nreplay: stopping ({reason})')
            self._abort_to_anchor(reason)

    def _abort_to_anchor(self, why):
        if self.state == 'trial':
            tr = self.trial
            tr.aborted, tr.times['abort'] = why, self.clock()
            print(f'\nreplay: trial {tr.idx} aborted: {why}')
        self.env.reanchor()
        self._set_base_gains()      # the toml gains (D/K ~3 s) lagged the return by seconds
        self.ret_from = np.asarray(self.env.get_obs()['state']['actual_pose'], float)
        self.ret_s = ramp_time(self.ret_from, self.anchor, self.cfg, self.cfg.return_s)
        self.state, self.t_state = 'return', time.perf_counter()

    def _start_trial(self):
        tr = Trial(len(self.trials), self.rng, self.cfg, self.demo, self.M, self.ref)
        self.trials.append(tr)
        self._set_base_gains()
        self._V_hist = []
        self.state, self.t_state = 'trial', time.perf_counter()
        Ks = ' '.join(f'{k:.0f}' for k in tr.K)
        Ms = f'  M {tr.M[0]:.1f} / {tr.M[3]:.2f}' if (tr.M[0], tr.M[3]) != (self.M[0], self.M[3]) else ''
        tag = 'REFERENCE' if tr.reference else f'{tr.condition:6s} zeta {tr.zeta:.2f}'
        if tr.invlaw_fallback is not None:
            tag += ' (invlaw not playable)'
        elif tr.zeta_asked is not None and tr.zeta < tr.zeta_asked:
            tag += f' (asked {tr.zeta_asked:.2f})'
        print(f'\nreplay: trial {tr.idx}  {tag}  K [{Ks}]{Ms}  delta {1e3 * tr.delta:+.1f} mm')

    def _ringing(self):
        """
        rms of the commanded velocity's high-frequency part (minus a 5-tick centred mean) over
        the last 0.3 s, mm/s, if above --ring_abort (else None). A low virtual mass can ring
        (25 Hz at 10 kg in 2026-09); the filtered force the force abort reads does not see it.
        Episodes 1-4 at M 15 kg, impacts included: p99.9 1.1, max 1.7 mm/s.
        """
        V = self.env.imp.last.get('V')
        if V is None or self.cfg.ring_abort <= 0:
            return None
        h = self._V_hist
        h.append(np.asarray(V[:3], float))
        if len(h) > 34:
            del h[0]
        if len(h) < 34:
            return None
        v = np.array(h)
        hp = v[2:-2] - np.mean([v[k:len(v) - 4 + k] for k in range(5)], axis=0)
        rms = 1e3 * float(np.sqrt((np.linalg.norm(hp, axis=1) ** 2).mean()))
        return rms if rms > self.cfg.ring_abort else None

    def _set_base_gains(self):
        K, D = self.base
        self.env.set_gains(K=K, D=D, M=self.M, frame='tool', ramp_s=self.cfg.gain_ramp_s)

    def _next(self):
        if len(self.trials) % self.cfg.save_every == 0:
            self.rexec.save_replay_log()        # json.dumps holds the GIL: 10-40 ms control gaps
        out_of_time = time.perf_counter() - self.t0 > self.cfg.session_s
        if self.stop_reason is not None or len(self.trials) >= self.cfg.trials or out_of_time:
            self.done = True
        else:
            self._start_trial()

    def tick(self):
        now = time.perf_counter()
        el = now - self.t_state
        st = self.env.get_obs()['state']
        if self.env.fdcc_halt is not None and self.stop_reason is None:
            self.request_stop(f'FDCC halt: {self.env.fdcc_halt}')

        if self.state == 'prep':
            # from where the demo ended (196 mm away in episode000004) to the anchor
            if self.ret_from is None:
                self.ret_from = np.asarray(st['actual_pose'], float)
                self.ret_s = ramp_time(self.ret_from, self.anchor, self.cfg, 0.0)
            pose = interpolate(URPose(*self.ret_from), URPose(*self.anchor), min_jerk(min(el / max(self.ret_s, 1e-3), 1.0)))
            if el >= self.ret_s + self.cfg.prep_s:
                self._start_trial()

        elif self.state == 'trial':
            tr = self.trial
            W = np.asarray(st['filtered_force'], float)
            f, tq = np.linalg.norm(W[:3]), np.linalg.norm(W[3:])
            if self.env.pstop_count != self._pstops:
                self._pstops = self.env.pstop_count
                self._abort_to_anchor('protective stop')
                return self.tick()
            if f > self.cfg.abort_force or tq > self.cfg.abort_torque:
                self._abort_to_anchor(f'|F| {f:.1f} N |tau| {tq:.2f} Nm')
                return self.tick()
            ring = self._ringing()
            if ring is not None:
                self._abort_to_anchor(f'ringing: {ring:.1f} mm/s high-frequency velocity')
                return self.tick()
            i = int(el * FS)
            for name, s in tr.phase_start.items():
                if i >= s and name not in tr.times:
                    tr.times[name] = self.clock()
                    if name == 'settle':
                        tr.hold_cleared = hold_vec(self.env.imp)
                        h = np.asarray(tr.hold_cleared)
                        if np.linalg.norm(h[:3]) > 2e-4 or np.linalg.norm(h[3:]) > np.radians(0.2):
                            self.env.reanchor()     # drops the hold; the leash walks the target back
                    elif name == 'zero':
                        why = zero_ft_blocker(st, self.anchor, self.cfg.zero_max_N, self.cfg.zero_max_mm)
                        if why is None:
                            self.env.request_zero_ft()
                        else:
                            print(f'\nreplay: trial {tr.idx}: F/T zero skipped ({why})')
                        tr.zero_ft = True if why is None else why
                    elif name == 'arm':
                        self.env.set_gains(K=tr.K, D=tr.D, M=tr.M, frame='tool', ramp_s=self.cfg.gain_ramp_s)
                    elif name == 'play':
                        tr.K_applied = np.asarray(self.env.imp.K, float).copy()
                        tr.hold_play = hold_vec(self.env.imp)
                    elif name == 'ramp_out':
                        # back at the base gains: a soft, overdamped trial (D/K up to ~6 s)
                        # dragged far behind the way home and arrived late
                        self._set_base_gains()
            if i >= len(tr.targets):
                tr.times['end'] = self.clock()
                pose = URPose(*self.anchor)
                self._next()
            else:
                pose = URPose(*tr.targets[i])

        elif self.state == 'return':
            self._pstops = self.env.pstop_count
            if self.env.pstopped:
                self.ret_from = np.asarray(st['actual_pose'], float)
                self.ret_s = ramp_time(self.ret_from, self.anchor, self.cfg, self.cfg.return_s)
                self.t_state, el = now, 0.0
            pose = interpolate(URPose(*self.ret_from), URPose(*self.anchor), min_jerk(min(el / self.ret_s, 1.0)))
            if el >= self.ret_s + self.cfg.rest_s:
                if self.stop_reason is not None:
                    self.done = True
                else:
                    self._next()
        else:
            pose = URPose(*self.anchor)

        self.last_pose = pose
        return pose

    def record(self):
        return dict(anchor=self.anchor.tolist(), demo=self.demo.summary(), t_start=self.t_start,
                    t_end=self.clock() if self.done else None, stop_reason=self.stop_reason,
                    trials=[t.record() for t in self.trials])


# ---------------------------------------------------------------------- teleop wrapper

class ExcitationReplay(Teleoperation):
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.demo = None                    # recording
        self._record_pending = False        # waiting for the F/T zero before recording
        self._stick_speed = None            # the interface's speeds, while slowed for a demo
        self.session = None
        self.sessions = []
        self._last_dpad = (False, False)
        self._saved = None                  # (feedforward, wrench clamp) to restore
        super().__init__(args, record_images=args.images)

    def args2metadata(self, args):
        meta = super().args2metadata(args)
        meta['replay'] = json.dumps(vars(args))
        return meta

    def pre_run(self):
        a = self.args
        print('============ EXCITATION REPLAY ============')
        print('Teleop as teleoperation.py. DpadRight: record a demo; DpadRight again: replay it.')
        print('DpadLeft: stop. Start and end demos in free space, a little above the surface.')
        print(f'up to {a.trials} trials / {a.session_s:.0f} s per session, conditions {a.conditions}, '
              f'reference every {a.ref_every}, shift +-{a.shift_mm} mm on {100 * a.shift_frac:.0f}%')
        print('===========================================')

    def _controller_for_session(self):
        """Base gains, feedforward off, raised wrench clamp (as excitation_probe.py)."""
        if self.iface.adaptive_mode:
            self.iface.adaptive_mode = False
            self.iface.deactivate_adaptive_mode()
        if self.stiff_z:
            self.toggle_stiff_z()
        imp = self.env.imp
        M = base_mass(imp)
        K, D = base_gains(self.args, M)
        self.env.set_gains(K=K, D=D, M=M, frame='tool', ramp_s=self.args.gain_ramp_s)
        if self._saved is None:
            self._saved = (self.env._feedforward, np.array(imp.p.clamp, float))
        self.env.set_feedforward(False)
        imp.p.clamp = np.array(self.args.wrench_clamp, float)
        self.env.leash_speed = [self.args.leash_speed, float(imp.p.speed[1])]

    def _slow_sticks(self, on):
        if on and self._stick_speed is None:
            self._stick_speed = self.iface.speed.copy()
            self.iface.speed = self._stick_speed * self.args.demo_speed_scale
        elif not on and self._stick_speed is not None:
            self.iface.speed, self._stick_speed = self._stick_speed, None

    def _restore_controller(self):
        self.env.restore_gains()
        if self._saved is not None:
            ff, clamp = self._saved
            self.env.set_feedforward(ff)
            self.env.imp.p.clamp = clamp
            self._saved = None
        self.env.leash_speed = None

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
            return pose, self.iface.gripper_state, False, 0.

        if self._record_pending:
            if press_l:
                self._record_pending = False
                self._restore_controller()
                print('\nreplay: demo cancelled')
            elif not self.env._zero_ft_request:     # the control loop has zeroed
                self._record_pending = False
                anchor = np.asarray(self.env.restart_at_target(), float)
                self.iface.targ_pose = anchor.copy()
                self.demo = Demo(anchor)
                self._slow_sticks(True)
                print(f'\nreplay: recording demo at {URPose(*anchor)} (DpadRight: replay, DpadLeft: discard)')
            return URPose(*self.iface.targ_pose), self.iface.gripper_state, False, 0.
        if self.demo is None and press_r:
            self._controller_for_session()
            why = zero_ft_blocker(self.env.get_obs()['state'], None, self.args.zero_max_N, 0.0)
            if why is None:
                self.env.request_zero_ft()
            else:
                print(f'\nreplay: F/T zero before the demo skipped ({why}): start demos in free space')
            self._record_pending = True
            return self.get_action()
        elif self.demo is not None and (press_r or press_l or len(self.demo) >= self.args.demo_max_s * FS):
            demo, self.demo = self.demo, None
            self._slow_sticks(False)
            if press_l or len(demo) < self.args.demo_min_s * FS:
                print('\nreplay: demo discarded' + ('' if press_l else ' (too short)'))
                self._restore_controller()
            elif self._start_session(demo):
                return self.get_action()

        if self.demo is not None and self.iface.adaptive_mode:      # z-force rewrites the target's z
            self.iface.adaptive_mode = False
            self.iface.deactivate_adaptive_mode()
            print('\nreplay: no z-force mode while recording')
        if self.iface.act.get('toggle_stiff_z') and self.demo is None:
            self.toggle_stiff_z()
        return RobotExecution.get_action(self)

    def post_step(self, obs, action):
        if self.demo is not None:
            last = self.env.imp.last
            self.demo.add(action[0], obs['state']['actual_pose'],
                          last.get('F_c', np.zeros(6)), last.get('xi', np.zeros(6)))

    def _start_session(self, demo):
        demo.finish(self.args.contact_N)
        if self.args.demo_max_F > 0 and demo.F_max > self.args.demo_max_F:
            print(f'\nreplay: demo discarded: sustained |F| {demo.F_max:.1f} N > --demo_max_F {self.args.demo_max_F} N '
                  f'(the shift budget is {self.args.budget[0]} N, aborts at {self.args.abort_force} N). Press lighter.')
            self._restore_controller()
            return False
        self.session = ReplaySession(self, demo, self.args, self.rng)
        k = len(self.sessions)
        path = getattr(self.env, 'epi_path', None)
        if path is not None:
            demo.save(Path(path) / f'replay_demo{k}.npz')
        s = demo.summary()
        print(f'\nreplay: session {k}: demo {s["duration_s"]:.1f} s, contact {100 * s["contact_frac"]:.0f}%, '
              f'sustained |F| {s["F_max"]:.1f} N (peak {s["F_peak"]:.1f}), normal {np.round(s["normal"], 2).tolist()}')
        return True

    def _end_session(self):
        s = self.session
        self._restore_controller()
        self.iface.targ_pose = np.array(s.last_pose, float)
        self.sessions.append(s.record())
        self.session = None
        self.save_replay_log()
        rec = self.sessions[-1]['trials']
        print(f'\nreplay: session done, {sum(t["aborted"] is None for t in rec)}/{len(rec)} trials clean. Teleop.')

    def save_replay_log(self):
        path = getattr(self.env, 'epi_path', None)
        if path is None:
            return
        recs = self.sessions + ([self.session.record()] if self.session is not None else [])
        tmp = Path(path) / 'replay.json.tmp'
        tmp.write_text(json.dumps({'config': vars(self.args), 'sessions': recs}, separators=(',', ':')))
        os.replace(tmp, Path(path) / 'replay.json')

    def runtime_info(self):
        if self.session is None and self.demo is None:
            return super().runtime_info()
        if self.demo is not None:
            print(f'replay: recording {len(self.demo) / FS:5.1f} s', end='\r')

    def close(self):
        if self.session is not None:
            self.session.stop_reason = self.session.stop_reason or 'exit'
            self.session.done = True
            self._end_session()
        elif self.demo is not None or self._record_pending:
            self._slow_sticks(False)
            self._restore_controller()
        super().close()


def make_parser(description='Demonstrate a motion, then replay it at randomized gains.'):
    """The replay's options (m_ab.py adds its own to this)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--path', type=str, default='../data/excitation-replay', help='Base dataset directory')
    parser.add_argument('--id', type=int, default=None, help='Episode ID (default: next available)')
    parser.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--note', type=str, default='', help='A text note about this episode (surface, ...)')
    parser.add_argument('--images', action=argparse.BooleanOptionalAction, default=False)
    g = parser.add_argument_group('demo')
    g.add_argument('--demo_min_s', type=float, default=1.0)
    g.add_argument('--demo_speed_scale', type=float, default=1.0,
                   help='stick speeds x this while recording (approach speed sets the impact force)')
    g.add_argument('--demo_max_s', type=float, default=30.0, help='recording stops here and the replay starts')
    g.add_argument('--contact_N', type=float, default=3.0, help='|F_c| above this = in contact (the normal)')
    g.add_argument('--demo_max_F', type=float, default=20.0,
                   help='[N] discard a demo whose sustained (0.2 s) |F_c| is above this (0 = keep all)')
    g = parser.add_argument_group('trials')
    g.add_argument('--trials', type=int, default=30,
                   help='max trials per session: many short sessions over different demos beat one long one')
    g.add_argument('--session_s', type=float, default=900.0, help='no new trial after this long')
    g.add_argument('--conditions', nargs='+', default=['raw', 'invlaw'], choices=['raw', 'invlaw'])
    g.add_argument('--ref_every', type=int, default=8, help='every n-th trial at the base gains, raw, no shift; 0 = none')
    g.add_argument('--k_lin', type=float, nargs=2, default=[100., 3000.], help='K range [N/m], log-uniform')
    g.add_argument('--k_rot', type=float, nargs=2, default=[3., 100.], help='K range [Nm/rad], log-uniform')
    g.add_argument('--iso_frac', type=float, default=0.3, help='fraction of trials with K equal on each half')
    g.add_argument('--m_lin', type=float, nargs=2, default=[15., 15.],
                   help='virtual mass range [kg] (linear half), log-uniform; 15 15 = fixed')
    g.add_argument('--m_rot', type=float, nargs=2, default=[0.6, 0.6],
                   help='virtual inertia range [kg m^2] (rotational half), log-uniform, independent of --m_lin; '
                        '0.6 0.6 = fixed')
    g.add_argument('--ring_abort', type=float, default=5.0,
                   help='[mm/s] abort a trial when the commanded velocity rings above this (0.3 s rms, high-pass); 0 = off')
    g.add_argument('--zeta', type=float, nargs=2, default=[0.7, 8.0], help='damping ratio range, log-uniform')
    g.add_argument('--leash_speed', type=float, default=0.5,
                   help='[m/s] env leash target speed during sessions (the arm stays clamped at 0.08); invlaw '
                        'targets over 0.8x this get a lower zeta')
    g.add_argument('--invlaw_max_force', type=float, default=35.0,
                   help='[N] ... or whose spring force |K xi| exceeds this (the leash holds 40 N)')
    g.add_argument('--shift_frac', type=float, default=0.6, help='fraction of trials with a geometry shift')
    g.add_argument('--shift_mm', type=float, default=4.0, help='shift along the contact normal, uniform +-')
    g.add_argument('--budget', type=float, nargs=2, default=[25., 2.0],
                   help='[N, Nm] raw: max |K xi_demo|; invlaw: max |F_demo| + K_n |delta|')
    g = parser.add_argument_group('timing and safety')
    g.add_argument('--prep_s', type=float, default=0.6)
    g.add_argument('--settle_s', type=float, default=0.8, help='hold at the anchor at the base gains')
    g.add_argument('--base_k', type=float, nargs=2, default=[1500., 50.],
                   help='[N/m, Nm/rad] base gains: demo recording, hold between trials, reference trials')
    g.add_argument('--base_zeta', type=float, default=1.0)
    g.add_argument('--gain_ramp_s', type=float, default=0.3)
    g.add_argument('--ramp_s', type=float, default=0.5, help='shortest min-jerk anchor <-> the play\'s start / end')
    g.add_argument('--ramp_speed', type=float, nargs=2, default=[0.05, 0.5],
                   help='[m/s, rad/s] peak speed of those ramps and of the abort return (the leash caps 0.08 m/s)')
    g.add_argument('--rest_s', type=float, default=0.8, help='at the base gains, after the ramp out')
    g.add_argument('--return_s', type=float, default=1.5, help='shortest min-jerk back to the anchor after an abort')
    g.add_argument('--zero_ft_every', type=int, default=8,
                   help='re-zero the F/T sensor at the anchor before every n-th trial (with the reference); 0 = never')
    g.add_argument('--zero_s', type=float, default=0.8, help='hold at the anchor after a zero request')
    g.add_argument('--zero_max_N', type=float, default=6.0, help='[N] no zero above this filtered |F| (contact)')
    g.add_argument('--zero_max_mm', type=float, default=5.0, help='[mm] no zero this far from the anchor')
    g.add_argument('--save_every', type=int, default=10, help='write replay.json every n trials (and at the end)')
    g.add_argument('--wrench_clamp', type=float, nargs=2, default=[60., 6.])
    g.add_argument('--abort_force', type=float, default=35.0, help='[N], filtered')
    g.add_argument('--abort_torque', type=float, default=3.0, help='[Nm], filtered, about the flange')
    return parser


def main():
    args = make_parser().parse_args()

    if args.id is None and not args.debug:
        indices = [int(d.removeprefix('episode')) for d in os.listdir(args.path)
                   if d.startswith('episode') and d.removeprefix('episode').isdigit()] if os.path.exists(args.path) else []
        args.id = max(indices, default=0) + 1
        print(f'Auto-selected episode ID: {args.id}')
    ExcitationReplay(args).run()


if __name__ == '__main__':
    main()
