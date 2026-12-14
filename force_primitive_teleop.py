"""
Force primitive teleop: primitive_teleop.py, but each label is executed as a FORCE, not a twist.
The stick is classified into intent[arg] exactly as there; the label's prototype twist (v, w)
becomes the wrench W = D (v, w), with D the admittance damping. In free space the admittance
then moves the arm at D^-1 W = (v, w), as before; against a surface it pushes with W, whatever
the arm's position. When an axis has no command, nothing on it is wound up: it follows the arm
for RELEASE_S (a pressed contact unloads to within the 1.5 N deadband), then holds there, softly
(K). So letting go of the stick after pressing hard leaves ~0 N, where primitive_teleop.py keeps
the wound-up spring (offline: 14 N held vs ~2 N, check_force_teleop.py in
~/analysis/primitive-blend-sim).

    python force_primitive_teleop.py --path ../data/force-primitive-teleop [--leash 55 6]

How a wrench is sent (no controller change): feedforward OFF for the whole run (every target
move is a note_target_jump), and every step the target is the arm's pose + K^-1 W on the
commanded axes, so the spring pushes with exactly W: M dV + D V = W + F_ext. Uncommanded
translation axes, and the rotation when no torque is commanded, stay at an anchor, the arm's pose
RELEASE_S after their command ended. The commanded wrench rises at most at --rise (N/s, Nm/s)
and drops to zero at once. The measured wrench's input clamp (25 N, 2 Nm in fdcc.toml) is raised
for the run to leash + deadband + CLAMP_MARGIN: below it a contact could never balance a
command above clamp - deadband, and the arm would keep driving into it.

Per mode (labels as primitive_teleop.py):
    free      move_z / move_xy: W = D v. No input (idle): hold at the anchor.
    z-force   base z is NOT env's z-force loop (it integrates the force error into a target that,
              with the feedforward off, lags D/K = 3.3 s), but a force: before contact (the
              tracker's latch) -D * env.zforce_max_speed, i.e. the loop's 10 mm/s descent; after
              it, -(setpoint - deadband), so the measured Fz settles near the setpoint. The
              setpoint ramps as in primitive_teleop.py. slide / descend[xy | tilt]: W = D (v, w).
              rawdata.h5 commands/adaptive_mode is then False; primitive.npz mode says 'zforce'.
    stiff z   push_in[press] / back_off: W_z = D v_z (38 / 25 N) along base z; push_in[hold],
              push_in[adjust]: hold at the anchor, so the press is let go.
The fdcc.toml leash still caps the spring push at [teleop] leash_N (40 N, 2.5 Nm). That caps
speed at leash / D: move_xy[.. sweep] (48 mm/s) and move_z (40-50 mm/s) run at <= 40 mm/s, and
rotations at <= 0.125 rad/s (slide[+-rz] is 0.19-0.26). --leash N Nm raises it for this run.
Pressing with a free-space label (L2 on move_z[down], 50 mm/s) therefore pushes with the full
leash at once (offline: 40 N, vs 10-15 N building up in primitive_teleop.py); --fmax caps |F|,
and with it the free-space speed.
A vocabulary with wiggles is refused (a wiggle is a position curve; see the primitive-blend-sim notes).

Sequences (Cross gains, D-pad move-to-port and unplug, the plug-in autodetect) run as in
teleoperation.py, with the feedforward back on while they run. After any gain change the hold
offset fdcc.py keeps (step 2a) is dropped (env.reanchor), so it cannot leave a preload behind.

Logged as primitive_teleop.py's primitive.npz, plus wrench: the commanded wrench per step
(base axes [N, Nm]; NaN on scripted steps).
"""
import argparse
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from primitive_teleop import PrimitiveTeleop, DEFAULT_SETPOINT_DELTA_N
from teleoperation import Teleoperation
from robot.env import GRIP_CLOSED, URPose
from robot.intents import PROTOTYPES, SETPOINT_RATE, label

RISE = (300.0, 30.0)            # [N/s, Nm/s] default rise rate of the commanded wrench (~0.15 s to a sweep)
LEASH_SPEED = (2.0, 20.0)       # [m/s, rad/s] how fast the leash may walk the target: the rise rate, not
                                # the leash, should shape the force (at its default the leash ramps K * 80 mm/s)
RELEASE_S = 0.3                 # [s] an axis whose command ended follows the arm this long before it anchors
CLAMP_MARGIN = (5.0, 0.5)       # [N, Nm] the wrench input clamp is raised to leash + deadband + this


def base_gains(G, frame, Rt):
    """Six admittance gains on imp's axes -> (3x3 translational, 3x3 rotational) on base axes."""
    G = np.asarray(G, float)
    if frame == 'base':
        return np.diag(G[:3]), np.diag(G[3:])
    return Rt @ np.diag(G[:3]) @ Rt.T, Rt @ np.diag(G[3:]) @ Rt.T


def rise_limit(W, W_prev, step):
    """Each component of W rises from W_prev by at most `step` (6,); smaller or opposite: at once (from 0)."""
    same = np.sign(W) == np.sign(W_prev)
    start = np.where(same, np.abs(W_prev), 0.0)
    return np.sign(W) * np.minimum(np.abs(W), start + step)


def force_target(pose, anchor, W, Kl, Kr, on):
    """
    The target that makes the spring push with W (base [N, Nm]) from the arm's pose, and the
    updated anchor. on (4,): base x, y, z, rotation follow the arm (commanded, or just released).
    Those translation axes: pose + Kl^-1 F (and the anchor follows the arm); the others: the
    anchor. Rotation: R(Kr^-1 tau) * R(pose) when on, else the anchor's.
    """
    pose, anchor = np.asarray(pose, float), np.array(anchor, float)
    target = anchor.copy()
    off = np.linalg.solve(Kl, W[:3])
    target[:3] = np.where(on[:3], pose[:3] + off, anchor[:3])
    anchor[:3] = np.where(on[:3], pose[:3], anchor[:3])
    if on[3]:
        target[3:] = (R.from_rotvec(np.linalg.solve(Kr, W[3:])) * R.from_rotvec(pose[3:])).as_rotvec()
        anchor[3:] = pose[3:]
    return target, anchor


class ForcePrimitiveTeleop(PrimitiveTeleop):
    def __init__(self, args):
        super().__init__(args)
        wiggles = getattr(self.protos, 'wiggles', {})     # set only where Prototypes supports wiggle entries
        if wiggles:
            raise SystemExit(f'{args.prototypes} has wiggles {sorted(wiggles)}: not supported here')
        self.log['wrench'] = []
        self.W = np.zeros(6)            # commanded wrench, base axes
        self.anchor = None              # where uncommanded axes hold
        self._own = False               # the previous step was ours (not a sequence's)
        self._saved_leash = None
        self.since = np.full(4, np.inf)  # [s] since base x, y, z, rotation last had a command

    def pre_run(self):
        super().pre_run()
        env = self.env
        p = env.imp.p
        self._saved_leash = (env.leash_N.copy(), env.leash_speed, np.array(p.clamp, float))
        if self.args.leash is not None:
            env.leash_N = np.array(self.args.leash, float)
        # A commanded force the measured one cannot balance (above clamp - deadband: 23.5 N at the toml
        # clamp) drives the arm on into the surface; the leash bounds the command, so clamp above it
        p.clamp = np.maximum(p.clamp, env.leash_N + np.asarray(p.deadband, float) + CLAMP_MARGIN)
        env.leash_speed = np.array(LEASH_SPEED, float)
        env.set_feedforward(False)
        D = np.asarray(env.imp.p.D, float)
        print('FORCE COMMANDS: label twist -> wrench D (v, w); no input holds where the arm is (no preload).')
        print(f'leash {env.leash_N[0]:.0f} N / {env.leash_N[1]:.1f} Nm: speed caps '
              f'{1e3 * env.leash_N[0] / D[0]:.0f} mm/s, {env.leash_N[1] / D[3]:.3f} rad/s (--leash raises them); '
              f'wrench clamp {p.clamp[0]:.1f} N / {p.clamp[1]:.2f} Nm for this run')

    def get_action(self):
        act = Teleoperation.get_action(self)        # Cross, D-pad and plug-in sequences
        if getattr(self, '_interrupt_sequence', None) is not None:
            self._own = False
            return act                              # a sequence took over (it turns the feedforward on)
        iface, env, imp = self.iface, self.env, self.env.imp
        mode = 'zforce' if iface.adaptive_mode else 'stiff-z' if self.stiff_z else 'free'
        if mode == 'zforce' and self.mode != 'zforce':
            reading = float(iface.target_zforce)    # Triangle set it to the filtered Fz reading
            self.sp_target = self.args.setpoint if self.args.setpoint is not None else reading + self.args.setpoint_delta
            self.zforce_entries.append((time.time() - self.env.t0, reading, self.sp_target))
            print(f'\nz-force: Fz reading {reading:.2f} N, setpoint -> {self.sp_target:.2f} N')
        self.mode = mode
        grip = None
        if iface.act.get('right_gripper'):
            grip = 'close' if iface.gripper_state == GRIP_CLOSED else 'open'
        pose = np.asarray(self.last_obs['state']['actual_pose'] if self.last_obs else iface.target_pose, float)
        intent, arg, self.kind = self.tracker.label(iface.dualsense.control, mode, pose, iface.target_zforce, grip)
        self.label = label(intent, arg)

        # label -> wrench
        Rt = R.from_rotvec(pose[3:]).as_matrix()
        Kl, Kr = base_gains(imp.K, imp.frame, Rt)
        Dl, Dr = base_gains(imp.D, imp.frame, Rt)
        v, w = self.protos.twist(self.label)
        W = np.r_[Dl @ v, Dr @ w]
        setpoint = iface.target_zforce
        if mode == 'zforce':
            setpoint += np.clip(self.sp_target - setpoint, -SETPOINT_RATE * self.control_dt, SETPOINT_RATE * self.control_dt)
            if self.tracker.contact:
                W[2] = -max(setpoint - float(np.asarray(imp.p.deadband)[0]), 0.0)
            else:
                W[2] = -Dl[2, 2] * env.zforce_max_speed
        if self.args.fmax is not None:              # |F| cap: also the free-space speed cap, fmax / D
            W[:3] *= min(1.0, self.args.fmax / max(np.linalg.norm(W[:3]), 1e-9))
        if not self._own:                           # start, or back from a sequence: from rest, here
            self.W, self.anchor, self.since = np.zeros(6), pose.copy(), np.full(4, np.inf)
        W = rise_limit(W, self.W, np.repeat(np.asarray(self.args.rise, float), 3) * self.control_dt)
        cmd = np.r_[W[:3] != 0, np.any(W[3:] != 0)]
        self.since = np.where(cmd, 0.0, self.since + self.control_dt)
        target, self.anchor = force_target(pose, self.anchor, W, Kl, Kr, self.since < RELEASE_S)

        self.W, self._own, self._labelled = W, True, True
        iface.targ_pose, iface.targ_zforce = target.copy(), setpoint
        env.set_feedforward(False)                  # sequences turn it back on when they end
        self._drop_hold()
        return URPose(*target), iface.gripper_state, False, setpoint

    def _drop_hold(self):
        """After a gain change (Cross, a sequence's restore) fdcc keeps the held spring force as an
        offset on every later target; here that would be a preload no command asked for."""
        imp = self.env.imp
        hp, Rh = imp.hold
        if imp._ramp is None and (np.any(hp != 0) or not np.allclose(Rh, np.eye(3))):
            self.env.reanchor()

    def post_step(self, obs, action):
        if not self._labelled:
            self.label, self.kind, self.mode = 'scripted', 'scripted', 'scripted'
            self._own = False
        L = self.log
        L['t'].append(self.env.commands[-1].time)
        L['label'].append(self.label)
        L['kind'].append(self.kind)
        L['mode'].append(self.mode)
        L['contact'].append(self.tracker.contact)
        L['setpoint'].append(action[3] if self.mode == 'zforce' else np.nan)
        L['wrench'].append(self.W.copy() if self._labelled else np.full(6, np.nan))
        self._labelled = False
        st = obs['state']
        self.tracker.observe(np.asarray(st['actual_pose']), st['actual_force'][2], st['gripper_width'],
                             zforce=self.mode == 'zforce')
        if time.perf_counter() - self._last_save > 10.0:
            self._last_save = time.perf_counter()
            self.save()

    def runtime_info(self):
        F, tq = self.W[:3], self.W[3:]
        zf = f'  setpoint {self.iface.target_zforce:3.1f} N' if self.mode == 'zforce' else ''
        c = '  contact' if self.tracker.contact else ''
        print(f'{self.label:<24s} {self.mode:8s} F [{F[0]:5.1f} {F[1]:5.1f} {F[2]:5.1f}] N '
              f'|tau| {np.linalg.norm(tq):4.2f}{zf}{c}'.ljust(100), end='\r')

    def close(self):
        if self._saved_leash is not None:
            self.env.leash_N, self.env.leash_speed, self.env.imp.p.clamp = self._saved_leash
        self.env.set_feedforward(True)
        super().close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Primitive teleop with each label executed as a force (W = D * twist)')
    parser.add_argument('--path', type=str, default='../dataset/force-primitive-teleop', help='Base dataset directory')
    parser.add_argument('--id', type=int, default=None, help='Episode ID (default: next available)')
    parser.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--setpoint_delta', type=float, default=DEFAULT_SETPOINT_DELTA_N,
                        help='[N] after Triangle the setpoint ramps to the Fz reading + this (the demos: ~1.8 N)')
    parser.add_argument('--setpoint', type=float, default=None,
                        help='[N] absolute z-force setpoint instead of the reading + --setpoint_delta')
    parser.add_argument('--extra', action=argparse.BooleanOptionalAction, default=False,
                        help='execute rotate[..] (rotation with no descent, not in the vocabulary) instead of holding')
    parser.add_argument('--prototypes', type=str, default=str(PROTOTYPES),
                        help='vocabulary file (no wiggles): label list and each label\'s twist')
    parser.add_argument('--leash', type=float, nargs=2, default=None, metavar=('N', 'Nm'),
                        help='spring push cap for this run (default fdcc.toml [teleop] leash_N, 40 N 2.5 Nm); '
                             'the speed cap is leash / D')
    parser.add_argument('--fmax', type=float, default=None,
                        help='[N] cap on the commanded |F| (default: only the leash caps it). Pressing with a '
                             'free-space label pushes this hard; free-space speed is capped at fmax / D')
    parser.add_argument('--rise', type=float, nargs=2, default=list(RISE), metavar=('N_s', 'Nm_s'),
                        help='the commanded wrench rises at most this fast (it drops at once)')

    args = parser.parse_args()
    if args.id is None and not args.debug:
        indices = [
            int(d.removeprefix('episode'))
            for d in os.listdir(args.path)
            if d.startswith('episode') and d.removeprefix('episode').isdigit()
        ] if os.path.exists(args.path) else []
        args.id = max(indices, default=0) + 1
        print(f'Auto-selected episode ID: {args.id}')

    if not args.debug:
        print(f"Saving data to: {args.path}, Episode {args.id}")
    os.makedirs(args.path, exist_ok=True)
    ForcePrimitiveTeleop(args).run()
