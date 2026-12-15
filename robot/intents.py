"""
Operator intents for primitive teleop (primitive_teleop.py): the stick, classified online into
intent[arg] labels, and the canonical command (prototype) each label executes.

The classifier is a port of ~/analysis/primitive-axes/intents_lib.py (operator_command,
rotation_command, _rot_arg, classify, contact_mask), the source of truth: same constants, same
rules, one control step at a time. The stick deflection s is DualSense.control, which scales the
sticks exactly as intents_lib.stick_channels does (8-count deadzone, raw / 128 clipped; L1 / R1
flip the triggers). Where online differs from the offline labelling:
    - contact latches when the CONTACT_HOLD run completes, on a backward-difference vz; offline
      the onset is backed up to where the descent slowed and vz is centred. So online contact
      comes ~0.1-0.3 s later, and stick input in that gap is descend[..] rather than slide[..].
    - no carry-over, lead or run smoothing: they exist to label the robot's motion after the
      fact, not to command it. No input is idle (push_in[hold] in stiff z, descend[none] while
      the force loop carries the arm down).
    - z-force mode ignores L2 / L1 throughout (intents_lib only before contact): raising the
      setpoint is part of entering force mode, which primitive_teleop.py ramps by itself, and
      press is not in the vocabulary.
No hardware imports: scripts/test_primitive_teleop.py runs all of it on logged demos.
"""
from collections import deque
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation as R

# ---- intents_lib.py constants (keep identical) ----
ACTIVE = 0.05              # |c| above which a stick channel counts as input (the stick deadzone is 8/128 = 0.06)
SECOND = 0.35              # a second channel counts when it is >= SECOND x the largest one
NUDGE = 0.3                # stick deflection below this is a nudge, at or above a sweep
CONTACT_F = 0.8            # N; z-force contact onset: filtered Fz above this ...
CONTACT_VZ = -0.003        # m/s; ... while the force loop's descent has stopped (vz above this) ...
CONTACT_HOLD = 0.1         # s; ... both for this long. Latched for the rest of the z-force window.
DESCEND_VZ = -0.002        # m/s; the z-force loop counts as descending below this
APPROACH_SP = 0.5          # N; before contact, a setpoint above this means the loop is (about to be) descending
STILL_FOR = 0.2            # s; after contact the loop's descent counts only once it lasts this long
ROT_FULL = np.r_[0.225, 0.225, 0.45]     # rad/s at full deflection: rx, ry (0.25 x 0.9), rz (0.25 x 1.8)
CH = ['x', 'y', 'z', 'rx', 'ry', 'rz']
GROUP = np.array([0, 0, 1, 2, 2, 2])        # xy / z / rot
# ---- online only ----
FZ_CUTOFF = 10.            # Hz; load_signals' first-order low-pass on the raw force
VZ_WIN = 0.1               # s; vz over the last VZ_WIN (load_signals: a window of this length, centred)
GRIP_SETTLE = 0.2          # s; a grip lasts at least this long, until the fingers have been still this long ...
GRIP_STILL = 1.0           # mm/s; ... (mean |width speed| below this) ...
GRIP_MAX = 1.5             # s; ... or at most this long (load_signals' grip windows)
SETPOINT_RATE = 3.125      # N/s; full L2 in z-force mode (0.625 x RobotExecution's forcespeed 5)
PROTOTYPES = Path(__file__).with_name('intent_prototypes.json')

XY = ['+x', '−x', '+y', '−y']        # U+2212 minus, as intents_lib labels
ROT = ['+rx', '−rx', '+ry', '−ry', '+rz', '−rz']
_SW = [f'{a} {s}' for a in XY for s in ('nudge', 'sweep')]
# every label the online classifier can produce, in the vocabulary ...
VOCABULARY = (['move_z[down]', 'move_z[up]'] + [f'move_z[down xy {a}]' for a in XY]
              + [f'move_z[down tilt {r}]' for r in ROT]
              + ['descend[none]'] + [f'descend[xy {a}]' for a in XY] + [f'descend[tilt {r}]' for r in ROT]
              + [f'move_xy[{a}]' for a in _SW]
              + ['grip[open]', 'grip[close]']
              + [f'slide[{a}]' for a in _SW + ROT]
              + ['push_in[press]', 'push_in[hold]', 'push_in[adjust]', 'back_off', 'idle'])
# ... and outside it (intents_lib.EXTRA): rotation with no descent. press is not reached online.
EXTRA = [f'rotate[{r}]' for r in ROT]


def label(intent, arg):
    return f'{intent}[{arg}]' if arg else intent


def operator_command(s):
    # Stick deflection (LX, LY, L2, RX, RY, R2) -> signed command in the operator's axes: base x, y, z and the stick
    # rotation channels, the same in every mode (interface.flip_actions). 1 = full deflection = 50 mm/s, 12.9 deg/s
    # (rx, ry), 25.8 deg/s (rz).
    return np.array([-s[1], -s[0], s[2], s[3], s[4], s[5]], float)


def rotation_command(c, zforce, Rm):
    # Stick rotation channels -> commanded angular velocity in base axes (rad/s). Free / stiff z: tool rx, tool ry,
    # base rz (interface.update_pos_mode); z-force: base +rx, -ry, -rz (update_force_mode composes globally).
    # Rm: tool orientation (3, 3).
    d = c[3:] * ROT_FULL
    if zforce:
        return d * np.r_[1, -1, -1]
    return Rm[:, :2] @ d[:2] + np.r_[0, 0, d[2]]


def _signed(k, val):
    return ('+' if val > 0 else '−') + CH[k]


def _rot_arg(w):
    # rotation argument: the base axis nearest the commanded angular velocity
    k = int(np.abs(w).argmax())
    return _signed(3 + k, w[k])


def classify(c, mode, contact=False, descending=False, w=None):
    # One step with stick input -> (intent, arg); intents_lib.classify without the snap / share diagnostics.
    # mode: 'free', 'zforce' or 'stiff-z'. w: rotation_command(c, ...), so rotation arguments are base axes in every mode.
    a = np.abs(c); k = int(a.argmax()); m = a[k]
    on = a >= SECOND * m
    g = GROUP[k]
    rarg = _rot_arg(w) if w is not None and np.abs(w).max() > 0 else ''
    xy_arg = f"{_signed(k, c[k])} {'nudge' if m < NUDGE else 'sweep'}"
    if mode == 'free':
        if c[2] < 0 and on[2]:                          # trigger down: descent, subgroup from what rides along
            if on[4]: return 'move_z', 'down tilt ' + rarg
            if on[0] or on[1]:
                kx = int(np.abs(c[:2]).argmax())
                return 'move_z', 'down xy ' + _signed(kx, c[kx])
            if g == 1: return 'move_z', 'down'
        if g == 1: return 'move_z', 'up'
        if g == 0: return 'move_xy', xy_arg
        return 'rotate', rarg
    if mode == 'zforce' and not contact:
        if g == 0: return ('descend', 'xy ' + _signed(k, c[k])) if descending else ('move_xy', xy_arg)
        return ('descend', 'tilt ' + rarg) if descending else ('rotate', rarg)
    if mode == 'zforce':
        if g == 1: return 'press', 'up' if c[2] > 0 else 'down'     # offline only: online zeroes the setpoint channel
        if g == 0: return 'slide', xy_arg
        return 'slide', rarg
    # stiff-z
    if g == 1: return ('back_off', '') if c[2] > 0 else ('push_in', 'press')
    return 'push_in', 'adjust'


class ContactDetector:
    """
    z-force contact (intents_lib.contact_mask), online: latched once the filtered Fz is above
    CONTACT_F with the force loop's descent stopped (vz above CONTACT_VZ), both for CONTACT_HOLD;
    cleared when force mode ends. The force filter and vz run in every mode.
    """

    def __init__(self, dt):
        self.dt = dt
        self.a = 1 - np.exp(-2 * np.pi * FZ_CUTOFF * dt)
        self.nh = int(round(CONTACT_HOLD / dt))
        self.z = deque(maxlen=int(round(VZ_WIN / dt)) + 1)
        self.Fz, self.vz = None, 0.
        self.run, self.contact = 0, False

    def update(self, Fz, z, zforce):
        self.Fz = Fz if self.Fz is None else self.Fz + self.a * (Fz - self.Fz)
        self.z.append(z)
        self.vz = (self.z[-1] - self.z[0]) / ((len(self.z) - 1) * self.dt) if len(self.z) > 1 else 0.
        if not zforce:
            self.run, self.contact = 0, False
        elif not self.contact:
            ok = self.Fz > CONTACT_F and self.vz > CONTACT_VZ
            self.run = self.run + 1 if ok else 0
            self.contact = self.run >= self.nh
        return self.contact


class IntentTracker:
    """
    One label per control step. observe() takes every step's obs (scripted ones too: it keeps the
    force filter, vz and contact latch current); label() classifies the stick against what
    observe() has seen so far, at get_action time.
    """

    def __init__(self, dt):
        self.dt = dt
        self.det = ContactDetector(dt)
        self.ns = int(round(STILL_FOR / dt))
        self.down = 0                   # steps the loop has been descending
        self.dw = deque(maxlen=int(round(GRIP_SETTLE / dt)))      # |gripper width speed|, mm/s
        self.width = None
        self.grip = None                # (arg, steps since Circle) while a grip lasts

    @property
    def contact(self):
        return self.det.contact

    def observe(self, pose, Fz, width, zforce):
        """pose: actual TCP pose; Fz: raw base z force [N]; width: gripper width [mm]; zforce: force mode on."""
        self.det.update(Fz, pose[2], zforce)
        self.down = self.down + 1 if self.det.vz < DESCEND_VZ else 0
        if self.width is not None:
            self.dw.append(abs(width - self.width) / self.dt)
        self.width = width

    def _grip(self, toggle):
        # Circle: grip[open | close] until the fingers stop (>= GRIP_SETTLE, still for GRIP_SETTLE) or GRIP_MAX
        if toggle:
            self.grip = (toggle, 0)
        if self.grip is None:
            return None
        arg, n = self.grip
        n += 1
        still = len(self.dw) == self.dw.maxlen and np.mean(self.dw) < GRIP_STILL
        self.grip = None if n * self.dt >= GRIP_MAX or (n * self.dt > GRIP_SETTLE and still) else (arg, n)
        return arg

    def label(self, s, mode, pose, setpoint, grip_toggle=None):
        """
        s: stick deflection (DualSense.control); mode: 'free', 'zforce', 'stiff-z' or 'scripted';
        pose: actual TCP pose (its orientation turns the free-space stick into base axes);
        setpoint: z-force setpoint [N]; grip_toggle: 'open' / 'close' on the step Circle toggled
        the gripper. Returns (intent, arg, kind), kind one of 'input', 'none', 'grip', 'scripted'.
        """
        if mode == 'scripted':
            self.grip = None
            return 'scripted', '', 'scripted'
        arg = self._grip(grip_toggle)
        if arg:
            return 'grip', arg, 'grip'
        zforce = mode == 'zforce'
        c = operator_command(s)
        if zforce:
            c[2] = 0.                   # L2 / L1 do nothing in force mode (see the docstring)
        if (np.abs(c) > ACTIVE).any():
            descending = self.det.vz < DESCEND_VZ or (not self.contact and setpoint > APPROACH_SP)
            w = rotation_command(c, zforce, R.from_rotvec(pose[3:]).as_matrix())
            return *classify(c, mode, self.contact, descending, w), 'input'
        if zforce:                      # the force loop carries the arm down: the approach, or the plug dropping in
            loop_down = self.down >= self.ns if self.contact else self.down > 0
            return ('descend', 'none', 'none') if loop_down else ('idle', '', 'none')
        if mode == 'stiff-z':
            return 'push_in', 'hold', 'none'
        return 'idle', '', 'none'


# ============================================================
# Prototypes: what each label commands
# ============================================================
class Prototypes:
    """
    A vocabulary file (scripts/export_intent_prototypes.py): the label list and what each label
    commands. Several can coexist (robot/intent_prototypes.json is the default); pick one with
    --prototypes. Keys:
        labels      label -> entry. A twist entry is the canonical commanded twist in base axes
                    (v m/s, w rad/s). An entry with "kind": "wiggle" is a sinusoid along a base
                    axis, centred where the label starts: v(t) = axis * amp_m * omega * cos(omega t),
                    omega = 2 pi / period_s, t = time since the label started (plus lean_v, m/s;
                    its v / w are the mean, lean_v).
        vocabulary  the ordered label list (what scripts/intent_dataset.py --vocab trains on);
                    files without it (the original intent_prototypes.json) are VOCABULARY + EXTRA.
    Labels outside the vocabulary hold, as do extra ones unless `extra`.
    """

    def __init__(self, path=PROTOTYPES, extra=False):
        self.path = str(path)
        with open(path) as f:
            self.meta = json.load(f)
        self.labels = list(self.meta.get('vocabulary', VOCABULARY + EXTRA))
        self.table = {k: (np.array(e['v'], float), np.array(e['w'], float), e)
                      for k, e in self.meta['labels'].items()}
        self.wiggles = {k: (np.array(e['axis'], float), float(e['amp_m']), 2 * np.pi / float(e['period_s']),
                            np.array(e.get('lean_v', [0., 0., 0.]), float))
                        for k, e in self.meta['labels'].items() if e.get('kind') == 'wiggle'}
        self.extra = extra
        self.unknown = set()            # labels with no entry (should not happen; held)

    def executes(self, lab):
        return lab in self.table and (not self.table[lab][2]['extra'] or self.extra)

    def twist(self, lab, t=0.):
        """The label's command t s after it started (only wiggles depend on t)."""
        if not self.executes(lab):
            if lab not in self.table:
                self.unknown.add(lab)
            return np.zeros(3), np.zeros(3)
        if lab in self.wiggles:
            axis, amp, om, lean = self.wiggles[lab]
            return axis * amp * om * np.cos(om * t) + lean, np.zeros(3)
        v, w, _ = self.table[lab]
        return v, w

    def mean_twist(self, lab):
        """The label's average command (a wiggle's is its lean): for expected-twist mixing."""
        if not self.executes(lab):
            return np.zeros(3), np.zeros(3)
        v, w, _ = self.table[lab]
        return v, w


class LabelClock:
    """Time since the executed label last changed, one control step at a time (for wiggles)."""

    def __init__(self, dt):
        self.dt, self.label, self.n = dt, None, 0

    def __call__(self, lab):
        if lab == self.label:
            self.n += 1
        else:
            self.label, self.n = lab, 0
        return self.n * self.dt


def integrate(pose, v, w, dt):
    """pose + one step of a base-frame twist: translation along base axes, rotation about base axes."""
    p = np.array(pose, float)
    p[:3] += np.asarray(v) * dt
    if np.any(w):                   # a hold leaves the rotation vector exactly as it was
        p[3:] = (R.from_rotvec(np.asarray(w) * dt) * R.from_rotvec(p[3:])).as_rotvec()
    return p


def command(pose, setpoint, lab, mode, protos, dt, sp_target, t_label=0.):
    """
    One control step of primitive teleop: (target pose, z-force setpoint) after executing `lab`
    from (pose, setpoint). In z-force mode base z belongs to the force loop (env overwrites it),
    and the setpoint ramps to sp_target at SETPOINT_RATE (the operator's full-L2 rate).
    """
    v, w = protos.twist(lab, t_label)
    return command_twist(pose, setpoint, v, w, mode, dt, sp_target)


def command_twist(pose, setpoint, v, w, mode, dt, sp_target):
    """command() for a given base-frame twist (v m/s, w rad/s) instead of a label's prototype."""
    if mode == 'zforce':
        v = np.asarray(v) * np.r_[1, 1, 0]
        setpoint = setpoint + np.clip(sp_target - setpoint, -SETPOINT_RATE * dt, SETPOINT_RATE * dt)
    return integrate(pose, v, w, dt), setpoint
