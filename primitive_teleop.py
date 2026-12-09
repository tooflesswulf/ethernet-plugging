"""
Primitive teleop: teleoperation.py through the intent vocabulary. The operator drives with the
DualSense as usual, but every control step the stick is classified into an intent[arg] label
(robot/intents.py, the rules of ~/analysis/primitive-axes/intents_lib.py, mode- and
contact-aware) and the arm executes that label's canonical command (robot/intent_prototypes.json),
not the raw stick: a stick pushed half-way and fully both give e.g. move_xy[+x sweep] at the
demos' median speed. Try the task with it to feel whether the vocabulary is enough.

    python primitive_teleop.py --path ../data/primitive-teleop [--setpoint 2.0] [--extra]

Buttons as in teleoperation.py: Circle gripper (grip[open | close]: the arm holds until the
fingers stop), Triangle z-force mode, Cross stiff base z, D-pad down move-to-port, D-pad up (or
the plug-in detection) unplug and release, Square exit. Per mode:
    free      L2 (L1 = down) move_z[..], left stick move_xy[..]; nothing: idle (hold)
    z-force   the setpoint ramps by itself to --setpoint (at full L2's 3.1 N/s) and L2 / L1 do
              nothing; before contact any stick is descend[xy | tilt ..] (the loop carries base z),
              after it slide[..]; nothing: descend[none] / idle (hold)
    stiff z   L1 + L2 push_in[press] (base z down), L2 back_off, nothing push_in[hold];
              any other stick push_in[adjust], which has no direction and holds
Free-space rotation alone (rotate[..]) is not in the vocabulary: it holds, unless --extra.

Logged next to rawdata.h5 as primitive.npz, one row per control step on rawdata.h5's
commands/time: t, label, kind ('input', 'none', 'grip', 'scripted'), mode, contact (the online
latch the label used), setpoint, plus config (the args and the prototype table's corpus hash,
JSON). rawdata.h5 itself is unchanged (its commands are the prototype's, its dualsense the stick).
"""
import argparse
import json
import os
import time

import numpy as np

from teleoperation import Teleoperation
from robot.robot_execution import RobotExecution
from robot.env import GRIP_CLOSED
from robot.intents import IntentTracker, Prototypes, PROTOTYPES, command, label

DEFAULT_SETPOINT_N = 2.0     # the demos' median setpoint at contact (p10-p90 1.3-3.2 N)


class PrimitiveTeleop(Teleoperation):
    def __init__(self, args):
        self.args = args
        self.protos = Prototypes(args.prototypes, extra=args.extra)
        self.label, self.kind, self.mode = 'idle', 'none', 'free'
        self._labelled = False          # get_action ran this step (a sequence shadows it)
        self.log = {k: [] for k in ('t', 'label', 'kind', 'mode', 'contact', 'setpoint')}
        self._last_save = time.perf_counter()
        super().__init__(args)
        self.tracker = IntentTracker(self.control_dt)
        # The stick no longer moves the targets, get_action does (from the label's prototype);
        # iface.update still handles Circle, Triangle and Square.
        self.iface.update_pos_mode = self.iface.update_force_mode = lambda act, dt: None

    def args2metadata(self, args):
        meta = super().args2metadata(args)
        meta['primitive_teleop'] = self.config()
        return meta

    def config(self):
        return json.dumps(dict(vars(self.args), corpus_hash=self.protos.meta['corpus_hash']))

    def pre_run(self):
        print('============ PRIMITIVE TELEOP ============')
        print('The stick is classified into intent[arg]; the arm executes the label\'s prototype.')
        print(f'z-force: setpoint ramps to {self.args.setpoint:.1f} N, L2 / L1 ignored. '
              f'rotate[..] {"executes" if self.args.extra else "holds"} (--extra).')
        print('==========================================')

    def get_action(self):
        act = super().get_action()      # Cross, D-pad and plug-in sequences, as teleoperation.py
        if getattr(self, '_interrupt_sequence', None) is not None:
            return act                  # a sequence took over
        iface = self.iface
        self.mode = 'zforce' if iface.adaptive_mode else 'stiff-z' if self.stiff_z else 'free'
        grip = None
        if iface.act.get('right_gripper'):
            grip = 'close' if iface.gripper_state == GRIP_CLOSED else 'open'
        pose = self.last_obs['state']['actual_pose'] if self.last_obs else iface.target_pose
        intent, arg, self.kind = self.tracker.label(iface.dualsense.control, self.mode, np.asarray(pose),
                                                    iface.target_zforce, grip)
        self.label = label(intent, arg)
        iface.targ_pose, iface.targ_zforce = command(iface.target_pose, iface.target_zforce, self.label, self.mode,
                                                     self.protos, self.control_dt, self.args.setpoint)
        self._labelled = True
        return RobotExecution.get_action(self)     # the iface targets, now moved by the prototype

    def post_step(self, obs, action):
        if not self._labelled:
            self.label, self.kind, self.mode = 'scripted', 'scripted', 'scripted'
        self._labelled = False
        L = self.log
        L['t'].append(self.env.commands[-1].time)  # rawdata.h5 commands/time of this step
        L['label'].append(self.label)
        L['kind'].append(self.kind)
        L['mode'].append(self.mode)
        L['contact'].append(self.tracker.contact)   # what this step's label used (observe comes next)
        L['setpoint'].append(action[3] if action[2] else np.nan)
        st = obs['state']
        self.tracker.observe(np.asarray(st['actual_pose']), st['actual_force'][2], st['gripper_width'],
                             zforce=bool(action[2]))
        if time.perf_counter() - self._last_save > 10.0:
            self._last_save = time.perf_counter()
            self.save()

    def save(self):
        path = getattr(self.env, 'epi_path', None)
        if path is None:                # --debug: nothing is recorded
            return
        arrays = {k: np.array(v) for k, v in self.log.items()}
        with open(path / 'primitive.npz.tmp', 'wb') as f:
            np.savez(f, config=self.config(), **arrays)
        os.replace(path / 'primitive.npz.tmp', path / 'primitive.npz')

    def runtime_info(self):
        held = '' if self.protos.executes(self.label) or self.kind != 'input' else '  (not in vocabulary: holding)'
        zf = f'  setpoint {self.iface.target_zforce:3.1f} N' if self.iface.adaptive_mode else ''
        c = '  contact' if self.tracker.contact else ''
        print(f'{self.label:<24s} {self.mode:8s}{zf}{c}{held}'.ljust(90), end='\r')

    def close(self):
        self.save()
        if self.protos.unknown:
            print(f'\nlabels with no prototype (held): {sorted(self.protos.unknown)}')
        super().close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Teleoperation through the intent vocabulary (primitive prototypes)')
    parser.add_argument('--path', type=str, default='../dataset/ethernet-primitive', help='Base dataset directory')
    parser.add_argument('--id', type=int, default=None, help='Episode ID (default: next available)')
    parser.add_argument('-d', '--debug', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--setpoint', type=float, default=DEFAULT_SETPOINT_N,
                        help='[N] z-force setpoint the Triangle ramps to (the demos: ~2 N)')
    parser.add_argument('--extra', action=argparse.BooleanOptionalAction, default=False,
                        help='execute rotate[..] (rotation with no descent, not in the vocabulary) instead of holding')
    parser.add_argument('--prototypes', type=str, default=str(PROTOTYPES), help='label -> twist table')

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
    teleop = PrimitiveTeleop(args)
    teleop.run()
