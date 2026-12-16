"""
DAgger on an insert intent classifier: the seated-gated evaluation (eval_seated.py --executor intent), with the
operator's DualSense sticks overriding or correcting the policy during insert.

    python agent/eval/dagger_intents.py --dagger override --log_dir ../data/dagger-intents/kernel-h1 \\
        --insert_ckpt ../ckpts/intent-seated-kernel-h1/ckpt_best.pth --insert_prototypes robot/vocab_taps.json

The sticks move the plug exactly as in teleoperation.py (the interface's own update_pos_mode / update_force_mode,
same speeds and axes; in z-force mode L2 / R2 move the setpoint), so what the operator does is recorded, and later
labelled by intents_lib, the way the demos were:

    --dagger override   any stick input takes over: the policy's command is dropped and only the operator's runs,
                        and the operator keeps control until --release_s without input (the arm holds in between,
                        as the operators paused between taps). The policy keeps predicting (logged) but cannot
                        switch modes while the operator has control; its done claims are off then too, unless
                        --claims_while_human. When control returns, the policy continues from where the operator
                        left the target.
    --dagger residual   the operator's motion is added to the policy's every control step (its labels, mode and
                        done keep running): a nudge on top of what the policy does.

Everything else is eval_seated.py's (its flags apply): Cross claims seated / confirms, Circle rejects a claim,
DpadUp gives up, Square aborts. Triangle does nothing (the policy sets the modes). Combine with
--weight_decay 1000 --taper 0 to act on the latest chunk only.

The insert model: --insert_ckpt, else <log_dir>/model/current.pth (agent/pretrain/train_dagger.py points it at
the latest DAgger round) if it exists, else BASE_CKPT.

Logged, besides eval_seated.py's files: intents.npz gets per control step 'human' (the operator had control, or
was correcting) and 'stick' (the flipped 6-DoF deflection, as interface.update_*_mode take it); dagger.npz holds
them for insert alone, with t_raw on the rawdata.h5 clock, the mode (override / residual) and the policy's label
in effect, for aggregating into the next insert dataset (human frames: the operator's input, labelled by
intents_lib from rawdata.h5's dualsense; policy frames: no operator label).
"""
from agent.eval.eval_seated import SeatedIntents, make_parser, build
from robot.env import URPose, GRIP_CLOSED
import numpy as np
import os
import pathlib
import time

BASE_CKPT = '../ckpts/intent-seated-kernel-h1/ckpt_best.pth'


class DaggerIntents(SeatedIntents):
    def __init__(self, *args, dagger='override', deadzone=0.05, release_s=1.0, claims_while_human=False, **kwargs):
        assert dagger in ('override', 'residual'), dagger
        super().__init__(*args, **kwargs)
        self.dagger, self.deadzone, self.release_s = dagger, deadzone, release_s
        self.claims_while_human = claims_while_human
        self.human, self.stick = False, np.zeros(6)
        self._t_input = -np.inf
        self._freeze_mode = False
        self.log.update(human=[], stick=[])
        self.config.update(dagger=dagger, deadzone=deadzone, release_s=release_s,
                           claims_while_human=claims_while_human)

    # ------------------------------------------------------------ control
    def set_mode(self, mode):
        if self._freeze_mode:
            return                  # the operator has control: the policy's labels do not switch modes
        super().set_mode(mode)

    def _operator_step(self):
        """One teleop step of the stick onto the interface's target (teleoperation.py's mapping)."""
        iface = self.iface
        act = {'right_delta': np.array(iface.act['right_delta'], float)}     # a copy: update_force_mode edits it
        cls = type(iface)
        if iface.adaptive_mode:
            cls.update_force_mode(iface, act, self.control_dt)
        else:
            cls.update_pos_mode(iface, act, self.control_dt)

    def get_action(self):
        if self.phase != 'insert':
            self.human = False
            return super().get_action()
        iface = self.iface
        self.stick = np.array(iface.act['right_delta'], float)              # flipped by iface.update this tick
        active = bool(np.abs(self.stick).max() > self.deadzone)
        now = time.time()
        if active:
            self._t_input = now
        if self.dagger == 'override':
            self.human = now - self._t_input < self.release_s
        else:
            self.human = active
        override = self.dagger == 'override' and self.human
        self._freeze_mode = override
        thr = self._thr
        if self.human and not self.claims_while_human:
            self._thr = np.inf      # SeatedGate reads it into done_threshold
        before = (iface.targ_pose.copy(), float(iface.targ_zforce))
        try:
            out = super().get_action()
        finally:
            self._thr, self._freeze_mode = thr, False
        if self.phase != 'insert' or not self.human:
            return out              # a hand-over (confirm, unplug) or the policy alone
        if override:
            iface.targ_pose, iface.targ_zforce = before     # drop the policy's step
        self._operator_step()
        self._stepped = True
        grip = out[1] if out is not None else (self.last_action[1] if self.last_action is not None else GRIP_CLOSED)
        return URPose(*iface.target_pose), grip, iface.adaptive_mode, iface.target_zforce

    # ------------------------------------------------------------ logging
    def post_step(self, obs, action):
        self.log['human'].append(bool(self.human) and self.phase == 'insert')
        self.log['stick'].append(self.stick.copy() if self.phase == 'insert' else np.zeros(6))
        super().post_step(obs, action)

    def runtime_info(self):
        if self.phase == 'insert' and self.human:
            st = self.last_obs['state']
            print(f'insert    OPERATOR ({self.dagger})  policy: {self.executor.label:<22s} {self.mode:7s} '
                  f'fz {st["filtered_force"][2]:6.2f}', end='\r')
            return
        super().runtime_info()

    def save_episode(self):
        plugged = super().save_episode()
        if self.env.dataset_path is None:
            return plugged
        L = {k: np.array(v) for k, v in self.log.items()}
        m = L['phase'] == 'insert'
        if m.any():
            np.savez(self.env.epi_path / 'dagger.npz', t_raw=L['t'][m], human=L['human'][m], stick=L['stick'][m],
                     label=L['label'][m], mode=L['mode'][m], done=L['done'][m], dagger=self.dagger,
                     plugged=plugged)
            h = L['human'][m]
            dt = np.diff(L['t'][m], append=L['t'][m][-1])
            print(f'operator: {dt[h].sum():.1f} s of {dt.sum():.1f} s of insert ({h.mean():.0%} of ticks)')
        return plugged


def main():
    p = make_parser('Insert DAgger on an intent classifier: seated-gated evaluation + joystick override / residual.')
    for act in p._actions:
        if act.dest in ('executor', 'insert_ckpt'):
            act.required = False
    p.set_defaults(
        executor='intent',
        insert_ckpt=None,               # <log_dir>/model/current.pth, else BASE_CKPT
        log_dir='../dataset/dagger-intents/kernel-h1'
    )
    d = p.add_argument_group('dagger')
    d.add_argument('--dagger', default='override', choices=['override', 'residual'],
                   help='override: stick input takes over until --release_s without input; residual: added to the policy')
    d.add_argument('--deadzone', type=float, default=0.05, help='stick deflection (of full) that counts as input')
    d.add_argument('--release_s', type=float, default=1.0, help='override: s without input before the policy resumes')
    d.add_argument('--claims_while_human', action='store_true',
                   help="let the policy's done score claim seated while the operator has control")
    a = p.parse_args()
    if a.executor != 'intent':
        p.error('dagger_intents.py runs the intent executor (--executor intent)')
    if a.log_dir is not None:
        os.makedirs(a.log_dir, exist_ok=True)
    if a.insert_ckpt is None:
        cur = pathlib.Path(a.log_dir or '.') / 'model' / 'current.pth'
        a.insert_ckpt = str(cur.resolve()) if cur.exists() else BASE_CKPT
    print(f'insert model: {a.insert_ckpt}')
    build(a, intent_cls=DaggerIntents, dagger=a.dagger, deadzone=a.deadzone, release_s=a.release_s,
          claims_while_human=a.claims_while_human).run()


if __name__ == '__main__':
    main()
