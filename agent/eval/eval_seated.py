"""
Seated-gated insert evaluation: the insert policy runs until it says it is seated, the operator confirms, and the
push-in, release and unplug are scripted. Works with each insert executor:

    --executor dp        diffusion policy           (eval_splits.py)
    --executor intent    intent classifier          (eval_intents.py; hard / kernel / ksmooth targets alike)
    --executor sampler   discrete-diffusion labels  (eval_label_sampler.py)

    pickup -> transport -> insert -> confirm -> push -> unplug -> done
                             ^          |
                             +----------+  not seated

    insert   the policy runs. It hands over when its done score crosses --done_threshold (the done head should be
             trained to fire at seated: insert episodes cut at the seated stage), when the operator presses Cross
             (seated, and the policy did not say so: logged as a miss), or it gives up on DpadUp / --insert_timeout.
    confirm  the arm holds the last command (the intent executors keep the z-force press on); the operator answers
             Cross = seated -> push, Circle = not seated -> back to insert with the done threshold raised for
             --refire_s, so the same claim does not fire again at once. --auto_confirm skips the question (unattended
             runs: the push then tests the claim). --confirm_timeout s without an answer -> unplug.
    push     scripted, as Cross in teleop: base z stiff (teleoperation.STIFF_Z_K) and the z target walks down from
             where the spring was pulling at --push_speed, at most --push_depth (with K = 3000 N/m the spring force
             stays under K * depth, 45 N at 15 mm). Ends --push_settle s after the network comes up, or after
             --push_timeout. Then release, unplug and drop as eval_splits.py.

The DualSense: Cross / Circle answer (Cross also claims seated during insert), DpadUp gives up, Square aborts.

Logged next to rawdata.h5, besides each executor's own files: phases.json gets 'gate' (one entry per hand-over:
trigger done / operator, done score, TCP z and Fz at the claim, the answer, the push result, z travelled and peak Fz)
and 'plugged' (the network came up at any point; the executors' own 'success' only counts insert ending on it).

    python agent/eval/eval_seated.py --executor intent --log_dir ../data/eval-seated/intent-ksmooth \\
        --insert_ckpt ../ckpts/intent-v2v3-insert-rand-ksmooth-seated/ckpt_best.pth
"""
from agent.eval.eval_splits import EvalSplits
from agent.eval.eval_intents import EvalIntents, SETPOINT_DELTA_N
from agent.eval.eval_label_sampler import EvalLabelSampler, TAPS_VOCAB
from robot.interrupt_sequence import interrupt, Step
from robot.intents import PROTOTYPES
from robot.env import URPose, GRIP_OPEN, GRIP_CLOSED
from robot import fdcc
from teleoperation import Teleoperation, STIFF_Z_K
import numpy as np
import argparse
import json
import time
import os


class ConfirmStep(Step):
    """Hold `hold` (an action tuple) until the operator answers: Cross (rising edge) = seated, Circle = not seated."""

    def __init__(self, rexec, hold, auto=False, timeout=None):
        super().__init__(rexec)
        self.hold, self.auto, self.timeout = hold, auto, timeout
        self.answer = None

    def on_start(self):
        b = self.iface.dualsense.state
        self.prev = (bool(b.Cross), bool(b.Circle))     # buttons already down do not count
        if not self.auto:
            print('\n>>> seated?  Cross = yes (push in), Circle = no (keep searching)')

    def tick(self, t):
        b = self.iface.dualsense.state
        cross, circle = bool(b.Cross), bool(b.Circle)
        rise_x, rise_o = cross and not self.prev[0], circle and not self.prev[1]
        self.prev = (cross, circle)
        if self.auto or rise_x:
            self.answer = 'seated'
            return None
        if rise_o:
            self.answer = 'not seated'
            return None
        if self.timeout is not None and t > self.timeout:
            self.answer = 'timeout'
            return None
        return self.hold


class PushStep(Step):
    """Stiff base z, z target down at `speed` (m/s) to at most `depth` (m) below where the spring was pulling; ends
    `settle` s after the network comes up or after `timeout` s. Leaves the stiff gains on (the release that follows
    lets go of the push at them)."""

    def __init__(self, rexec, speed, depth, timeout, settle):
        super().__init__(rexec)
        self.speed, self.depth, self.timeout, self.settle = speed, depth, timeout, settle
        self.result, self.t_net, self.fz_max, self.dz = None, None, 0.0, 0.0

    def on_start(self):
        st = self.env.get_obs()['state']
        self.p0 = np.array(st['target_pose'], float)        # z-force z included, as deactivate_adaptive_mode
        self.z_arm0 = float(st['actual_pose'][2])
        K = fdcc._six(self.env.imp.p.K)
        K[2] = STIFF_Z_K
        self.env.set_gains(K=K, frame='base')
        print(f'\npush: base z K {STIFF_Z_K:g} N/m, {self.speed * 1e3:g} mm/s, at most {self.depth * 1e3:g} mm')

    def tick(self, t):
        st = self.env.get_obs()['state']
        self.fz_max = max(self.fz_max, abs(float(st['filtered_force'][2])))
        self.dz = self.z_arm0 - float(st['actual_pose'][2])
        if self.env.network_status:
            if self.t_net is None:
                self.t_net = t
            if t - self.t_net >= self.settle:
                self.result = 'network'
                return None
        elif t > self.timeout:
            self.result = 'push timeout'
            return None
        p = self.p0.copy()
        p[2] -= min(self.speed * t, self.depth)
        return URPose(*p), self.env.des_gripper_state, False, 0.


class SeatedGate:
    """Mixin ahead of an insert executor class (EvalSplits / EvalIntents / EvalLabelSampler). Their done checks call
    start_unplug('done=..') during insert when insert_done is set; this diverts that to confirm -> push -> unplug."""

    def __init__(self, *args, auto_confirm=False, confirm_timeout=None, refire_s=1.0, insert_timeout=None,
                 push_speed=0.01, push_depth=0.015, push_timeout=4.0, push_settle=0.3, **kwargs):
        kwargs['insert_done'] = True                         # the hand-over is the policy's done score
        super().__init__(*args, **kwargs)
        self.gate_cfg = dict(auto_confirm=auto_confirm, confirm_timeout=confirm_timeout, refire_s=refire_s,
                             insert_timeout=insert_timeout, push_speed=push_speed, push_depth=push_depth,
                             push_timeout=push_timeout, push_settle=push_settle)
        self.gate_events = []
        self._thr = self.done_threshold
        self._block_until = 0.0
        self._t_insert0 = None
        self._cross_prev = False

    # ------------------------------------------------------------ phases
    def set_phase(self, phase, reason=None):
        super().set_phase(phase, reason)
        if phase == 'insert' and self._t_insert0 is None:
            self._t_insert0 = time.time()

    def start_unplug(self, reason):
        if self.phase == 'insert' and str(reason).startswith('done='):
            return self.start_confirm(reason, 'done')
        return super().start_unplug(reason)

    def get_action(self):
        """Only reached while no interrupt sequence runs. Adds Cross (claim seated), the timeout and the refire hold
        to the executor's insert phase."""
        if self.phase == 'insert':
            now = time.time()
            # after a 'not seated', ignore the done score for refire_s (the executors read self.done_threshold)
            self.done_threshold = np.inf if now < self._block_until else self._thr
            cross = bool(self.iface.dualsense.state.Cross)
            rise, self._cross_prev = cross and not self._cross_prev, cross
            if rise:
                return self.start_confirm('Cross', 'operator')
            t_out = self.gate_cfg['insert_timeout']
            if t_out is not None and now - self._t_insert0 > t_out:
                return super().start_unplug(f'insert timeout {t_out:g} s')
        else:
            self.done_threshold = self._thr
        return super().get_action()

    # ------------------------------------------------------------ gate
    def _state(self):
        obs = self.last_obs if self.last_obs is not None else self.env.get_obs()
        return obs['state']

    def start_confirm(self, reason, trigger):
        st = self._state()
        done = float(reason.split('=')[1]) if reason.startswith('done=') else float(getattr(self, 'done', np.nan))
        ev = dict(t=time.time() - self.env.t0, t_insert=time.time() - self._t_insert0, trigger=trigger, done=done,
                  z_mm=float(st['actual_pose'][2]) * 1e3, fz=float(st['filtered_force'][2]),
                  xy_mm=[float(v) * 1e3 for v in st['actual_pose'][:2]])
        self.gate_events.append(ev)
        seq = interrupt(self)
        if trigger == 'operator':                      # the operator already said seated
            ev['answer'] = 'seated'
            self.set_phase('confirm', reason)
            self._queue_push(seq, ev, 'operator: seated')
            return self.get_action()
        self.set_phase('confirm', reason)
        step = ConfirmStep(self, self.last_action, auto=self.gate_cfg['auto_confirm'],
                           timeout=self.gate_cfg['confirm_timeout'])
        seq.add(step).then(lambda _: self._on_answer(seq, step, ev))
        return self.get_action()                       # the sequence's first tick

    def _on_answer(self, seq, step, ev):
        ev['answer'], ev['t_answer'] = step.answer, time.time() - self.env.t0
        if step.answer == 'seated':
            self._queue_push(seq, ev, 'confirmed seated')
        elif step.answer == 'not seated':
            self._block_until = time.time() + self.gate_cfg['refire_s']
            self.done_threshold = np.inf
            self.set_phase('insert', 'not seated')     # the queue drains: the policy resumes from the hold
        else:
            self._queue_unplug(seq, 'confirm timeout')

    def _queue_push(self, seq, ev, reason):
        self.set_phase('push', reason)
        c = self.gate_cfg
        step = PushStep(self, c['push_speed'], c['push_depth'], c['push_timeout'], c['push_settle'])

        def after(_):
            ev.update(push=step.result, push_dz_mm=step.dz * 1e3, push_fz_max=step.fz_max)
            self._queue_unplug(seq, step.result)
        seq.add(step).then(after)

    def _queue_unplug(self, seq, reason):
        """EvalSplits.start_unplug's sequence, queued from a sequence callback (no get_action call); the gains are
        restored once the release has let go of the push."""
        self.set_phase('unplug', reason)
        seq.release().then(lambda _: self.env.restore_gains())
        seq.gripper(GRIP_OPEN)
        seq.move_to(Teleoperation.unplug_pose)
        seq.gripper(GRIP_CLOSED)
        seq.move_relative([0, 0, .03, 0, 0, 0], speed=.05)
        r1 = Teleoperation.release_pose1
        box1, box2 = [-0.05, 0.72, 0.08], [-0.13, 0.60, 0.08]          # as eval_splits.py
        rel = np.array(r1)
        lo, hi = np.minimum(box1[:2], box2[:2]), np.maximum(box1[:2], box2[:2])
        rel[:2] = np.random.uniform(lo, hi)
        rel[2] = box1[2]
        seq.move_to(URPose(*rel))
        seq.gripper(GRIP_OPEN)
        seq.wait(1) \
            .then(lambda _: self.set_phase('done', 'released')) \
            .then(lambda _: self.stop())

    # ------------------------------------------------------------ logging
    def runtime_info(self):
        if self.phase in ('confirm', 'push'):
            st = self._state()
            print(f'{self.phase:9s} z {st["actual_pose"][2] * 1e3:6.1f} mm  fz {st["filtered_force"][2]:6.2f} N'
                  f'  net {int(bool(self.env.network_status))}', end='\r')
            return
        super().runtime_info()

    def save_episode(self):
        super().save_episode()
        plugged = any(p.get('end') == 'network' for p in self.phase_log) or \
            any(e.get('push') == 'network' for e in self.gate_events)
        n_rej = sum(e.get('answer') == 'not seated' for e in self.gate_events)
        print(f'gate: {len(self.gate_events)} hand-overs ({n_rej} rejected); plugged in: {"yes" if plugged else "no"}')
        if self.env.dataset_path is None:
            return plugged
        path = self.env.epi_path / 'phases.json'
        if path.exists():
            d = json.load(open(path))
            d.update(gate=self.gate_events, plugged=plugged, gate_config=self.gate_cfg)
            json.dump(d, open(path, 'w'), indent=2)
        return plugged


class SeatedSplits(SeatedGate, EvalSplits):
    pass


class SeatedIntents(SeatedGate, EvalIntents):
    pass


class SeatedSampler(SeatedGate, EvalLabelSampler):
    pass


EXECUTORS = {'dp': SeatedSplits, 'intent': SeatedIntents, 'sampler': SeatedSampler}
PICKUP_DEFAULT = {'dp': '../ckpts/ethernet-impedance-v2v3-pickup-tgt-noforce/ckpt_final.pth',
                  'intent': '../ckpts/intent-v2v3-pickup-kernel-frozen-l1.0/ckpt_final.pth',
                  'sampler': '../ckpts/intent-v2v3-pickup-kernel-frozen-l1.0/ckpt_final.pth'}


def make_parser(description='Seated-gated split evaluation (insert -> confirm -> scripted push).'):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--executor', required=True, choices=list(EXECUTORS))
    p.add_argument('--insert_ckpt', required=True)
    p.add_argument('--pickup_ckpt', default=None, help='default: the executor\'s usual pickup policy')
    p.add_argument('--device', default='cuda')
    p.add_argument('--log_dir', default=None, help='where to save robot log data (None disables logging)')
    p.add_argument('--control_freq', '--hz', type=float, default=100.0)
    p.add_argument('--done_threshold', type=float, default=0.5, help='done score that ends pickup and claims seated')
    p.add_argument('--weight_decay', type=float, default=0.5, help='chunk ensembling recency weight (1/s)')
    p.add_argument('--taper', type=float, default=0.15, help='chunk weight ramp (s)')
    g = p.add_argument_group('gate')
    g.add_argument('--auto_confirm', action='store_true', help='push on every claim without asking')
    g.add_argument('--confirm_timeout', type=float, default=None, help='s without an answer -> unplug')
    g.add_argument('--refire_s', type=float, default=1.0, help='after "not seated", ignore the done score this long')
    g.add_argument('--insert_timeout', type=float, default=60.0, help='s of insert (incl. rejected claims) -> give up')
    g.add_argument('--push_speed', type=float, default=0.01, help='m/s the stiff-z target walks down')
    g.add_argument('--push_depth', type=float, default=0.015, help='m below the start, at most (caps the spring force)')
    g.add_argument('--push_timeout', type=float, default=4.0, help='s of push without the network -> unplug')
    g.add_argument('--push_settle', type=float, default=0.3, help='s to keep pushing after the network comes up')
    d = p.add_argument_group('dp (eval_splits.py)')
    d.add_argument('--lpf', type=float, default=3.0, help='cutoff (Hz) of the low-pass on the commanded pose')
    i = p.add_argument_group('intent / sampler (eval_intents.py, eval_label_sampler.py)')
    i.add_argument('--pred_hz', type=float, default=20.0)
    i.add_argument('--decide', default='intent', choices=['intent', 'label'])
    i.add_argument('--motion', default='expected', choices=['argmax', 'expected'])
    i.add_argument('--hold', type=float, default=0.1)
    i.add_argument('--setpoint_delta', type=float, default=SETPOINT_DELTA_N)
    i.add_argument('--setpoint', type=float, default=None)
    i.add_argument('--extra', action=argparse.BooleanOptionalAction, default=False)
    i.add_argument('--prototypes', default=str(PROTOTYPES), help='intent: vocabulary of the pickup checkpoint '
                   '(and of the insert one, without --insert_prototypes)')
    i.add_argument('--pickup_prototypes', default=str(PROTOTYPES), help='sampler: vocabulary of the pickup checkpoint')
    i.add_argument('--insert_prototypes', default='robot/vocab_taps.json',
                   help='vocabulary of the insert checkpoint (default: sampler robot/vocab_taps.json, intent '
                        '--prototypes); the seated classifiers need robot/vocab_taps.json')
    s = p.add_argument_group('sampler (eval_label_sampler.py)')
    s.add_argument('--queue', type=int, default=4)
    s.add_argument('--temperature', type=float, default=1.0)
    s.add_argument('--steps', type=int, default=None)
    s.add_argument('--settle_s', type=float, default=0.5)
    return p


def parse_args():
    return make_parser().parse_args()


def build(a, intent_cls=None, **extra):
    """The evaluation for parsed args `a`; intent_cls replaces SeatedIntents (e.g. dagger_intents.DaggerIntents),
    with `extra` keyword arguments."""
    gate = dict(auto_confirm=a.auto_confirm, confirm_timeout=a.confirm_timeout, refire_s=a.refire_s,
                insert_timeout=a.insert_timeout, push_speed=a.push_speed, push_depth=a.push_depth,
                push_timeout=a.push_timeout, push_settle=a.push_settle)
    pickup = a.pickup_ckpt or PICKUP_DEFAULT[a.executor]
    common = dict(device=a.device, log_dir=a.log_dir, control_freq=a.control_freq, weight_decay=a.weight_decay,
                  taper=a.taper, done_threshold=a.done_threshold)
    if a.executor == 'dp':
        return SeatedSplits(pickup_ckpt=pickup, insert_ckpt=a.insert_ckpt, lpf_hz=a.lpf, **common, **gate)
    intent = dict(hold_s=a.hold, decide=a.decide, pred_hz=a.pred_hz, motion=a.motion,
                  setpoint_delta=a.setpoint_delta, setpoint=a.setpoint, extra=a.extra)
    if a.executor == 'intent':
        return (intent_cls or SeatedIntents)(pickup, a.insert_ckpt, prototypes=a.prototypes,
                                             insert_prototypes=a.insert_prototypes, **common, **intent, **gate, **extra)
    return SeatedSampler(pickup, a.insert_ckpt, pickup_prototypes=a.pickup_prototypes,
                         insert_prototypes=a.insert_prototypes or TAPS_VOCAB, queue=a.queue, temperature=a.temperature,
                         steps=a.steps, settle_s=a.settle_s, **common, **intent, **gate)


if __name__ == '__main__':
    args = parse_args()
    if args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
    build(args).run()
