"""
Split evaluation with a label-sequence sampler for insert (agent/model/label_sampler.py) and an intent classifier
for pickup -- eval_intents.py's phases, scripted motions, modes, logging and DualSense handling, with the insert
phase executed from SAMPLED label sequences instead of ensembled probabilities.

    python agent/eval/eval_label_sampler.py --log_dir ../data/eval-sampler \\
        --pickup_ckpt ../ckpts/intent-v2v3-pickup-dpenc-frozen/ckpt_best.pth \\
        --insert_ckpt ../ckpts/intent-v2v3-insert-sampler-dpft/ckpt_best.pth

Insert, per label slot (1 / framerate = 50 ms, counted from the start of the insert phase):
    schedule   one label per slot. Each prediction (at most --pred_hz a second, in a worker process) looks up the
               labels already scheduled from the current slot on (contiguous, at most --queue of them), samples a
               chunk with them as its prefix, and schedules its labels for the following slots up to
               current + --queue. In steady state every prediction adds one slot --queue slots ahead
               (--queue 4 = 0.2 s, well above the ~8 ms sample time); after a stall the queue refills from one
               sample. Scheduled labels are never changed, so the tap / wait rhythm the sampler commits to is
               executed as sampled.
    settle     no sample for the first --settle_s of insert (the last command repeats): the scripted motion's stiff
               gains take ~0.1 s to decay back to the free ones, and a stiffness the demos only show at the end
               (stiff-z) made the first, unprefixed samples predict done = 1 and push_in.
    allowed    labels may only be drawn if their mode is the executor's current one or a later one (insert goes
               free -> z-force -> stiff-z and never back), or they have none (idle); queued labels of an
               earlier mode (queued before the switch) hold.
    command    the slot's label through robot/intents.command with the --insert_prototypes vocabulary
               (slide[wait]: zero twist, the z-force loop keeps pressing); no label yet: the last command repeats;
               the queue ran dry after the start: hold. Modes and setpoints as eval_intents.py.
    done       the latest sample's done probability at its first step (ends insert only with --insert_done).
Pickup runs exactly as eval_intents.py (classifier, ensembled probabilities, --decide / --motion / --hold), with
its own vocabulary (--pickup_prototypes).

With --log_dir, as eval_intents.py (phases.json, intents.npz -- p_label / p_intent are NaN in insert -- and
chunks_pickup.npz), plus samples_insert.npz: per prediction t_obs (rawdata.h5 clock), slot, n_prefix (queued labels
given), labels (chunk,), done (chunk,), committed (how many slots it scheduled), obs.
"""
from agent.eval.eval_intents import (EvalIntents, IntentExecutor, serve_intents, check_vocabulary,
                                     POLICY_PHASES, SETPOINT_DELTA_N, MODES, INTENT_MODE)
from agent.eval.realtime_chunking import RealtimeActionChunkingBuffer
from agent.eval.policy_worker import PolicyWorker
from agent.utils.robot_utils import ObsHistory, build_states, history_start, img_horizon
from agent.utils.utils import resize_image
from agent.dataset.sequence import IMAGE_SIZE
from agent.model.intent_policy import IntentPolicy
from agent.model.label_sampler import LabelSamplerPolicy
from teleoperation import GRIP_WIDTH_MM, GRIP_FORCE_N, GRIP_SPEED_MMPS, GRIP_PULLBACK_MM
from robot.intents import Prototypes, PROTOTYPES, LabelClock, command, command_twist
from robot.env import URPose
from robot import robot_execution
import numpy as np
import argparse
import threading
import pathlib
import json
import time
import os

TAPS_VOCAB = str(pathlib.Path(__file__).resolve().parents[2] / 'robot/vocab_taps.json')


# ============================================================
# Inference (worker process)
# ============================================================
def serve_sampler(conn, ckpt, device):
    """Worker loop for a LabelSamplerPolicy: requests {'obs', 'prefix', 'allowed', 'temperature', 'steps'}."""
    import torch
    policy = LabelSamplerPolicy.from_checkpoint(ckpt, device).eval()
    with torch.no_grad():               # warm up CUDA: the first sample takes ~0.4 s, which would empty the queue
        h = policy.obs_horizon
        dummy = {'rgb': torch.zeros(1, img_horizon(policy), 3, IMAGE_SIZE, IMAGE_SIZE, device=device),
                 'state': torch.zeros(1, h, policy.state_min.numel(), device=device)}
        for _ in range(3):
            policy.sample(dummy, prefix=torch.zeros(1, 2, dtype=torch.long, device=device))
    conn.send('ready')
    while True:
        req = conn.recv()
        if req is None:
            break
        obs = req['obs']
        images = np.stack([resize_image(o['image'], (IMAGE_SIZE, IMAGE_SIZE), flip_channel=True)
                           for o in obs[-img_horizon(policy):]])
        states = build_states(obs, policy.config['obs_fields'])
        cond = {'rgb': torch.from_numpy(images).to(device, torch.float32).permute(0, 3, 1, 2).unsqueeze(0) / 255.0,
                'state': torch.from_numpy(states).to(device, torch.float32).unsqueeze(0)}
        prefix = torch.tensor([req['prefix']], device=device) if req['prefix'] else None
        with torch.no_grad():
            labels, done = policy.sample(cond, prefix=prefix, allowed=torch.as_tensor(req['allowed'], device=device),
                                         temperature=req['temperature'], steps=req['steps'])
        conn.send((labels[0].cpu().numpy(), done[0].cpu().numpy()))


class SamplerWorker(PolicyWorker):
    def __init__(self, ckpt, device='cuda'):
        super().__init__(ckpt, device, serve=serve_sampler)

    def sample(self, obs_deque, prefix, allowed, temperature=1.0, steps=None):
        """(labels (chunk,), done (chunk,)) for obs_deque, with `prefix` (label indices) as the chunk's start."""
        self.wait_ready()
        self._conn.send(dict(obs=[{'image': o['image'], 'state': o['state']} for o in obs_deque],
                             prefix=[int(x) for x in prefix], allowed=np.asarray(allowed, bool),
                             temperature=temperature, steps=steps))
        return self._conn.recv()


# ============================================================
# Evaluation
# ============================================================
class EvalLabelSampler(EvalIntents):
    """EvalIntents with the insert phase run from a LabelSamplerPolicy's sampled, queued label sequences."""

    def __init__(self, pickup_ckpt, insert_ckpt, device='cuda', log_dir=None, control_freq=100.0,
                 weight_decay=0.5, taper=0.15, done_threshold=0.5, insert_done=False, hold_s=0.1,
                 decide='intent', pred_hz=20.0, motion='argmax', setpoint_delta=SETPOINT_DELTA_N, setpoint=None,
                 extra=False, pickup_prototypes=PROTOTYPES, insert_prototypes=TAPS_VOCAB, queue=4, temperature=1.0,
                 steps=None, settle_s=0.5):
        # EvalIntents.__init__ loads both phases as IntentPolicy with one vocabulary; here they differ, so its body
        # is repeated with per-phase policies, workers and vocabularies.
        self.ckpts = {'pickup': str(pickup_ckpt), 'insert': str(insert_ckpt)}
        self.workers = {'pickup': PolicyWorker(self.ckpts['pickup'], device, serve=serve_intents),
                        'insert': SamplerWorker(self.ckpts['insert'], device)}
        self.policies = {'pickup': IntentPolicy.from_checkpoint(self.ckpts['pickup'], 'cpu').eval(),
                         'insert': LabelSamplerPolicy.from_checkpoint(self.ckpts['insert'], 'cpu').eval()}
        for p, pol in self.policies.items():
            assert pol.config['phase'] in (None, p), f'{self.ckpts[p]} is a {pol.config["phase"]} policy'
        self.protos_by_phase = {'pickup': Prototypes(pickup_prototypes, extra=extra),
                                'insert': Prototypes(insert_prototypes, extra=extra)}
        for p, pol in self.policies.items():
            check_vocabulary(pol.label_names, self.protos_by_phase[p], self.ckpts[p])
        self.label_clock = LabelClock(1.0 / control_freq)
        self.done_threshold, self.insert_done = done_threshold, insert_done
        self.hold_s, self.decide, self.pred_hz, self.motion = hold_s, decide, pred_hz, motion
        self.setpoint_delta, self.setpoint = setpoint_delta, setpoint
        self.queue, self.temperature, self.steps, self.settle_s = queue, temperature, steps, settle_s
        assert 1 <= queue < self.policies['insert'].chunk, f'--queue {queue} must be in 1 .. chunk - 1'
        self.sp_target = 0.
        self.config = dict(ckpts=self.ckpts, done_threshold=done_threshold, insert_done=insert_done, hold_s=hold_s,
                           decide=decide, pred_hz=pred_hz, motion=motion, setpoint_delta=setpoint_delta,
                           setpoint=setpoint, extra=extra, weight_decay=weight_decay, taper=taper,
                           prototypes={p: v.path for p, v in self.protos_by_phase.items()},
                           corpus_hash={p: v.meta.get('corpus_hash') for p, v in self.protos_by_phase.items()},
                           insert_executor='label_sampler', queue=queue, temperature=temperature, steps=steps,
                           settle_s=settle_s)
        robot_execution.RobotExecution.__init__(
            self, path=log_dir, control_freq=control_freq, gwidth=GRIP_WIDTH_MM, gforce=GRIP_FORCE_N,
            gspeed=GRIP_SPEED_MMPS, gpullback=GRIP_PULLBACK_MM,
            env_metadata=dict(grip_width_mm=GRIP_WIDTH_MM, grip_force_n=GRIP_FORCE_N, grip_speed_mmps=GRIP_SPEED_MMPS,
                              grip_pullback_mm=GRIP_PULLBACK_MM, eval_intents=json.dumps(self.config)))
        self.iface.update_pos_mode = self.iface.update_force_mode = lambda act, dt: None
        self.iface.enable_zadaptive = False
        pol = self.policies['pickup']
        self.buffers = {'pickup': RealtimeActionChunkingBuffer(
            action_dt=1.0 / pol.config['framerate'], weight_decay=weight_decay, taper=taper,
            max_chunks=int(np.ceil(pol.chunk / pol.config['framerate'] * pred_hz)) + 2)}
        self.obs_history = ObsHistory()
        self.prediction_thread = threading.Thread(target=self.prediction_loop)
        self.phase, self.phase_t_start, self.phase_log = 'pickup', time.time(), []
        self.executor = IntentExecutor(self.policies['pickup'].label_names, 'pickup', hold_s, decide, self.protos)
        self.mode, self.done, self.p_label, self.p_intent = 'free', 0., 0., 0.
        self._stepped = False
        self.log = {k: [] for k in ('t', 'phase', 'label', 'mode', 'p_label', 'p_intent', 'done', 'setpoint')}
        # insert schedule: slot -> label index, slots of 1 / framerate from the start of insert
        ins = self.policies['insert']
        self.slot_dt = 1.0 / ins.config['framerate']
        self.sched, self.sched_lock, self.t_slot0 = {}, threading.Lock(), None
        mode_of = [INTENT_MODE.get(n.split('[')[0]) for n in ins.label_names]
        # labels drawable in each mode: their mode is this one or a later one, or they have none
        self.drawable = {m: np.array([mo is None or MODES.index(mo) >= MODES.index(m) for mo in mode_of]
                                     ) & ~np.isin(ins.label_names, ins.config['ignore_labels']) for m in MODES}
        self.samples = {k: [] for k in ('t_obs', 'slot', 'n_prefix', 'labels', 'done', 'committed', 'obs')}
        self._n_samples, self._dry, self.dry_steps = 0, False, 0

    @property
    def protos(self):
        """The current phase's vocabulary (scripted phases: insert's, whose labels they log)."""
        return self.protos_by_phase['pickup' if self.phase == 'pickup' else 'insert']

    # ------------------------------------------------------------ phases
    def set_phase(self, phase, reason=None):
        super().set_phase(phase, reason)
        if phase == 'insert':
            with self.sched_lock:
                self.sched, self.t_slot0, self._dry, self.dry_steps = {}, time.time(), False, 0

    def slot(self, t):
        return int(np.floor((t - self.t_slot0) / self.slot_dt))

    # ------------------------------------------------------------ control
    def get_action(self):
        if self.phase != 'insert':
            return super().get_action()
        buttons = self.iface.dualsense.state
        if self.env.network_status:
            return self.start_unplug('network')
        if buttons.DpadUp:
            return self.start_unplug('DpadUp')
        now = time.time()
        with self.sched_lock:
            k = self.slot(now + self.control_dt)
            lab = self.sched.get(k)
            for old in [s for s in self.sched if s < k - 40]:
                del self.sched[old]
        ex = self.executor
        if lab is None:
            if self._n_samples == 0:
                return None             # no sample yet: repeat the last command
            self._dry = True            # the queue ran dry (a stall): hold
            self.dry_steps += 1
            name = None
        else:
            self._dry = False
            name = ex.names[int(lab)]
            ex.label = name
            want = INTENT_MODE.get(name.split('[')[0], ex.mode)
            if MODES.index(want) > MODES.index(ex.mode):
                ex.mode = want
        if self.insert_done and self.done > self.done_threshold:
            return self.start_unplug(f'done={self.done:.2f}')
        self.set_mode(ex.mode)
        iface = self.iface
        if name is None or name.startswith('grip') or not self.drawable[self.mode][ex.names.index(name)]:
            # hold: no label, a grip label (the gripper stays closed), or one queued before a mode switch
            iface.targ_pose, iface.targ_zforce = command_twist(iface.target_pose, iface.target_zforce, np.zeros(3),
                                                               np.zeros(3), self.mode, self.control_dt, self.sp_target)
        else:
            iface.targ_pose, iface.targ_zforce = command(iface.target_pose, iface.target_zforce, name, self.mode,
                                                         self.protos, self.control_dt, self.sp_target,
                                                         self.label_clock(name))
        self.p_label = self.p_intent = np.nan
        self._stepped = True
        return URPose(*iface.target_pose), ex.gripper, iface.adaptive_mode, iface.target_zforce

    def prediction_loop(self):
        """Pickup: as EvalIntents (ensembled chunks). Insert: one sample per call, scheduled behind the queue."""
        period = 1.0 / self.pred_hz if self.pred_hz else 0.
        t_next = time.time()
        while not self.stop_event.is_set():
            wait = t_next - time.time()
            if wait > 0:
                time.sleep(wait)
            t_next = max(t_next + period, time.time())
            phase = self.phase
            if phase not in POLICY_PHASES or (phase == 'insert' and time.time() - self.phase_t_start < self.settle_s):
                time.sleep(0.01)
                continue
            policy, worker = self.policies[phase], self.workers[phase]
            t_obs = time.time()
            obs_deque = self.obs_history.frames(self.env.get_obs(), t_obs, policy.obs_horizon,
                                                1.0 / policy.config['framerate'],
                                                t_min=history_start(phase, self.phase_t_start),
                                                keep_images=img_horizon(policy))
            if phase == 'pickup':
                probs, dones = worker.get_actions(obs_deque)
                if self.phase != phase:
                    continue
                buffer = self.buffers[phase]
                H = len(dones)
                chunk = buffer.add_chunk(t_obs, np.zeros((H, 6)), np.zeros(H), dones, probs)
                buffer.dolog(chunk, build_states(obs_deque, policy.config['obs_fields']), time.time())
                continue
            with self.sched_lock:
                k0 = self.slot(t_obs)
                prefix = []
                while len(prefix) < self.queue and (k0 + len(prefix)) in self.sched:
                    prefix.append(self.sched[k0 + len(prefix)])
            labels, dones = worker.sample(obs_deque, prefix, self.drawable[self.executor.mode],
                                          self.temperature, self.steps)
            if self.phase != phase:
                continue                # sampled across a phase change: never executed
            with self.sched_lock:
                n = 0
                for j in range(len(prefix), self.queue + 1):
                    if (k0 + j) not in self.sched:
                        self.sched[k0 + j] = int(labels[j]); n += 1
            self.done = float(dones[0])
            self._n_samples += 1
            S = self.samples
            S['t_obs'].append(t_obs - self.env.t0); S['slot'].append(k0); S['n_prefix'].append(len(prefix))
            S['labels'].append(np.asarray(labels)); S['done'].append(np.asarray(dones)); S['committed'].append(n)
            S['obs'].append(build_states(obs_deque, policy.config['obs_fields']))

    # ------------------------------------------------------------ run loop hooks
    def runtime_info(self):
        if self.phase != 'insert':
            return super().runtime_info()
        st = self.last_obs['state']
        rate = self._n_samples / max(time.time() - self.phase_t_start - self.settle_s, 1e-3)
        with self.sched_lock:
            k = self.slot(time.time())
            q = sum(1 for s in self.sched if s >= k)
        zf = f' sp {self.iface.target_zforce:3.1f} N' if self.iface.adaptive_mode else ''
        print(f'{self.phase:9s} {self.executor.label:<24s} queue {q:2d}{" DRY" if self._dry else ""} {self.mode:7s}{zf} '
              f'done {self.done:.2f}  fz {st["filtered_force"][2]:6.2f}  {rate:4.1f} samples/s', end='\r')

    def save_episode(self):
        success = super().save_episode()
        if self.samples['t_obs']:
            print(f'insert: {self._n_samples} samples, {self.dry_steps} control steps held on an empty queue')
        if self.env.dataset_path is not None and self.samples['t_obs']:
            S = self.samples
            np.savez_compressed(self.env.epi_path / 'samples_insert.npz',
                                **{k: np.array(v) for k, v in S.items() if k != 'obs'}, obs=np.stack(S['obs']),
                                label_names=np.array(self.policies['insert'].label_names),
                                obs_fields=np.array(self.policies['insert'].config['obs_fields']))
        return success


def parse_args():
    p = argparse.ArgumentParser(description='Split evaluation: intent classifier for pickup, label sampler for insert.')
    p.add_argument('--pickup_ckpt', default='../ckpts/intent-v2v3-pickup-kernel-frozen-l1.0/ckpt_final.pth')
    p.add_argument('--insert_ckpt', default='../ckpts/intent-v2v3-insert-sampler-rand/ckpt_best.pth')
    p.add_argument('--device', default='cuda')
    p.add_argument('--log_dir', default=None, help='where to save robot log data (None disables logging)')
    p.add_argument('--control_freq', '--hz', type=float, default=100.0)
    p.add_argument('--queue', type=int, default=4, help='insert: label slots queued ahead (1 / framerate each)')
    p.add_argument('--temperature', type=float, default=1.0, help='insert: sampling temperature (< 1: sharper)')
    p.add_argument('--steps', type=int, default=None, help='insert: reveal steps per sample (default: the chunk)')
    p.add_argument('--settle_s', type=float, default=0.5,
                   help='insert: wait this long after the scripted motion before sampling (the gains settle)')
    p.add_argument('--weight_decay', type=float, default=0.5, help='pickup: chunk ensembling recency weight (1/s)')
    p.add_argument('--taper', type=float, default=0.15, help='pickup: chunk weight ramp (s)')
    p.add_argument('--pred_hz', type=float, default=20.0, help='predictions per second at most (both phases)')
    p.add_argument('--decide', default='intent', choices=['intent', 'label'], help='pickup: as eval_intents.py')
    p.add_argument('--motion', default='expected', choices=['argmax', 'expected'], help='pickup: as eval_intents.py')
    p.add_argument('--hold', type=float, default=0.1, help='pickup: as eval_intents.py')
    p.add_argument('--done_threshold', type=float, default=0.5)
    p.add_argument('--insert_done', action='store_true', help="also end insert on the sampler's done probability")
    p.add_argument('--setpoint_delta', type=float, default=SETPOINT_DELTA_N)
    p.add_argument('--setpoint', type=float, default=None)
    p.add_argument('--extra', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--pickup_prototypes', default=str(PROTOTYPES), help="vocabulary of the pickup checkpoint")
    p.add_argument('--insert_prototypes', default=TAPS_VOCAB, help="vocabulary of the insert checkpoint")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
    EvalLabelSampler(args.pickup_ckpt, args.insert_ckpt, device=args.device, log_dir=args.log_dir,
                     control_freq=args.control_freq, weight_decay=args.weight_decay, taper=args.taper,
                     done_threshold=args.done_threshold, insert_done=args.insert_done, hold_s=args.hold,
                     decide=args.decide, pred_hz=args.pred_hz, motion=args.motion, setpoint_delta=args.setpoint_delta,
                     setpoint=args.setpoint, extra=args.extra, pickup_prototypes=args.pickup_prototypes,
                     insert_prototypes=args.insert_prototypes, queue=args.queue, temperature=args.temperature,
                     steps=args.steps, settle_s=args.settle_s).run()
