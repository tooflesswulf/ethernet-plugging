"""
Split evaluation of intent policies (agent/model/intent_policy.py), as eval_splits.py runs
diffusion policies: a pickup and an insert policy, joined by the same scripted motions.

    pickup     pickup intent policy, until its done score crosses --done_threshold with the
               gripper closed (or DpadDown, or z-force > 10 N, as eval_splits.py)
    transport  scripted: let the grasp settle, up 2 cm, to Teleoperation.port_pose
    insert     insert intent policy, until the network comes up (or DpadUp; with
               --insert_done, also when its done score crosses the threshold)
    unplug     scripted: as Teleoperation.unplug_and_release
    done       stop

    python agent/eval/eval_intents.py --log_dir ../data/eval-intents \\
        --pickup_ckpt ../ckpts/intent-v2v3-pickup-noforce-h1-pad/ckpt_best.pth \\
        --insert_ckpt ../ckpts/intent-v2v3-insert-kobs-offset-h1-pad/ckpt_best.pth

Each policy predicts, from the latest observation, a chunk of label probabilities (one per
1 / framerate) and done scores; it runs in its own worker process, at most --pred_hz times a
second, and its chunks are ensembled per control step by the RealtimeActionChunkingBuffer of
eval_realtime.py (the probabilities ride in its linearly averaged gains channel). The buffer
reads each chunk at its own age, so older chunks bring in their later steps; it keeps enough
chunks to cover the whole horizon (at the ~150 chunks/s the policy runs at uncapped, its
default 32 covered 0.21 s, steps 0-4, where a stationary arm's "idle, then move" chunks are
still idle: the first robot runs stalled there). Every control step, IntentExecutor turns the
ensembled probabilities into a command, as primitive_teleop.py does with the stick:
    label     --decide intent (default): the intent with the most probability summed over its
              labels, then its most probable label (P(intent) P(arg | intent), from the flat
              output); --decide label: the most probable label. Movement split over several
              directions otherwise loses to idle. 'scripted' never. A new label is adopted once
              it has been the choice for --hold seconds (the labeller merges runs under 0.15 s)
    motion    --motion argmax: the label's prototype twist (robot/intent_prototypes.json) integrated
              onto the target. --motion expected: the probability-weighted sum of the prototype
              twists, sum_l P(l) twist(l), over the labels of the current mode (other modes' labels
              count as holding): opposite directions cancel and an uncertain policy moves slowly, as
              the diffusion policy does (its wrong-direction plans are ~6 mm/s against ~20 mm/s
              right; the argmax runs a wrong label at full sweep speed, ~49 mm/s). The label still
              sets the mode and the gripper, and the arm holds while it is grip[..].
              Labels outside the vocabulary (rotate, press) hold unless --extra
    mode      set by the intent, forward only in insert (the demos never go back): descend /
              slide (press) -> z-force: the setpoint starts at the measured Fz (as Triangle) and
              ramps at full L2's rate to that reading + --setpoint_delta, what the operators added
              (the force sensor drifts, so an absolute target can sit below the reading and the
              loop lifts the arm); --setpoint gives an absolute target instead;
              push_in / back_off -> stiff base z (Teleoperation.toggle_stiff_z). Other intents
              keep the mode. Pickup stays free.
    gripper   pickup: grip[open | close] commands the gripper; insert holds it closed (as
              experiments/dagger_insert.py), and grip labels hold
The DualSense only steers the phases (DpadDown / DpadUp, Square aborts): its sticks, Triangle
and Cross do nothing.

With --log_dir, next to rawdata.h5: phases.json (as eval_splits.py), intents.npz (per control
step on commands/time: phase, label, mode, probability of the label, done score, setpoint) and
chunks_<phase>.npz (every predicted chunk: t_obs, probs, dones, obs). The label's probability in
intents.npz is that of the label; p_intent that of its intent.
"""
from agent.eval.eval_splits import EvalSplits
from agent.eval.realtime_chunking import RealtimeActionChunkingBuffer
from agent.eval.policy_worker import PolicyWorker
from agent.utils.robot_utils import ObsHistory, build_states, history_start, img_horizon, wait_for_circle
from agent.utils.utils import resize_image
from agent.dataset.sequence import IMAGE_SIZE
from agent.model.intent_policy import IntentPolicy
from teleoperation import Teleoperation, STIFF_Z_K, GRIP_WIDTH_MM, GRIP_FORCE_N, GRIP_SPEED_MMPS, GRIP_PULLBACK_MM
from robot.intents import Prototypes, PROTOTYPES, LabelClock, command, command_twist
from robot.env import URPose, GRIP_OPEN, GRIP_CLOSED
from robot import robot_execution, fdcc
import numpy as np
import argparse
import threading
import json
import time
import gc
import os

POLICY_PHASES = ('pickup', 'insert')
# [N] the operators' setpoint raise after Triangle: median of 80 v2/v3 demos (p10-p90 1.2-2.5), from a
# reading of -0.3-0.5 N to ~1.9 N, 2 s in
SETPOINT_DELTA_N = 1.8
MODES = ('free', 'zforce', 'stiff-z')                 # the order insert goes through
INTENT_MODE = {'descend': 'zforce', 'slide': 'zforce', 'press': 'zforce', 'wiggle': 'zforce',
               'seated': 'zforce',          # scripts/seated_vocab.py: slide's commands after the seat
               'push_in': 'stiff-z', 'back_off': 'stiff-z'}


# ============================================================
# Inference (worker process)
# ============================================================
def get_intents(policy, obs_deque, device):
    """Label probabilities (H, n_labels) and done scores (H,) from env obs dicts, preprocessed as
    robot_utils.get_actions does for the diffusion policies (the same as training's getimage)."""
    import torch
    images = np.stack([resize_image(o['image'], (IMAGE_SIZE, IMAGE_SIZE), flip_channel=True)
                       for o in obs_deque[-img_horizon(policy):]])
    states = build_states(obs_deque, policy.config['obs_fields'])
    cond = {'rgb': torch.from_numpy(images).to(device, torch.float32).permute(0, 3, 1, 2).unsqueeze(0) / 255.0,
            'state': torch.from_numpy(states).to(device, torch.float32).unsqueeze(0)}
    probs, done = policy.predict(cond)
    return probs[0].cpu().numpy(), done[0].cpu().numpy()


def serve_intents(conn, ckpt, device):
    """PolicyWorker loop for an IntentPolicy."""
    import torch
    policy = IntentPolicy.from_checkpoint(ckpt, device).eval()
    conn.send('ready')
    while True:
        obs_seq = conn.recv()
        if obs_seq is None:
            break
        with torch.no_grad():
            conn.send(get_intents(policy, obs_seq, device))


# ============================================================
# Label -> command (no hardware: scripts can replay it on logged obs)
# ============================================================
OFFLINE_ONLY = {'scripted', 'press[up]', 'press[down]'}     # in every intent dataset's label set, never executed


def check_vocabulary(label_names, protos, ckpt):
    """A checkpoint's labels must be the vocabulary file's (scripts/intent_dataset.py --vocab), less OFFLINE_ONLY:
    otherwise labels it was trained on would silently hold, or prototypes would be for a different label set."""
    ours, theirs = set(label_names) - OFFLINE_ONLY, set(protos.labels)
    if ours != theirs:
        raise SystemExit(f'{ckpt}: labels differ from --prototypes {protos.path}; '
                         f'only in the checkpoint: {sorted(ours - theirs)}; only in the file: {sorted(theirs - ours)}')


class IntentExecutor:
    """
    Per control step: ensembled label probabilities -> the label to execute (with the --hold
    rule), the mode it asks for, and the gripper. The caller applies modes and integrates the
    command (robot/intents.command).
    """

    def __init__(self, label_names, phase, hold_s, decide='intent', protos=None):
        """protos: a robot.intents.Prototypes, for expected_twist."""
        assert decide in ('intent', 'label'), decide
        self.names = list(label_names)
        if protos is not None:
            tw = [protos.mean_twist(n) for n in self.names]     # non-executing labels hold: zero twist; a wiggle, its lean
            self.V, self.W = np.array([t[0] for t in tw]), np.array([t[1] for t in tw])
        mode_of = [INTENT_MODE.get(n.split('[')[0]) for n in self.names]
        self.allowed = {m: np.array([mo in (None, m) for mo in mode_of]) for m in MODES}
        self.phase, self.hold_s, self.decide = phase, hold_s, decide
        intents = [n.split('[')[0] for n in self.names]
        self.intent_names = sorted(set(intents), key=intents.index)
        self.intent_of = np.array([self.intent_names.index(i) for i in intents])     # label -> intent index
        self.label, self.mode = 'idle', 'free'
        self.gripper = GRIP_OPEN if phase == 'pickup' else GRIP_CLOSED
        self._cand, self._cand_t = None, None

    def choose(self, probs):
        """The label to execute from (n_labels,) probabilities, by --decide."""
        if self.decide == 'label':
            return self.names[int(np.argmax(probs))]
        p_int = np.bincount(self.intent_of, weights=probs, minlength=len(self.intent_names))
        k = int(np.argmax(p_int))
        return self.names[int(np.argmax(np.where(self.intent_of == k, probs, -1.)))]

    def expected_twist(self, probs, mode):
        """sum_l P(l) twist(l) over the labels allowed in `mode` (base v m/s, w rad/s); the rest count as holding."""
        p = np.where(self.allowed[mode], probs, 0.)
        return p @ self.V, p @ self.W

    def p_intent(self, probs, label):
        return float(probs[self.intent_of == self.intent_of[self.names.index(label)]].sum())

    def step(self, probs, t):
        """probs: (n_labels,) ensembled probabilities at time t. Returns (label, mode, gripper)."""
        best = self.choose(probs)
        if best == self.label or self.hold_s <= 0:
            self._cand = None
            self.label = best
        elif best != self._cand:
            self._cand, self._cand_t = best, t
        elif t - self._cand_t >= self.hold_s:
            self.label, self._cand = best, None
        intent = self.label.split('[')[0]
        if self.phase == 'insert':
            want = INTENT_MODE.get(intent, self.mode)
            if MODES.index(want) > MODES.index(self.mode):
                self.mode = want
        elif intent == 'grip':
            self.gripper = GRIP_CLOSED if self.label == 'grip[close]' else GRIP_OPEN
        return self.label, self.mode, self.gripper


# ============================================================
# Evaluation
# ============================================================
class EvalIntents(robot_execution.RobotExecution):
    PICKUP_FZ_MAX = EvalSplits.PICKUP_FZ_MAX
    last_obs = None                 # set by run() after the first step
    # the scripted motions of eval_splits.py; they call set_phase / get_action, defined here
    start_transport = EvalSplits.start_transport
    start_unplug = EvalSplits.start_unplug

    def __init__(self, pickup_ckpt, insert_ckpt, device='cuda', log_dir=None, control_freq=100.0,
                 weight_decay=0.5, taper=0.15, done_threshold=0.5, insert_done=False, hold_s=0.1,
                 decide='intent', pred_hz=20.0, motion='argmax', setpoint_delta=SETPOINT_DELTA_N, setpoint=None, extra=False,
                 prototypes=PROTOTYPES, insert_prototypes=None):
        self.ckpts = {'pickup': str(pickup_ckpt), 'insert': str(insert_ckpt)}
        # the workers load while the robot homes; the CPU copies only answer config questions
        self.workers = {p: PolicyWorker(c, device, serve=serve_intents) for p, c in self.ckpts.items()}
        self.policies = {p: IntentPolicy.from_checkpoint(c, 'cpu').eval() for p, c in self.ckpts.items()}
        for p, pol in self.policies.items():
            assert pol.config['phase'] in (None, p), f'{self.ckpts[p]} is a {pol.config["phase"]} policy'
        # one vocabulary per phase (insert_prototypes None: the same as pickup's)
        self.protos_by_phase = {'pickup': Prototypes(prototypes, extra=extra),
                                'insert': Prototypes(insert_prototypes or prototypes, extra=extra)}
        for p, pol in self.policies.items():
            check_vocabulary(pol.label_names, self.protos_by_phase[p], self.ckpts[p])
        self.label_clock = LabelClock(1.0 / control_freq)
        self.done_threshold, self.insert_done = done_threshold, insert_done
        self.hold_s, self.decide, self.pred_hz, self.motion = hold_s, decide, pred_hz, motion
        self.setpoint_delta, self.setpoint = setpoint_delta, setpoint
        self.sp_target = 0.         # this z-force window's target, set on entering it
        self.config = dict(ckpts=self.ckpts, done_threshold=done_threshold, insert_done=insert_done, hold_s=hold_s,
                           decide=decide, pred_hz=pred_hz, motion=motion, setpoint_delta=setpoint_delta, setpoint=setpoint, extra=extra,
                           weight_decay=weight_decay, taper=taper,
                           corpus_hash={p: v.meta.get('corpus_hash') for p, v in self.protos_by_phase.items()},
                           prototypes={p: v.path for p, v in self.protos_by_phase.items()})
        # the demos' gripper settings (teleoperation.py), which training read from them
        super().__init__(path=log_dir, control_freq=control_freq, gwidth=GRIP_WIDTH_MM, gforce=GRIP_FORCE_N,
                         gspeed=GRIP_SPEED_MMPS, gpullback=GRIP_PULLBACK_MM,
                         env_metadata=dict(grip_width_mm=GRIP_WIDTH_MM, grip_force_n=GRIP_FORCE_N,
                                           grip_speed_mmps=GRIP_SPEED_MMPS, grip_pullback_mm=GRIP_PULLBACK_MM,
                                           eval_intents=json.dumps(self.config)))
        # the sticks, Triangle and Cross do nothing; iface.update still reads Square and the D-pad
        self.iface.update_pos_mode = self.iface.update_force_mode = lambda act, dt: None
        self.iface.enable_zadaptive = False
        # enough chunks to cover a whole horizon at pred_hz (the default cap, 32, is sized for diffusion's
        # few chunks a second); expired ones are pruned anyway
        self.buffers = {p: RealtimeActionChunkingBuffer(
                            action_dt=1.0 / pol.config['framerate'], weight_decay=weight_decay, taper=taper,
                            max_chunks=int(np.ceil(pol.chunk / pol.config['framerate'] * pred_hz)) + 2)
                        for p, pol in self.policies.items()}
        self.obs_history = ObsHistory()
        self.prediction_thread = threading.Thread(target=self.prediction_loop)
        self.phase, self.phase_t_start, self.phase_log = 'pickup', time.time(), []
        self.executor = IntentExecutor(self.policies['pickup'].label_names, 'pickup', hold_s, decide, self.protos)
        self.mode, self.done, self.p_label, self.p_intent = 'free', 0., 0., 0.
        self._stepped = False
        self.log = {k: [] for k in ('t', 'phase', 'label', 'mode', 'p_label', 'p_intent', 'done', 'setpoint')}

    # ------------------------------------------------------------ phases
    @property
    def protos(self):
        """The current phase's vocabulary (scripted phases: insert's, the last one used)."""
        return self.protos_by_phase['pickup' if getattr(self, 'phase', 'pickup') == 'pickup' else 'insert']

    def set_phase(self, phase, reason=None):
        """Enter `phase`; `reason` is what ended the current one."""
        now = time.time() - self.env.t0
        if self.phase_log:
            self.phase_log[-1].update(t_end=now, end=reason)
        self.phase_log.append({'phase': phase, 't_start': now})
        self.phase, self.phase_t_start = phase, time.time()
        # Bookkeeping only, as Teleoperation's sequences reset stiff_z: a scripted motion sets its own
        # gains and z mode, and leaves the iface free at its last target with the gains restored.
        self.mode = 'free'
        if phase in POLICY_PHASES:
            self.executor = IntentExecutor(self.policies[phase].label_names, phase, self.hold_s, self.decide, self.protos)
        print(f'\n[{now:6.1f} s] {phase}' + (f'  ({reason})' if reason else ''))

    def set_mode(self, mode):
        """Teleop's mode switches: Triangle (z-force, from the measured force) and Cross (stiff base z)."""
        if mode == self.mode:
            return
        iface = self.iface
        if self.mode == 'zforce':
            iface.adaptive_mode = False
            iface.deactivate_adaptive_mode()
        if self.mode == 'stiff-z':
            self.env.restore_gains()
        if mode == 'zforce':
            iface.adaptive_mode = True
            iface.activate_adaptive_mode()          # the setpoint starts at the filtered Fz reading
            reading = float(iface.target_zforce)
            self.sp_target = self.setpoint if self.setpoint is not None else reading + self.setpoint_delta
            if self.phase_log:
                self.phase_log[-1].setdefault('zforce', []).append(dict(
                    t=time.time() - self.env.t0, reading=reading, target=self.sp_target))
            print(f'\nz-force: Fz reading {reading:.2f} N, setpoint -> {self.sp_target:.2f} N')
        if mode == 'stiff-z':
            K = fdcc._six(self.env.imp.p.K)
            K[2] = STIFF_Z_K
            self.env.set_gains(K=K, frame='base')
        print(f'\n{self.mode} -> {mode}')
        self.mode = mode

    # ------------------------------------------------------------ control
    def get_action(self):
        """Only reached in policy phases: an InterruptSequence shadows it during the scripted ones."""
        buttons = self.iface.dualsense.state
        state = self.last_obs['state'] if self.last_obs else None
        if self.phase == 'pickup' and buttons.DpadDown:
            return self.start_transport('DpadDown')
        if self.phase == 'pickup' and state is not None and state['filtered_force'][2] > self.PICKUP_FZ_MAX:
            return self.start_transport(f'fz > {self.PICKUP_FZ_MAX:g} N')
        if self.phase == 'insert':
            if self.env.network_status:
                return self.start_unplug('network')
            if buttons.DpadUp:
                return self.start_unplug('DpadUp')

        buffer = self.buffers[self.phase]
        now = time.time()
        act = None if buffer.is_empty() else buffer.get_action(now + self.control_dt, t_now=now)
        if act is None:
            return None             # no prediction yet (or a stall): repeat the last command
        _, _, self.done, probs = act
        label, mode, gripper = self.executor.step(probs, now)
        self.p_label = float(probs[self.executor.names.index(label)])
        self.p_intent = self.executor.p_intent(probs, label)
        if self.done > self.done_threshold:
            if self.phase == 'pickup' and gripper == GRIP_CLOSED:
                return self.start_transport(f'done={self.done:.2f}')
            if self.phase == 'insert' and self.insert_done:
                return self.start_unplug(f'done={self.done:.2f}')
        self.set_mode(mode)
        iface = self.iface
        if label.startswith('grip'):
            label = 'idle'          # insert: the gripper stays closed; either way the arm holds
        elif self.motion == 'expected':
            v, w = self.executor.expected_twist(probs, self.mode)
            iface.targ_pose, iface.targ_zforce = command_twist(iface.target_pose, iface.target_zforce, v, w, self.mode,
                                                               self.control_dt, self.sp_target)
            self._stepped = True
            return URPose(*iface.target_pose), gripper, iface.adaptive_mode, iface.target_zforce
        iface.targ_pose, iface.targ_zforce = command(iface.target_pose, iface.target_zforce, label, self.mode,
                                                     self.protos, self.control_dt, self.sp_target, self.label_clock(label))
        self._stepped = True
        return URPose(*iface.target_pose), gripper, iface.adaptive_mode, iface.target_zforce

    def prediction_loop(self):
        """The current phase's policy on the latest obs, at most pred_hz times a second; idle in scripted phases."""
        period = 1.0 / self.pred_hz if self.pred_hz else 0.
        t_next = time.time()
        while not self.stop_event.is_set():
            wait = t_next - time.time()
            if wait > 0:
                time.sleep(wait)
            t_next = max(t_next + period, time.time())        # after a stall, resume the cadence from now
            phase = self.phase
            if phase not in POLICY_PHASES:
                time.sleep(0.01)
                continue
            policy, worker, buffer = self.policies[phase], self.workers[phase], self.buffers[phase]
            t_min = history_start(phase, self.phase_t_start)
            if time.time() < t_min:
                time.sleep(0.01)
                continue
            t_obs = time.time()
            # history from this phase only, as the training episodes were cut
            obs_deque = self.obs_history.frames(self.env.get_obs(), t_obs, policy.obs_horizon,
                                                1.0 / policy.config['framerate'], t_min=t_min,
                                                keep_images=img_horizon(policy))
            probs, dones = worker.get_actions(obs_deque)
            if self.phase != phase:
                continue            # predicted across a phase change: never executed
            H = len(dones)
            chunk = buffer.add_chunk(t_obs, np.zeros((H, 6)), np.zeros(H), dones, probs)
            buffer.dolog(chunk, build_states(obs_deque, policy.config['obs_fields']), time.time())

    # ------------------------------------------------------------ run loop hooks
    def pre_run(self):
        wait_for_circle(self.env, self.iface, close_gripper=False)
        for w in self.workers.values():
            w.wait_ready()
        if not gc.get_freeze_count():       # as EvalRealtimeChunking.pre_run
            gc.collect()
            gc.freeze()
        print('Starting intent evaluation...')
        self._t_pred_start = time.time()
        self.obs_history.clear()
        self.set_phase('pickup')
        self.prediction_thread.start()

    def post_step(self, obs, action):
        self.obs_history.record(obs)
        L = self.log
        L['t'].append(self.env.commands[-1].time)      # rawdata.h5 commands/time of this step
        L['phase'].append(self.phase)
        L['label'].append(self.executor.label if self._stepped else 'scripted')
        L['mode'].append(self.mode if self._stepped else 'scripted')
        L['p_label'].append(self.p_label if self._stepped else np.nan)
        L['p_intent'].append(self.p_intent if self._stepped else np.nan)
        L['done'].append(self.done if self._stepped else np.nan)
        L['setpoint'].append(action[3] if action[2] else np.nan)
        self._stepped = False

    def runtime_info(self):
        st = self.last_obs['state']
        n = sum(b._chunk_count for b in self.buffers.values())
        rate = n / max(time.time() - self._t_pred_start, 1e-3)
        zf = f' sp {self.iface.target_zforce:3.1f} N' if self.iface.adaptive_mode else ''
        print(f'{self.phase:9s} {self.executor.label:<24s} p {self.p_intent:.2f}/{self.p_label:.2f} {self.mode:7s}{zf} '
              f'done {self.done:.2f}  fz {st["filtered_force"][2]:6.2f}  {rate:4.1f} chunks/s', end='\r')

    def close(self):
        if self.prediction_thread.is_alive():
            self.prediction_thread.join(timeout=2.0)
        for w in self.workers.values():
            w.close()
        super().close()             # Env.close saves rawdata.h5 into env.epi_path
        self.save_episode()

    def save_episode(self):
        """phases.json, intents.npz and chunks_<phase>.npz into env.epi_path. Returns whether it plugged in."""
        if self.phase_log and 't_end' not in self.phase_log[-1] and self.phase != 'done':
            self.phase_log[-1].update(t_end=time.time() - self.env.t0, end='aborted')
        success = any(p['phase'] == 'insert' and p.get('end') == 'network' for p in self.phase_log)
        print('\nPhases: ' + ' -> '.join(f"{p['phase']} ({p.get('end')})" for p in self.phase_log))
        if not hasattr(self, 'gate_events'):      # eval_seated.py's gate: the network comes up in its push, and it says
            print(f'Plugged in: {"yes" if success else "no"}')
        if self.protos.unknown:
            print(f'labels with no prototype (held): {sorted(self.protos.unknown)}')
        if self.env.dataset_path is None:
            return success
        path = self.env.epi_path
        with open(path / 'phases.json', 'w') as f:
            json.dump({**self.config, 'success': success, 'phases': self.phase_log}, f, indent=2)
        np.savez(path / 'intents.npz', **{k: np.array(v) for k, v in self.log.items()})
        for phase, buffer in self.buffers.items():
            logs = buffer._logs
            if not logs:
                continue
            c = [l['chunk'] for l in logs]
            np.savez_compressed(
                path / f'chunks_{phase}.npz',
                t_obs=np.array([x.t_obs for x in c]) - self.env.t0,     # rawdata.h5 clock
                t_add=np.array([l['t'] for l in logs]) - self.env.t0,
                probs=np.stack([x.gains for x in c]).astype(np.float32), dones=np.stack([x.dones for x in c]),
                obs=np.stack([l['obs'] for l in logs]), label_names=np.array(self.policies[phase].label_names),
                obs_fields=np.array(self.policies[phase].config['obs_fields']))
        return success


def parse_args():
    p = argparse.ArgumentParser(description='Split (pickup -> transport -> insert -> unplug) evaluation of intent policies.')
    p.add_argument('--pickup_ckpt', default='../ckpts/intent-v2v3-pickup-kernel-frozen-l1.0/ckpt_final.pth')
    p.add_argument('--insert_ckpt', default='../ckpts/intent-v2v3-insert-kobs-offset-h1-pad/ckpt_best.pth')
    p.add_argument('--device', default='cuda')
    p.add_argument('--log_dir', default=None, help='where to save robot log data (None disables logging)')
    p.add_argument('--control_freq', '--hz', type=float, default=100.0)
    p.add_argument('--weight_decay', type=float, default=0.5,
                   help='recency-weighting rate (1/s) for ensembling overlapping chunks')
    p.add_argument('--taper', type=float, default=0.15, help="seconds a chunk's weight ramps in and out (0 = off)")
    p.add_argument('--pred_hz', type=float, default=20.0,
                   help="chunks predicted per second at most (0 = as fast as it runs; the policy's framerate is 20)")
    p.add_argument('--decide', default='intent', choices=['intent', 'label'],
                   help='intent: the most probable intent (summed over its labels), then its most probable label; '
                        'label: the most probable label')
    p.add_argument('--motion', default='expected', choices=['argmax', 'expected'],
                   help="argmax: the chosen label's prototype; expected: the probability-weighted prototype twist")
    p.add_argument('--hold', type=float, default=0.1,
                   help='seconds a new label must stay the most probable before it is executed (0 = off)')
    p.add_argument('--done_threshold', type=float, default=0.5,
                   help='done score that ends pickup (and insert, with --insert_done)')
    p.add_argument('--insert_done', action='store_true', help="also end insert on the policy's done score")
    p.add_argument('--setpoint_delta', type=float, default=SETPOINT_DELTA_N,
                   help='[N] z-force mode ramps the setpoint to the Fz reading at its start + this')
    p.add_argument('--setpoint', type=float, default=None,
                   help='[N] absolute z-force setpoint instead (subject to the force sensor drift)')
    p.add_argument('--extra', action=argparse.BooleanOptionalAction, default=False,
                   help='execute rotate[..] / press[..] (not in the vocabulary) instead of holding')
    p.add_argument('--prototypes', default=str(PROTOTYPES),
                   help='vocabulary file: label list and what each label commands (must match the checkpoints)')
    p.add_argument('--insert_prototypes', default=None,
                   help="the insert checkpoint's vocabulary, if not --prototypes (e.g. robot/vocab_taps.json)")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
    EvalIntents(args.pickup_ckpt, args.insert_ckpt, device=args.device, log_dir=args.log_dir,
                control_freq=args.control_freq, weight_decay=args.weight_decay, taper=args.taper,
                done_threshold=args.done_threshold, insert_done=args.insert_done, hold_s=args.hold,
                decide=args.decide, pred_hz=args.pred_hz, motion=args.motion,
                setpoint_delta=args.setpoint_delta, setpoint=args.setpoint, extra=args.extra, prototypes=args.prototypes,
                insert_prototypes=args.insert_prototypes).run()
