import collections
import threading
import time

import einops
import numpy as np
import torch

from robot.env import URPose, Env, GRIP_CLOSED
from robot.interface import DualSenseInterface
from agent.model.policy import DiffusionPolicy
from agent.utils.utils import resize_image
from agent.dataset.sequence import target_offset
from robot.interrupt_sequence import InterruptSequence, interrupt  # noqa: F401 (re-exported)


# Maps a dataset.h5 observation field (the names used in policy.obs_fields, see
# scripts/rawdata_to_dataset.py) to how it's pulled from a live env obs dict.
# Each getter returns a 1-D array for one timestep; concatenating them in
# obs_fields order reproduces the state vector StitchedSequenceDataset trained on.
# NOTE: 'force' is the smoothed force — dataset uses an EWMA of actual_force, and
# filtered_force is the env's smoothed counterpart.
OBS_FIELD_GETTERS = {
    'pose': lambda s: np.asarray(s['actual_pose'], dtype=np.float32),
    'force': lambda s: np.asarray(s['filtered_force'], dtype=np.float32),
    'gripper_width': lambda s: np.asarray([s['gripper_width']], dtype=np.float32),
    'gripper_force': lambda s: np.asarray([s['gripper_force']], dtype=np.float32),
    # the controller's current K (6 diagonals, as dataset 'stiffness'), in log10
    'log_stiffness': lambda s: np.log10(np.asarray(s['stiffness'], dtype=np.float32)),
    # spring target relative to the arm (dataset DERIVED_OBS_FIELDS['target_offset'])
    'target_offset': lambda s: target_offset(s['target_pose'], s['actual_pose']).astype(np.float32),
}


# Training insert episodes start this long after the scripted transport restores the teleop gains
# (scripts/split_dataset.py --margin): the policies never saw the gain ramp, so on the robot insert
# predictions wait as long, and their history starts there too.
INSERT_MARGIN_S = 0.2


def history_start(phase, phase_t_start):
    """Earliest time a phase's observation history (and its first prediction) may use."""
    return phase_t_start + (INSERT_MARGIN_S if phase == 'insert' else 0.)


class ObsHistory:
    """
    Timestamped env obs, recorded at the control rate, from which a policy's observation
    history is picked at its training framerate. The dataset's history frames are 1 /
    framerate apart; a deque appended once per prediction spaces them at the inference
    period instead (~70+ ms for the ViT policies), which they were never trained on.
    """

    def __init__(self, maxlen=500):
        self._records = collections.deque(maxlen=maxlen)    # (t, obs), oldest first
        self._lock = threading.Lock()

    def record(self, obs, t=None):
        with self._lock:
            self._records.append((time.time() if t is None else t, obs))

    def frames(self, latest, t_latest, horizon, dt, t_min=None, keep_images=None):
        """
        [obs at t_latest - (horizon - 1) * dt, ..., obs at t_latest - dt, latest]: each
        earlier slot is the recorded obs nearest its time. Records before t_min (the start
        of the episode / phase) are ignored; slots older than every remaining record get the
        oldest one, as the dataset repeats an episode's first frame. keep_images: only the
        newest that many frames keep their 'image' (a long state history with one image,
        see img_horizon); older ones are copies with image None, so they are cheap to send.
        """
        out = self._frames(latest, t_latest, horizon, dt, t_min)
        if keep_images is not None and keep_images < len(out):
            out = [{**o, 'image': None} for o in out[:len(out) - keep_images]] + out[len(out) - keep_images:]
        return out

    def _frames(self, latest, t_latest, horizon, dt, t_min):
        if horizon <= 1:
            return [latest]
        with self._lock:
            records = [(t, o) for t, o in self._records
                       if t <= t_latest and (t_min is None or t >= t_min)]
        if not records:
            return [latest] * horizon
        times = np.array([t for t, _ in records])
        out = []
        for k in range(horizon - 1, 0, -1):
            i = int(np.argmin(np.abs(times - (t_latest - k * dt))))
            out.append(records[i][1])
        return out + [latest]

    def clear(self):
        with self._lock:
            self._records.clear()


def build_states(obs_deque, obs_fields):
    states = []
    for obs in obs_deque:
        s = obs['state']
        try:
            states.append(np.concatenate([OBS_FIELD_GETTERS[f](s) for f in obs_fields]))
        except KeyError as e:
            raise KeyError(
                f"obs_field {e} has no live-eval mapping in OBS_FIELD_GETTERS "
                f"(policy.obs_fields={obs_fields}). Add a getter or retrain without it.")
    return np.stack(states)  # (T, state_dim)


def img_horizon(policy):
    """Images a policy looks at (the newest of its obs_horizon frames): DiffusionPolicy / IntentPolicy
    img_horizon, or obs_horizon for checkpoints from before image and state histories were split.
    At least 1 (a state-only policy ignores the image it is given)."""
    h = getattr(policy, 'img_horizon', None)
    if h is None:
        cfg = getattr(policy, 'config', {})
        h = cfg.get('img_horizon', cfg.get('obs_horizon', policy.obs_horizon))
    return max(int(h), 1)


def get_actions(policy: DiffusionPolicy, obs_deque, device='cuda', return_gains=False):
    """
    obs_deque: sequence of env obs dicts (len == policy.obs_horizon), each with
               'image' and 'state' (the image only in the newest img_horizon(policy)). Images and the proprio state vector are built
               here; the state follows policy.obs_fields so it matches training.
    Returns (des_poses (H, 6) absolute [trans, rotvec], des_widths (H,),
    des_done (H,) end-of-episode score in [0, 1]) ready to execute.
    With return_gains, also the predicted impedance as {field: (H, 6) log10 gains}
    ({} for a policy without an impedance head); see apply_gains.
    """
    img_size = policy.img_size
    images = np.stack([resize_image(o['image'], (img_size, img_size), flip_channel=True)
                       for o in obs_deque[-img_horizon(policy):]])
    states = build_states(obs_deque, policy.obs_fields)  # (T, state_dim)

    # current absolute pose/width to integrate the (possibly delta) actions from: the actual
    # pose, or the spring target for policies trained target-anchored (policy.action_anchor)
    last = obs_deque[-1]['state']
    curr_pose, curr_gripper_width = policy.anchor_pose(last), last['gripper_width']

    nimages = einops.rearrange(
        torch.from_numpy(images).to(device, dtype=torch.float32), 't h w c -> t c h w')
    nstates = torch.from_numpy(states).to(device, dtype=torch.float32)

    conditions = {
        'rgb': (nimages / 255.0).unsqueeze(0),  # (1, T, C, H, W)
        'state': nstates.unsqueeze(0),          # (1, T, state_dim); policy normalizes internally
    }
    naction = policy.predict_action(conditions)
    naction = naction.detach().to('cpu').numpy()[0]

    # integrate deltas (per the policy's action_mode) into absolute poses + widths
    des_poses, des_widths, des_done = policy.integrate_actions(naction, curr_pose, curr_gripper_width)
    if return_gains:
        return des_poses, des_widths, des_done, policy.decode_impedance(naction, log=True)
    return des_poses, des_widths, des_done


# Impedance field (StitchedSequenceDataset.impedance_fields) -> Env.set_gains keyword
GAIN_KWARGS = {'stiffness': 'K', 'damping': 'D', 'mass': 'M'}


def apply_gains(env: Env, log_gains: dict, ramp_s=None):
    """
    Command predicted impedance gains. log_gains: {field: (6,) log10 gains}, one timestep
    of get_actions(..., return_gains=True). Gains are base-frame diagonals (see
    scripts/rawdata_to_dataset.py); the first call moves the controller from fdcc.toml's
    isotropic tool-frame gains to base axes. The env keeps its hold offset across the
    change, as it did for teleop. No-op for an empty dict.

    ramp_s: blend time; pass the command period (1 / control_freq) when calling every
    command, so the gains blend between commands like the pose does (Env.interpolate).
    """
    if not log_gains:
        return
    env.set_gains(frame='base', ramp_s=ramp_s,
                  **{GAIN_KWARGS[k]: 10 ** np.asarray(v, float) for k, v in log_gains.items()})


class SquarePressed(RuntimeError):
    """The operator pressed Square while wait_for_circle waited for Circle."""


def wait_for_circle(env: Env, iface: DualSenseInterface, close_gripper=False):
    freq = 250
    print('Waiting the circle...')
    while True:
        flag = iface.update(1 / freq)
        if flag == -1:
            raise SquarePressed('Square pressed, exiting.')

        des_pose = URPose(*iface.target_pose)
        des_gripper = iface.gripper_state
        if close_gripper:
            obs = env.step(
                des_pose=des_pose,
                des_gripper_state=des_gripper,
                des_zforce=iface.target_zforce,
                adaptive_mode=iface.adaptive_mode,
            )
        if des_gripper == GRIP_CLOSED:
            break
        time.sleep(1 / 250)

    time.sleep(0.1)
    env.gripper.wait_idle()
    time.sleep(1)
