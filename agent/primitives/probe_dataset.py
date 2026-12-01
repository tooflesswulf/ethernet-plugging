"""
Torch dataset of excitation-probe windows, for the forward model and the primitive decoder.
Probe data only (agent/primitives/probe_data.py segments); the demos stay out for now.

One sample is a "now" index in a trial segment, everything in the TCP frame AT NOW (poses
as [p; rotvec] of T_now^-1 T, twists and wrenches on now's axes):

  history, raw control-rate samples over the last hist_s, NOT resampled (the history
  encoder takes the times), left-padded to a fixed length with a mask:
    h_tau   [Lh]      t - t_now, s (<= 0)
    h_x     [Lh, 6]   pose
    h_V     [Lh, 6]   measured twist
    h_F     [Lh, 6]   wrench (filtered, not deadbanded)
    h_mask  [Lh]      True = real sample
  the controller's state at now (what the law needs to roll forward exactly):
    V_cmd   [6]       commanded twist
    F_c     [6]       wrench as the controller saw it
    xi      [6]       spring error to the held target, body (= the target now, small-angle)
  the future, on a uniform grid of n_fut steps of fut_dt (t_now + k fut_dt, k = 1..n_fut):
    c_target [n,6]    held target (the command, pose the spring pulls toward)
    c_K, c_D [n,6]    gains (tool axes)
    y_x      [n,6]    resulting pose
    y_F      [n,6]    resulting wrench (env's filtered_force: a 2.4 Hz low-pass, alpha 0.03)
    y_Fc     [n,6]    the wrench the controller used (30 Hz low-pass, deadband, clamp)
  labels, for analysis and stratifying (not inputs):
    contact  []       mean |F| over the window > contact_N
    guard    []       a drift guard tripped inside the future window
    seg      []       segment index

    train, val = ProbeWindows.split(load_probe(), val_sessions=2)
    loader = DataLoader(train, batch_size=256, shuffle=True, num_workers=4)
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset


def to_frame(T_ref_p, R_ref, pose):
    """UR poses [N,6] -> [p; rotvec] of ref^-1 pose."""
    return np.r_['1', R_ref.inv().apply(pose[:, :3] - T_ref_p),
                 (R_ref.inv() * R.from_rotvec(pose[:, 3:])).as_rotvec()]


def rotate_halves(Rm, x):
    """[N,6] linear/angular halves rotated by Rm (one rotation or one per row)."""
    return np.r_['1', Rm.apply(x[:, :3]), Rm.apply(x[:, 3:])]


class ProbeWindows(Dataset):
    def __init__(self, segs, hist_s=1.0, fut_dt=0.01, n_fut=50, stride_s=0.02,
                 contact_N=3.0, hist_keep=1.0, seed=None, seg_ids=None):
        """
        segs: probe_data.load_probe() segments. stride_s: spacing of "now" indices.
        hist_keep < 1 drops each history sample with probability 1 - hist_keep on every
        __getitem__ (timing augmentation for the nonuniform history encoder).
        """
        self.segs = segs
        self.seg_ids = list(range(len(segs))) if seg_ids is None else seg_ids
        self.hist_s, self.fut_dt, self.n_fut = hist_s, fut_dt, n_fut
        self.contact_N, self.hist_keep = contact_N, hist_keep
        self.rng = np.random.default_rng(seed)
        fut_s = fut_dt * n_fut

        self.index = []                 # (segment, now index)
        self.Lh = 0
        for k in self.seg_ids:
            s = self.segs[k]
            t, ok = s['t'], s['phase'] >= 0
            bad = np.flatnonzero(~ok)   # a window must not span an abort / the end
            i_lo, i_hi = np.searchsorted(t, hist_s), np.searchsorted(t, t[-1] - fut_s, 'right')
            for i in range(i_lo, i_hi, max(1, int(round(stride_s / np.median(np.diff(t)))))):
                a, b = np.searchsorted(t, t[i] - hist_s), np.searchsorted(t, t[i] + fut_s, 'right')
                if bad.size and ((bad >= a) & (bad < b)).any():
                    continue
                self.index.append((k, i))
                self.Lh = max(self.Lh, i + 1 - a)

    @classmethod
    def split(cls, segs, val_sessions=2, seed=0, val=None, **kw):
        """
        Train / val by whole sessions (one anchor each), so val anchors are unseen. val: the
        (episode, session) pairs to hold out; None = val_sessions picked at random.
        """
        sessions = sorted({(s['episode'], s['session']) for s in segs})
        if val is None:
            pick = np.random.default_rng(seed).permutation(len(sessions))[:val_sessions]
            val = [sessions[j] for j in pick]
        val = set(map(tuple, val))
        assert val <= set(sessions), val - set(sessions)
        ids = lambda want: [k for k, s in enumerate(segs) if ((s['episode'], s['session']) in val) == want]
        return cls(segs, seg_ids=ids(False), **kw), cls(segs, seg_ids=ids(True), **kw)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        k, i = self.index[n]
        s = self.segs[k]
        t = s['t']
        p_now, R_now = s['pose'][i, :3], R.from_rotvec(s['pose'][i, 3:])

        # history: raw samples in (t_now - hist_s, t_now], on now's axes
        a = np.searchsorted(t, t[i] - self.hist_s)
        h = np.arange(a, i + 1)
        if self.hist_keep < 1:
            keep = self.rng.random(len(h)) < self.hist_keep
            keep[-1] = True             # now itself always
            h = h[keep]
        R_rel = R_now.inv() * R.from_rotvec(s['pose'][h, 3:])     # body axes at h -> now's
        hist = dict(h_tau=t[h] - t[i],
                    h_x=to_frame(p_now, R_now, s['pose'][h]),
                    h_V=rotate_halves(R_rel, s['V'][h]),
                    h_F=rotate_halves(R_rel, s['F'][h]))
        pad = self.Lh - len(h)
        out = {key: np.concatenate([np.zeros((pad,) + v.shape[1:]), v]) for key, v in hist.items()}
        out['h_mask'] = np.r_[np.zeros(pad, bool), np.ones(len(h), bool)]

        # future on a uniform grid: interpolate the raw samples (targets move at 100 Hz)
        tq = t[i] + self.fut_dt * np.arange(1, self.n_fut + 1)
        b = np.searchsorted(t, tq[-1], 'right') + 1
        f = np.arange(i, min(b, len(t)))
        interp = lambda x: np.stack([np.interp(tq, t[f], x[:, c]) for c in range(x.shape[1])], 1)
        x_f = to_frame(p_now, R_now, s['pose'][f])
        R_rel_f = R_now.inv() * R.from_rotvec(s['pose'][f, 3:])
        out.update(c_target=interp(to_frame(p_now, R_now, s['target'][f])),
                   c_K=interp(s['K'][f]), c_D=interp(s['D'][f]),
                   y_x=interp(x_f), y_F=interp(rotate_halves(R_rel_f, s['F'][f])),
                   y_Fc=interp(rotate_halves(R_rel_f, s['F_c'][f])),
                   V_cmd=s['V_cmd'][i], F_c=s['F_c'][i], xi=s['xi'][i])

        w = np.arange(a, f[-1] + 1)
        out['contact'] = np.linalg.norm(s['F'][w, :3], axis=1).mean() > self.contact_N
        g = s['guard_t']
        out['guard'] = g is not None and t[i] < g <= tq[-1]
        out['seg'] = k
        return {key: torch.as_tensor(v, dtype=torch.float32 if np.asarray(v).dtype.kind == 'f' else None)
                for key, v in out.items()}

    def stats(self, n=4000):
        """Mean / std per channel of the float fields, from n random samples (for normalizing)."""
        idx = self.rng.choice(len(self), min(n, len(self)), replace=False)
        acc = {}
        for j in idx:
            d = self[j]
            m = d['h_mask']
            for key, v in d.items():
                if v.dtype != torch.float32 or v.ndim == 0 or key == 'h_tau':
                    continue
                acc.setdefault(key, []).append(v[m] if key.startswith('h_') else v.reshape(-1, v.shape[-1]))
        return {key: (torch.cat(v).mean(0), torch.cat(v).std(0) + 1e-6) for key, v in acc.items()}
