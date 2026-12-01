"""
Forward models and the primitive decoder, on ProbeWindows batches (probe_dataset.py).

Forward model: (history, controller state, command chunk, gains) -> (pose, wrench) chunk.
  ForwardDirect   a transformer over the command steps predicts pose and wrench outright;
  ForwardPhysics  only the environment wrench is learned (a GRU over the steps, closed
                  loop on the simulated pose); the motion comes from fdcc.py's law,
                  integrated at the controller's 2 ms with its deadband and clamps.
History encoders: 'none' (now only), 'kernel' (learned continuous-time kernels over the
raw nonuniform samples), 'gru' (GRU over every 4th sample with its time step as input).

Primitive model: VQ code from (context, outcome) -> decoder -> (target path, K, zeta),
gains constant over the chunk. Trained through a frozen forward model.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DT = 0.002
LIN, ROT = slice(0, 3), slice(3, 6)
M_DIAG = torch.tensor([15., 15., 15., 0.6, 0.6, 0.6])         # fdcc.toml mass, constant in the probes
DEADBAND = (1.5, 0.4)                                           # fdcc.toml [wrench]
SPEED, ACCEL = (0.08, 0.9), (2.0, 4.0)                          # [limits]
PROBE_CLAMP = (60.0, 6.0)                                       # excitation_probe --wrench_clamp
ENV_ALPHA = 0.03                                                # env.py force_alpha (2.4 Hz at 500 Hz)


def mlp(d_in, d_hid, d_out, n=2, act=nn.GELU):
    layers, d = [], d_in
    for _ in range(n):
        layers += [nn.Linear(d, d_hid), act()]
        d = d_hid
    return nn.Sequential(*layers, nn.Linear(d, d_out))


# ------------------------------------------------------------------ normalization

class Norm(nn.Module):
    """Per-channel mean / std of the fields, from the training split."""
    FIELDS = ('h_x', 'h_V', 'h_F', 'V_cmd', 'F_c', 'xi', 'c_target', 'y_x', 'y_F')

    def __init__(self, data=None):
        super().__init__()
        for k in self.FIELDS + ('logK', 'logD'):
            self.register_buffer(f'{k}_m', torch.zeros(6))
            self.register_buffer(f'{k}_s', torch.ones(6))
        if data is not None:
            for k in self.FIELDS:
                v = data[k]
                v = v[data['h_mask']] if k.startswith('h_') else v.reshape(-1, 6)
                getattr(self, f'{k}_m').copy_(v.mean(0))
                getattr(self, f'{k}_s').copy_(v.std(0) + 1e-6)
            for k, src in (('logK', 'c_K'), ('logD', 'c_D')):
                v = data[src].reshape(-1, 6).log()
                getattr(self, f'{k}_m').copy_(v.mean(0))
                getattr(self, f'{k}_s').copy_(v.std(0) + 1e-6)

    def __call__(self, k, x):
        return (x - getattr(self, f'{k}_m')) / getattr(self, f'{k}_s')

    def inv(self, k, x):
        return x * getattr(self, f'{k}_s') + getattr(self, f'{k}_m')


def now_features(b, norm):
    """The state at now: twist, wrench, commanded twist, controller wrench, spring error."""
    return torch.cat([norm('h_V', b['h_V'][:, -1]), norm('h_F', b['h_F'][:, -1]), norm('V_cmd', b['V_cmd']),
                      norm('F_c', b['F_c']), norm('xi', b['xi'])], -1)


def quad_dtau(tau, mask):
    """Time from each kept sample to the previous kept one (0 for the first): quadrature weights."""
    t = torch.where(mask, tau, torch.full_like(tau, -1e9))
    prev = torch.cummax(t, 1).values
    prev = torch.cat([torch.full_like(prev[:, :1], -1e9), prev[:, :-1]], 1)
    return torch.where(mask & (prev > -1e8), tau - prev, torch.zeros_like(tau))


def history_features(b, norm):
    return torch.cat([norm('h_x', b['h_x']), norm('h_V', b['h_V']), norm('h_F', b['h_F'])], -1)


# ------------------------------------------------------------------ history encoders

class NoHistory(nn.Module):
    def __init__(self, d_out=256):
        super().__init__()
        self.net = mlp(30, d_out, d_out)

    def forward(self, b, norm):
        return self.net(now_features(b, norm))


class KernelHistory(nn.Module):
    """
    z[k, c] = sum_i phi_k(tau_i) f_c(t_i) dtau_i, a learned continuous-time convolution
    evaluated at now: the quadrature weights dtau_i make it independent of how the
    samples happen to be spaced (gaps, dropped samples).
    """
    def __init__(self, d_out=256, n_k=32, tau_max=1.0):
        super().__init__()
        self.tau_max = tau_max
        self.phi = mlp(1, 64, n_k)
        self.net = mlp(n_k * 18 + 30, d_out, d_out)

    def forward(self, b, norm):
        tau = b['h_tau']
        dtau = quad_dtau(tau, b['h_mask'])
        w = self.phi(tau[..., None] / self.tau_max) * dtau[..., None] / self.tau_max   # [B,L,K]
        z = torch.einsum('blk,blc->bkc', w, history_features(b, norm)).flatten(1)
        return self.net(torch.cat([z, now_features(b, norm)], -1))


class GRUHistory(nn.Module):
    def __init__(self, d_out=256, every=4, d_hid=128):
        super().__init__()
        self.every = every
        self.gru = nn.GRU(18 + 2, d_hid, batch_first=True)
        self.net = mlp(d_hid + 30, d_out, d_out)

    def forward(self, b, norm):
        L = b['h_tau'].shape[1]
        idx = torch.arange(L - 1, -1, -self.every, device=b['h_tau'].device).flip(0)   # keeps now
        tau, mb = b['h_tau'][:, idx], b['h_mask'][:, idx]
        dtau, m = quad_dtau(tau, mb), mb.float()
        x = torch.cat([history_features(b, norm)[:, idx] * m[..., None], dtau[..., None] * 100, m[..., None]], -1)
        _, h = self.gru(x)
        return self.net(torch.cat([h[0], now_features(b, norm)], -1))


HISTORY = dict(none=NoHistory, kernel=KernelHistory, gru=GRUHistory)


def command_features(c_target, c_K, c_D, norm):
    return torch.cat([norm('c_target', c_target), norm('logK', c_K.log()), norm('logD', c_D.log())], -1)


# ------------------------------------------------------------------ the law

def _halves(x, f):
    return torch.cat([f(x[..., LIN], 0), f(x[..., ROT], 1)], -1)


def clamp_halves(x, lims):
    def f(v, j):
        n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return v * torch.clamp(lims[j] / n, max=1.0)
    return _halves(x, f)


def deadband_halves(x, dbs):
    def f(v, j):
        n = (v.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()
        return v * F.relu(n - dbs[j]) / n
    return _halves(x, f)


def undo_deadband(Fc, dbs=DEADBAND):
    """A wrench whose deadband gives Fc (Fc's direction, |Fc| + deadband; 0 stays 0)."""
    def f(v, j):
        n = v.norm(dim=-1, keepdim=True)
        return torch.where(n > 1e-6, v * (n + dbs[j]) / n.clamp_min(1e-6), v)
    return _halves(Fc, f)


def law_rollout(b, c_target, c_K, c_D, wrench_fn, n_sub=5, clamp=PROBE_CLAMP, given_Fc=False, contact_fn=None,
                F_ext=None):
    """
    fdcc.py's admittance, feedforward off, in the frame at now (small-angle: x and the
    target as [p; rotvec], body twist ~ their rate). The command is held piecewise-linear
    between the chunk's steps (fut_dt = n_sub * DT).

    The wrench state W is the controller's (its 30 Hz filtered reading, before deadband):
    wrench_fn(k, x, Vc, W) -> W at the end of step k. The law sees deadband + clamp of W;
    the logged F (env filtered_force) is W through env.py's slower low-pass. given_Fc:
    wrench_fn returns the controller's wrench itself (the oracle with logged F_c).
    contact_fn(x, W) -> W, if given, is applied every 2 ms substep (stiff contact terms
    that a 10 ms update would make ring). F_ext [B,6]: a constant external wrench on the
    tool (cable tension, a payload error), added to what the F/T reads.
    Returns pose, env wrench, controller wrench, each [B,n,6] at the chunk's steps.
    """
    B, n, _ = c_target.shape
    M = M_DIAG.to(c_target)
    x = torch.zeros(B, 6, device=c_target.device)
    Vc = b['V_cmd']
    W = b['F_c'] if given_Fc else undo_deadband(b['F_c'])
    Fenv = b['h_F'][:, -1]
    tgt_prev = b['xi']                 # target at now, in the frame at now (x = 0)
    xs, Fs, Fcs = [], [], []
    for k in range(n):
        W_next = wrench_fn(k, x, Vc, W)
        K, D = c_K[:, k], c_D[:, k]
        for j in range(n_sub):
            s = (j + 1) / n_sub
            tgt = tgt_prev + s * (c_target[:, k] - tgt_prev)
            Wk = W + s * (W_next - W)
            if contact_fn is not None:
                Wk = contact_fn(x, Wk)
            if F_ext is not None:
                Wk = Wk + F_ext
            Fenv = Fenv + ENV_ALPHA * (Wk - Fenv)
            x = x + DT * Vc
            Fc = Wk if given_Fc else clamp_halves(deadband_halves(Wk, DEADBAND), clamp)
            Vn = (M * Vc + DT * (Fc + K * (tgt - x))) / (M + D * DT)
            Vn = clamp_halves(Vn, SPEED)
            Vc = Vc + clamp_halves(Vn - Vc, (ACCEL[0] * DT, ACCEL[1] * DT))
        tgt_prev, W = c_target[:, k], W_next
        xs.append(x)
        Fs.append(Fenv)
        Fcs.append(Fc)
    return torch.stack(xs, 1), torch.stack(Fs, 1), torch.stack(Fcs, 1)


# ------------------------------------------------------------------ forward models

class ForwardDirect(nn.Module):
    def __init__(self, history='kernel', d=128, n_fut=50, layers=3):
        super().__init__()
        self.hist = HISTORY[history](d_out=d)
        self.cmd = nn.Linear(18, d)
        self.pos = nn.Parameter(torch.randn(n_fut + 1, d) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True,
                                                                   norm_first=True), layers)
        self.head = nn.Linear(d, 12)

    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        h = self.hist(b, norm) if h is None else h
        tok = torch.cat([h[:, None], self.cmd(command_features(c_target, c_K, c_D, norm))], 1) + self.pos
        out = self.head(self.tf(tok)[:, 1:])
        y_x = norm.inv('y_x', out[..., :6])
        y_F = b['h_F'][:, -1:] + out[..., 6:] * norm.y_F_s      # change from the wrench now
        return y_x, y_F


class ForwardPhysics(nn.Module):
    def __init__(self, history='kernel', d=128, d_gru=256):
        super().__init__()
        self.hist = HISTORY[history](d_out=d)
        self.cell = nn.GRUCell(d + 6 * 6, d_gru)
        self.init = nn.Linear(d, d_gru)
        self.head = nn.Linear(d_gru, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)                           # starts as the frozen wrench

    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        h = self.hist(b, norm) if h is None else h
        g = [torch.tanh(self.init(h))]
        cf = command_features(c_target, c_K, c_D, norm)

        def wrench(k, x, Vc, W):
            inp = torch.cat([h, norm('y_x', x), norm('V_cmd', Vc), norm('h_F', W), cf[:, k]], -1)
            g[0] = self.cell(inp, g[0])
            return W + self.head(g[0]) * norm.y_F_s * 0.1
        return law_rollout(b, c_target, c_K, c_D, wrench, F_ext=getattr(self, 'F_ext', None))


class FrozenWrench(nn.Module):
    """The law with the controller's wrench held at now (baseline.py's 'frozen'), as a model."""
    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        return law_rollout(b, c_target, c_K, c_D, lambda k, x, Vc, W: W)


def oracle_wrench(b, c_target, c_K, c_D):
    """The law driven by the logged controller wrench: how good the motion can get."""
    x, _, Fc = law_rollout(b, c_target, c_K, c_D, lambda k, x, Vc, W: b['y_Fc'][:, k], given_Fc=True)
    return x, b['y_F'], Fc


def forward_loss(pred, b, norm):
    """Normalized MSE on pose and env wrench; plus the controller's wrench when predicted."""
    lx = (norm('y_x', pred[0]) - norm('y_x', b['y_x'])).pow(2).mean()
    lF = ((pred[1] - b['y_F']) / norm.y_F_s).pow(2).mean()
    parts = dict(lx=lx.item(), lF=lF.item())
    loss = lx + lF
    if len(pred) > 2:
        lFc = ((pred[2] - b['y_Fc']) / norm.y_F_s).pow(2).mean()
        loss, parts['lFc'] = loss + lFc, lFc.item()
    return loss, parts


# ------------------------------------------------------------------ primitives

class VQ(nn.Module):
    """EMA codebook with dead-code restarts from the batch."""
    def __init__(self, n, d, decay=0.99):
        super().__init__()
        self.n, self.decay = n, decay
        self.register_buffer('embed', torch.randn(n, d) * 0.1)
        self.register_buffer('count', torch.ones(n))
        self.register_buffer('esum', self.embed.clone())

    def forward(self, z):
        d = (z.pow(2).sum(1, keepdim=True) - 2 * z @ self.embed.T + self.embed.pow(2).sum(1))
        idx = d.argmin(1)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx, self.n).float()
                self.count.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                self.esum.mul_(self.decay).add_(oh.T @ z, alpha=1 - self.decay)
                self.embed.copy_(self.esum / self.count.clamp_min(1e-5)[:, None])
                dead = self.count < 1e-3 * self.count.sum() / self.n
                if dead.any():
                    pick = z[torch.randint(len(z), (int(dead.sum()),), device=z.device)]
                    self.embed[dead], self.esum[dead], self.count[dead] = pick, pick, 1.0
        commit = (z - q.detach()).pow(2).mean()
        return z + (q - z).detach(), idx, commit


class PrimitiveModel(nn.Module):
    """
    code = VQ(enc(context, outcome)); decoder(context, code) -> target path (knots,
    piecewise-linear from the target now), constant log K and damping ratio zeta,
    D = 2 zeta sqrt(M K). Gains are squashed into the probes' range.
    """
    K_RANGE = ((100., 3000.), (3., 100.))
    ZETA_RANGE = (0.7, 12.)

    def __init__(self, n_codes=64, d_code=32, d=256, n_fut=50, n_knots=10, d_ctx=128, history='kernel',
                 param='target', fut_dt=0.01):
        """
        param 'target': the knots are the held target's path. 'invlaw': the knots are the
        DESIRED pose path, and the target is the law solved for it, quasi-static in the mass,
        with the wrench now: target = x_des + (D dx_des/dt - F_c now) / K.
        """
        super().__init__()
        self.n_fut, self.n_knots, self.param, self.fut_dt = n_fut, n_knots, param, fut_dt
        self.hist = HISTORY[history](d_out=d_ctx)
        self.enc = mlp(d_ctx + n_fut * 12, d, d_code, n=3)
        self.vq = VQ(n_codes, d_code) if n_codes else None
        self.dec = mlp(d_ctx + d_code, d, n_knots * 6 + 12, n=3)
        s = torch.linspace(0, 1, n_fut + 1)[1:]                 # chunk steps in (0, 1]
        kn = torch.linspace(0, 1, n_knots + 1)[1:]
        basis = torch.clamp(1 - (s[:, None] - kn[None]).abs() * n_knots, min=0)   # hat functions
        hat0 = torch.clamp(1 - s * n_knots, min=0)               # weight of the target now
        self.register_buffer('basis', basis)
        self.register_buffer('hat0', hat0)

    def encode(self, b, norm, h):
        y = torch.cat([norm('y_x', b['y_x']), (b['y_F'] - b['h_F'][:, -1:]) / norm.y_F_s], -1).flatten(1)
        z = self.enc(torch.cat([h, y], -1))
        if self.vq is None:
            return z, None, z.new_zeros(())
        return self.vq(z)

    def decode(self, b, norm, h, z):
        out = self.dec(torch.cat([h, z], -1))
        u = torch.sigmoid(out[:, -12:-6])
        lo = torch.tensor([self.K_RANGE[0][0]] * 3 + [self.K_RANGE[1][0]] * 3, device=u.device).log()
        hi = torch.tensor([self.K_RANGE[0][1]] * 3 + [self.K_RANGE[1][1]] * 3, device=u.device).log()
        K = (lo + u * (hi - lo)).exp()
        zeta = (math.log(self.ZETA_RANGE[0]) + torch.sigmoid(out[:, -6:]) *
                math.log(self.ZETA_RANGE[1] / self.ZETA_RANGE[0])).exp()
        D = 2 * zeta * (M_DIAG.to(K) * K).sqrt()
        if self.param == 'target':
            knots = norm.inv('c_target', out[:, :self.n_knots * 6].view(-1, self.n_knots, 6))
            c_target = self.hat0[None, :, None] * b['xi'][:, None] + torch.einsum('sk,bkc->bsc', self.basis, knots)
        else:
            knots = norm.inv('y_x', out[:, :self.n_knots * 6].view(-1, self.n_knots, 6))
            x_des = torch.einsum('sk,bkc->bsc', self.basis, knots)                 # from x = 0 now
            v_des = torch.diff(x_des, dim=1, prepend=torch.zeros_like(x_des[:, :1])) / self.fut_dt
            c_target = x_des + (D[:, None] * v_des - b['F_c'][:, None]) / K[:, None]
        rep = lambda g: g[:, None].expand(-1, self.n_fut, -1)
        return c_target, rep(K), rep(D)


class LocalStiffness(nn.Module):
    """
    No cross-anchor learning: fit dF = K_env x on the window's own history (pose and env
    wrench relative to now, recency-weighted ridge least squares), then roll the law with
    W = W_now + K_env x. In-context system identification of the local contact.
    """
    def __init__(self, tau_w=0.3, ridge=1.0, k_max=(2e5, 2e2)):
        super().__init__()
        self.tau_w, self.ridge, self.k_max = tau_w, ridge, k_max

    def fit(self, b, norm):
        m = b['h_mask'].float() * torch.exp(b['h_tau'] / self.tau_w)               # [B,L]
        X = b['h_x'] / norm.y_x_s                                                    # scaled pose
        Y = b['h_F'] - b['h_F'][:, -1:]
        XtX = torch.einsum('bl,bli,blj->bij', m, X, X)
        XtY = torch.einsum('bl,bli,blj->bij', m, X, Y)
        reg = self.ridge * m.sum(1)[:, None, None] * 1e-2 * torch.eye(6, device=X.device)
        Kt = torch.linalg.solve(XtX + reg, XtY) / norm.y_x_s[None, :, None]         # F = x @ Kt
        lim = torch.tensor([self.k_max[0]] * 3 + [self.k_max[1]] * 3, device=X.device)
        return Kt.clamp(-lim[:, None], lim[:, None])

    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        Kt = self.fit(b, norm)
        W0 = undo_deadband(b['F_c'])
        return law_rollout(b, c_target, c_K, c_D, lambda k, x, Vc, W: W0 + torch.einsum('bi,bij->bj', x, Kt))


class NormalWall(nn.Module):
    """
    No learning: a unilateral wall along the current contact normal n (the direction of the
    force now, when |F| > f_min), stiffness k_wall; free across it and in rotation. The
    normal force can fall to zero (contact lost) but not below.
    """
    def __init__(self, k_wall=2e4, f_min=3.0):
        super().__init__()
        self.k_wall, self.f_min = k_wall, f_min

    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        W0 = undo_deadband(b['F_c'])
        F0 = W0[:, :3]
        f0 = F0.norm(dim=-1, keepdim=True)
        n = F0 / f0.clamp_min(1e-6)
        on = (f0 > self.f_min).float()
        tang0 = F0 - (F0 * n).sum(-1, keepdim=True) * n

        def contact(x, W):
            fn = torch.relu(f0 - self.k_wall * (x[:, :3] * n).sum(-1, keepdim=True))   # pushing into n^- raises it
            lin = on * (tang0 + fn * n) + (1 - on) * W[:, :3]
            return torch.cat([lin, W[:, 3:]], -1)
        return law_rollout(b, c_target, c_K, c_D, lambda k, x, Vc, W: W, contact_fn=contact,
                           F_ext=getattr(self, 'F_ext', None))


class ForwardPhysicsWall(ForwardPhysics):  # noqa: E302
    """
    NormalWall as the base, plus ForwardPhysics's learned wrench change, gated on contact
    (sigmoid of |F| - f_on): free space stays free. The learned-only models put wrench into
    free-space windows they had not seen.
    """
    def __init__(self, history='none', k_wall=2000., f_min=6., f_on=3.0, **kw):
        super().__init__(history=history, **kw)   # d, d_gru: widths
        self.wall = NormalWall(k_wall, f_min)
        self.f_on = f_on

    def forward(self, b, norm, c_target, c_K, c_D, h=None):
        h = self.hist(b, norm) if h is None else h
        g = [torch.tanh(self.init(h))]
        cf = command_features(c_target, c_K, c_D, norm)
        W0 = undo_deadband(b['F_c'])
        F0 = W0[:, :3]
        f0 = F0.norm(dim=-1, keepdim=True)
        n = F0 / f0.clamp_min(1e-6)
        on = (f0 > self.wall.f_min).float()
        tang0 = F0 - (F0 * n).sum(-1, keepdim=True) * n
        res = [torch.zeros_like(W0)]                     # the learned part, accumulated

        def wrench(k, x, Vc, W):
            inp = torch.cat([h, norm('y_x', x), norm('V_cmd', Vc), norm('h_F', W), cf[:, k]], -1)
            g[0] = self.cell(inp, g[0])
            gate = torch.sigmoid((W[:, :3].norm(dim=-1, keepdim=True) - self.f_on) / 0.5)
            res[0] = res[0] + gate * self.head(g[0]) * norm.y_F_s * 0.1
            return W

        def contact(x, W):
            fn = torch.relu(f0 - self.wall.k_wall * (x[:, :3] * n).sum(-1, keepdim=True))
            lin = on * (tang0 + fn * n) + (1 - on) * W0[:, :3]
            return torch.cat([lin, W0[:, 3:]], -1) + res[0]
        return law_rollout(b, c_target, c_K, c_D, wrench, contact_fn=contact, F_ext=getattr(self, 'F_ext', None))
