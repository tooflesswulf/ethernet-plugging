"""
Train the primitive model (VQ code -> target path, K, zeta) through a frozen forward model.

    python -m agent.primitives.train_decoder --fwd A_fwd_physics_kernel --name A_dec_stab

Loss = w_rec   * reconstruction of the logged command (target path, log K, log D)
     + w_con   * forward(decoded command) vs the actual outcome (pose, env and controller wrench)
     + w_stab  * geometry stability: the wrench change when the command is shifted by a
                 constant delta ~ N(0, sigma_geo) (relative to the environment that is the
                 environment being off by -delta), normalized by the wrench scale
     + w_floor * relu(log K_floor - log K)^2: enough stiffness to move against cable
                 tension and gravity
     + 0.25 * VQ commitment.

Evaluated on the val sessions: outcome error of decoded commands through the forward
model (as a fraction of persistence; the logged command through the same model is the
floor), code usage, wrench sensitivity to a geometry error, and the gains, including
stiffness along vs across the contact normal in contact.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from agent.primitives.cache import load_cache
from agent.primitives.models import ForwardDirect, ForwardPhysics, Norm, NormalWall, PrimitiveModel, forward_loss
from agent.primitives.train_forward import OUT, batches, cmd, evaluate, fmt

K_FLOOR = torch.tensor([300.] * 3 + [10.] * 3)        # fdcc.toml stiffness: what teleop moves with


def load_forward(name):
    ck = torch.load(OUT / name / 'model.pt', weights_only=False)
    a = ck['args']
    from agent.primitives.train_forward import MODELS, size_kw
    model = MODELS[a['model']](history=a['history'], **size_kw(argparse.Namespace(**a))).cuda()
    model.load_state_dict(ck['model'])
    norm = Norm().cuda()
    norm.load_state_dict(ck['norm'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, norm


def geo_delta(B, sigma, device):
    s = torch.tensor([sigma[0]] * 3 + [sigma[1]] * 3, device=device)
    return torch.randn(B, 1, 6, device=device) * s


def dist_wrench(B, sigma, device):
    s = torch.tensor([sigma[0]] * 3 + [sigma[1]] * 3, device=device)
    return torch.randn(B, 6, device=device) * s


def losses(prim, fwd, norm, b, a, train=True):
    h = prim.hist(b, norm)
    z, idx, commit = prim.encode(b, norm, h)
    c_target, c_K, c_D = prim.decode(b, norm, h, z)
    out = dict(commit=commit)
    out['rec'] = ((norm('c_target', c_target) - norm('c_target', b['c_target'])).pow(2).mean()
                  + (norm('logK', c_K.log()) - norm('logK', b['c_K'].log())).pow(2).mean()
                  + (norm('logD', c_D.log()) - norm('logD', b['c_D'].log())).pow(2).mean())
    hf = fwd.hist(b, norm) if hasattr(fwd, 'hist') else None   # the forward model's own context
    pred = fwd(b, norm, c_target, c_K, c_D, h=hf) if (a.w_con or a.w_stab or not train) else None
    if pred is not None:
        out['con'] = forward_loss(pred, b, norm)[0]
    if a.w_stab or not train:
        d = geo_delta(len(c_target), a.sigma_geo, c_target.device)
        pert = fwd(b, norm, c_target + d, c_K, c_D, h=hf)
        dF = (pert[1] - pred[1]) / norm.y_F_s
        if len(pert) > 2:
            dF = torch.cat([dF, (pert[2] - pred[2]) / norm.y_F_s], -1)
        out['stab'] = dF.pow(2).mean()
    if a.w_dist or not train:
        fwd.F_ext = dist_wrench(len(c_target), a.sigma_dist, c_target.device)
        pd = fwd(b, norm, c_target, c_K, c_D, h=hf)
        fwd.F_ext = None
        out['dist'] = ((pd[0] - pred[0]) / norm.y_x_s).pow(2).mean()
    out['floor'] = torch.relu(K_FLOOR.to(c_K).log() - c_K[:, 0].log()).pow(2).mean()
    total = (a.w_rec * out['rec'] + a.w_con * out.get('con', 0) + a.w_stab * out.get('stab', 0)
             + a.w_dist * out.get('dist', 0) + a.w_floor * out['floor'] + 0.25 * commit)
    return total, out, (c_target, c_K, c_D, idx, pred)


@torch.no_grad()
def analyse(prim, fwd, norm, data, a, bs=1024):
    """Everything for the report, on one split."""
    prim.eval()
    idxs, Ks, Kl, sens_dec, sens_log, contact, n_hat, moves = [], [], [], [], [], [], [], []
    drift_dec, drift_log = [], []
    for b in batches(data, bs):
        _, _, (c_target, c_K, c_D, idx, pred) = losses(prim, fwd, norm, b, a, train=False)
        hf = fwd.hist(b, norm) if hasattr(fwd, 'hist') else None
        d = geo_delta(len(c_target), a.sigma_geo, c_target.device)
        for cmd_, store in (((c_target, c_K, c_D), sens_dec), ((b['c_target'], b['c_K'], b['c_D']), sens_log)):
            p0 = fwd(b, norm, *cmd_, h=hf)
            p1 = fwd(b, norm, cmd_[0] + d, cmd_[1], cmd_[2], h=hf)
            store.append((p1[1][:, -1, :3] - p0[1][:, -1, :3]).norm(dim=-1) / d[:, 0, :3].norm(dim=-1) / 1e3)
        fd = dist_wrench(len(c_target), a.sigma_dist, c_target.device)
        for cmd_, store in (((c_target, c_K, c_D), drift_dec), ((b['c_target'], b['c_K'], b['c_D']), drift_log)):
            p0 = fwd(b, norm, *cmd_, h=hf)
            fwd.F_ext = fd
            p1 = fwd(b, norm, *cmd_, h=hf)
            fwd.F_ext = None
            store.append(1e3 * (p1[0][:, -1, :3] - p0[0][:, -1, :3]).norm(dim=-1) / fd[:, :3].norm(dim=-1))
        idxs.append(idx if idx is not None else torch.zeros(len(c_K), dtype=torch.long, device=c_K.device))
        Ks.append(c_K[:, 0])
        Kl.append(b['c_K'][:, 0])
        contact.append(b['contact'])
        F0 = b['h_F'][:, -1, :3]
        n_hat.append(F0 / F0.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        moves.append(c_target[:, -1, :3] - b['xi'][:, :3])
    cat = lambda v: torch.cat(v)
    idx, K, Kl, contact, n_hat, moves = map(cat, (idxs, Ks, Kl, contact, n_hat, moves))
    sens_dec, sens_log = cat(sens_dec), cat(sens_log)
    drift_dec, drift_log = cat(drift_dec), cat(drift_log)

    def aniso(Kv):
        """Stiffness along the contact normal and across it (mean of the other two), contact windows."""
        Kn = (Kv[:, :3] * n_hat.pow(2)).sum(-1)
        Kt = (Kv[:, :3].sum(-1) - Kn) / 2
        m = contact
        return dict(K_normal_med=Kn[m].median().item(), K_tangent_med=Kt[m].median().item(),
                    ratio_t_over_n_med=(Kt[m] / Kn[m]).median().item())

    counts = torch.bincount(idx, minlength=prim.vq.n if prim.vq is not None else 1).float()
    p = counts / counts.sum()
    codes = []
    for c in [c for c in counts.argsort(descending=True)[:12].tolist() if counts[c] > 0]:
        m = idx == c
        codes.append(dict(code=c, frac=p[c].item(), contact=contact[m].float().mean().item(),
                          K_lin_med=K[m][:, :3].median(0).values.tolist(), K_rot_med=K[m][:, 3:].median(0).values.tolist(),
                          move_mm_med=(1e3 * moves[m].norm(dim=-1)).median().item(),
                          move_dir_mean=torch.nn.functional.normalize(moves[m].mean(0), dim=0).tolist()))
    return dict(perplexity=(-(p[p > 0] * p[p > 0].log()).sum()).exp().item(), used=int((counts > 0).sum()),
                geo_sensitivity_N_per_mm=dict(decoded_contact=sens_dec[contact].median().item(),
                                              logged_contact=sens_log[contact].median().item(),
                                              decoded_free=sens_dec[~contact].median().item(),
                                              logged_free=sens_log[~contact].median().item()),
                disturbance_drift_mm_per_N=dict(decoded_contact=drift_dec[contact].median().item(),
                                                 logged_contact=drift_log[contact].median().item(),
                                                 decoded_free=drift_dec[~contact].median().item(),
                                                 logged_free=drift_log[~contact].median().item()),
                K_median=dict(decoded=K.median(0).values.tolist(), logged=Kl.median(0).values.tolist()),
                frac_below_floor=dict(decoded=(K < K_FLOOR.to(K)).float().mean(0).tolist(),
                                      logged=(Kl < K_FLOOR.to(K)).float().mean(0).tolist()),
                anisotropy=dict(decoded=aniso(K), logged=aniso(Kl)), top_codes=codes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fwd', required=True, help='forward model run name under ~/ckpts/primitives, '
                                                 'or "wall" (models.NormalWall, k 2000 N/m, no learning)')
    ap.add_argument('--cache', default=None, help='with --fwd wall: the split (default cache_A)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--n_codes', type=int, default=64, help='0 = no quantization')
    ap.add_argument('--w_rec', type=float, default=0.1)
    ap.add_argument('--w_con', type=float, default=1.0)
    ap.add_argument('--w_stab', type=float, default=0.0)
    ap.add_argument('--w_floor', type=float, default=0.0)
    ap.add_argument('--sigma_geo', type=float, nargs=2, default=[0.002, 0.02], help='[m, rad]')
    ap.add_argument('--w_dist', type=float, default=0.0,
                    help='disturbance stability: pose drift under a constant external wrench ~ N(0, sigma_dist)')
    ap.add_argument('--sigma_dist', type=float, nargs=2, default=[3.0, 0.3], help='[N, Nm]')
    ap.add_argument('--param', default='target', choices=['target', 'invlaw'])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--hist_keep', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'log.txt', 'w')
    say = lambda s: (print(s, flush=True), log.write(s + '\n'), log.flush())
    torch.manual_seed(a.seed)

    if a.fwd == 'wall':
        cache = a.cache or '~/ckpts/primitives/cache_A.pt'
        d = load_cache(cache)
        fwd, norm = NormalWall(k_wall=2000., f_min=6.), Norm(d['train']).cuda()
    else:
        fwd, norm = load_forward(a.fwd)
        cache = json.load(open(OUT / a.fwd / 'metrics.json'))['args']['cache']
        d = load_cache(cache)
    tr, va = d['train'], d['val']
    prim = PrimitiveModel(n_codes=a.n_codes, param=a.param).cuda()
    say(f'{a.name}: fwd {a.fwd} ({cache}), {vars(a)}')
    opt = torch.optim.AdamW(prim.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr['seg']) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    t0, best = time.time(), None
    for ep in range(a.epochs):
        prim.train()
        acc = {}
        for b in batches(tr, a.bs, shuffle=True, hist_keep=a.hist_keep):
            loss, parts, _ = losses(prim, fwd, norm, b, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prim.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                acc.setdefault(k, []).append(float(v))
        prim.eval()
        with torch.no_grad():
            vacc = {}
            for b in batches(va, 1024):
                loss, parts, _ = losses(prim, fwd, norm, b, a, train=False)
                vacc.setdefault('total', []).append(loss.item())
                for k, v in parts.items():
                    vacc.setdefault(k, []).append(float(v))
        tm = {k: sum(v) / len(v) for k, v in acc.items()}
        vm = {k: sum(v) / len(v) for k, v in vacc.items()}
        say(f'ep {ep:3d} ' + ' '.join(f'{k} {v:.4f}' for k, v in tm.items()) + '  | val ' +
            ' '.join(f'{k} {v:.4f}' for k, v in vm.items()) + f'  {time.time() - t0:.0f}s')
        if best is None or vm['total'] < best:
            best = vm['total']
            torch.save(dict(model=prim.state_dict(), args=vars(a)), out / 'model.pt')
    prim.load_state_dict(torch.load(out / 'model.pt')['model'])
    prim.eval()

    def decoded(b):
        h = prim.hist(b, norm)
        z, _, _ = prim.encode(b, norm, h)
        return fwd(b, norm, *prim.decode(b, norm, h, z))
    m_dec = evaluate(decoded, va)
    m_log = evaluate(lambda b: fwd(b, norm, *cmd(b)), va)
    an = analyse(prim, fwd, norm, va, a)
    say('decoded command through the forward model:\n' + fmt(m_dec))
    say('logged command through the forward model:\n' + fmt(m_log))
    say(json.dumps(an, indent=1))
    json.dump(dict(args=vars(a), decoded=m_dec, logged=m_log, analysis=an, best_val=best),
              open(out / 'metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
