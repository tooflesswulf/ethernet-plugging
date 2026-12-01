"""
Train / evaluate a forward model on a cached split (agent/primitives/cache.py).

    python -m agent.primitives.train_forward --model physics --history kernel --name fwd_phys_kernel

--model frozen / oracle only evaluate (the law with the wrench frozen at now / logged).
Writes ~/ckpts/primitives/<name>/{model.pt, metrics.json, log.txt}.

Metric (as baseline.py): RMS error / RMS persistence error ("nothing changes": pose 0,
wrench = now) at the chunk end and averaged over the chunk, for position, rotation,
force and torque, on the val sessions' contact and free windows separately.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from agent.primitives.cache import load_cache
from agent.primitives.models import (ForwardDirect, ForwardPhysics, ForwardPhysicsWall, FrozenWrench, Norm,
                                     NormalWall, forward_loss, oracle_wrench)

MODELS = dict(direct=ForwardDirect, physics=ForwardPhysics, physwall=ForwardPhysicsWall)

OUT = Path('~/ckpts/primitives').expanduser()
LIN, ROT = slice(0, 3), slice(3, 6)


def batch(data, idx, hist_keep=1.0):
    b = {k: v[idx] for k, v in data.items()}
    if hist_keep < 1:
        keep = torch.rand_like(b['h_tau']) < hist_keep
        keep[:, -1] = True
        b['h_mask'] = b['h_mask'] & keep
    return b


def batches(data, bs, shuffle=False, hist_keep=1.0):
    n = len(data['seg'])
    order = torch.randperm(n, device=data['seg'].device) if shuffle else torch.arange(n, device=data['seg'].device)
    for i in range(0, n, bs):
        yield batch(data, order[i:i + bs], hist_keep)


def cmd(b):
    return b['c_target'], b['c_K'], b['c_D']


@torch.no_grad()
def evaluate(predict, data, bs=1024):
    """predict(b) -> (y_x, y_F). Returns the ratio table and the raw squared errors."""
    acc = {}
    for b in batches(data, bs):
        y_x, y_F = predict(b)[:2]
        F0 = b['h_F'][:, -1:]
        e = dict(x=y_x - b['y_x'], F=y_F - b['y_F'], px=-b['y_x'], pF=F0 - b['y_F'])
        for k, v in e.items():
            sq = torch.stack([v[..., LIN].pow(2).sum(-1), v[..., ROT].pow(2).sum(-1)], -1)    # [B,n,2]
            acc.setdefault(k, []).append(sq)
        acc.setdefault('contact', []).append(b['contact'])
    sq = {k: torch.cat(v) for k, v in acc.items()}
    out = {}
    for cname, m in (('contact', sq['contact']), ('free', ~sq['contact'])):
        for when, sl in (('end', slice(-1, None)), ('mean', slice(None))):
            r = lambda k: sq[k][m][:, sl].mean((0, 1)).sqrt()
            px, pF = r('x') / r('px'), r('F') / r('pF')
            out[f'{cname}/{when}'] = dict(pos=px[0].item(), rot=px[1].item(), F=pF[0].item(), tau=pF[1].item(),
                                          pos_mm=1e3 * r('x')[0].item(), rot_mrad=1e3 * r('x')[1].item(),
                                          F_N=r('F')[0].item(), tau_Nm=r('F')[1].item(),
                                          persist_pos_mm=1e3 * r('px')[0].item(), persist_F_N=r('pF')[0].item())
        out[f'{cname}/n'] = int(m.sum())
    return out


def fmt(metrics):
    rows = []
    for c in ('contact', 'free'):
        for w in ('end', 'mean'):
            d = metrics[f'{c}/{w}']
            rows.append(f'{c:7s} {w:4s} pos {d["pos"]:.3f} rot {d["rot"]:.3f} F {d["F"]:.3f} tau {d["tau"]:.3f}')
    return '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='~/ckpts/primitives/cache_A.pt')
    ap.add_argument('--model', default='physics', choices=['direct', 'physics', 'physwall', 'frozen', 'oracle', 'wall'])
    ap.add_argument('--history', default='kernel', choices=['none', 'kernel', 'gru'])
    ap.add_argument('--name', default=None)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--hist_keep', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--d', type=int, default=None, help='width: context (physics) / model (direct); default 128')
    ap.add_argument('--d_gru', type=int, default=None, help='physics models: wrench GRU width; default 256')
    ap.add_argument('--layers', type=int, default=None, help='direct: transformer layers; default 3')
    ap.add_argument('--train_anchors', type=int, default=0,
                    help='train on this many of the training sessions (random, by --seed); 0 = all')
    ap.add_argument('--eval_only', action='store_true', help='re-score <name>/model.pt, keep its training history')
    a = ap.parse_args()
    name = a.name or f'fwd_{a.model}_{a.history}'
    if a.eval_only:
        return rescore(name)
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'log.txt', 'w')
    say = lambda s: (print(s, flush=True), log.write(s + '\n'), log.flush())
    torch.manual_seed(a.seed)

    d = load_cache(a.cache)
    tr, va = d['train'], d['val']
    norm = Norm(tr).cuda()
    if a.train_anchors:
        tr = subset_anchors(tr, a.train_anchors, a.seed)
    say(f'{name}: train {len(tr["seg"])} val {len(va["seg"])} ({d["val_sessions"]})  {vars(a)}')

    if a.model in ('frozen', 'oracle', 'wall'):
        f = NormalWall(2000., 6.) if a.model == 'wall' else FrozenWrench()
        pred = (lambda b: oracle_wrench(b, *cmd(b))) if a.model == 'oracle' else (lambda b: f(b, norm, *cmd(b)))
        m = evaluate(pred, va)
        say(fmt(m))
        json.dump(dict(args=vars(a), val=m), open(out / 'metrics.json', 'w'), indent=1)
        return

    model = MODELS[a.model](history=a.history, **size_kw(a)).cuda()
    say(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(tr['seg']) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    best, hist = None, []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for b in batches(tr, a.bs, shuffle=True, hist_keep=a.hist_keep):
            loss, parts = forward_loss(model(b, norm, *cmd(b)), b, norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        model.eval()
        with torch.no_grad():
            vl = sum(forward_loss(model(b, norm, *cmd(b)), b, norm)[0].item() for b in batches(va, 1024))
            vl /= (len(va['seg']) + 1023) // 1024
        hist.append(dict(epoch=ep, train=tot / n, val=vl))
        say(f'ep {ep:3d} train {tot / n:.4f} val {vl:.4f}  {time.time() - t0:.0f}s')
        if best is None or vl < best:
            best = vl
            torch.save(dict(model=model.state_dict(), norm=norm.state_dict(), args=vars(a)), out / 'model.pt')
    model.load_state_dict(torch.load(out / 'model.pt')['model'])
    model.eval()
    m = evaluate(lambda b: model(b, norm, *cmd(b)), va)
    say('best checkpoint (val loss %.4f):\n' % best + fmt(m))
    json.dump(dict(args=vars(a), val=m, history=hist, best_val=best), open(out / 'metrics.json', 'w'), indent=1)


def size_kw(a):
    """The width arguments that were given (older runs have none)."""
    kw = {k: getattr(a, k, None) for k in ('d', 'd_gru', 'layers')}
    if a.model == 'direct':
        kw.pop('d_gru')
    else:
        kw.pop('layers')
    return {k: v for k, v in kw.items() if v is not None}


def subset_anchors(tr, n, seed):
    """Keep the windows of n random training sessions (cache 'seg' indexes load_probe()'s order)."""
    from agent.primitives.probe_data import load_probe
    sess = [(s['episode'], s['session']) for s in load_probe()]
    ids = {k: i for i, k in enumerate(sorted(set(sess)))}
    seg_sess = torch.tensor([ids[sess[k]] for k in tr['seg'].tolist()], device=tr['seg'].device)
    keys = sorted(set(seg_sess.tolist()))
    g = torch.Generator().manual_seed(seed)
    keep = torch.tensor([keys[i] for i in torch.randperm(len(keys), generator=g)[:n].tolist()], device=seg_sess.device)
    m = torch.isin(seg_sess, keep)
    return {k: v[m] for k, v in tr.items()}


def rescore(name):
    out = OUT / name
    ck = torch.load(out / 'model.pt', weights_only=False) if (out / 'model.pt').exists() else None
    old = json.load(open(out / 'metrics.json')) if (out / 'metrics.json').exists() else dict(args=ck['args'])
    a = old['args']
    d = load_cache(a['cache'])
    if ck is None:
        norm = Norm(d['train']).cuda()
        f = NormalWall(2000., 6.) if a['model'] == 'wall' else FrozenWrench()
        pred = (lambda b: oracle_wrench(b, *cmd(b))) if a['model'] == 'oracle' else (lambda b: f(b, norm, *cmd(b)))
    else:
        model = MODELS[a['model']](history=a['history'], **size_kw(argparse.Namespace(**a))).cuda()
        model.load_state_dict(ck['model'])
        model.eval()
        norm = Norm().cuda()
        norm.load_state_dict(ck['norm'])
        pred = lambda b: model(b, norm, *cmd(b))
    old['val'] = evaluate(pred, d['val'])
    json.dump(old, open(out / 'metrics.json', 'w'), indent=1)
    print(name + '\n' + fmt(old['val']))


if __name__ == '__main__':
    main()
