"""
Stack every ProbeWindows sample into tensors once (train / val split by session), so
training runs from GPU memory. History augmentation (hist_keep) is then done on the GPU.

    python -m agent.primitives.cache --out ~/ckpts/primitives/cache_A.pt --val episode000003:1 episode000004:1
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agent.primitives.probe_data import load_probe
from agent.primitives.probe_dataset import ProbeWindows


def stack(ds, workers=16):
    out = {}
    for b in DataLoader(ds, batch_size=512, shuffle=False, num_workers=workers):
        for k, v in b.items():
            out.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in out.items()}


def load_cache(path, device='cuda'):
    d = torch.load(Path(path).expanduser(), weights_only=False)
    for split in ('train', 'val'):
        d[split] = {k: v.to(device) for k, v in d[split].items()}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='~/excitation-probe')
    ap.add_argument('--out', default='~/ckpts/primitives/cache_s0.pt')
    ap.add_argument('--val_sessions', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride_s', type=float, default=0.02)
    ap.add_argument('--val', nargs='*', default=None,
                    help='held-out sessions as episode:session, e.g. episode000003:1 (default: random)')
    a = ap.parse_args()
    segs = load_probe(a.root)
    val = None if a.val is None else [(e, int(si)) for e, si in (v.split(':') for v in a.val)]
    tr, va = ProbeWindows.split(segs, val_sessions=a.val_sessions, seed=a.seed, val=val, stride_s=a.stride_s)
    val_sessions = sorted({(segs[k]['episode'], segs[k]['session']) for k in va.seg_ids})
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(train=stack(tr), val=stack(va), val_sessions=val_sessions, args=vars(a)), out)
    print(f'{out}: train {len(tr)}, val {len(va)}, val sessions {val_sessions}')


if __name__ == '__main__':
    main()
