"""
Export what online DAgger training (agent/pretrain/train_dagger.py) needs besides the robot logs, from a trained
insert intent classifier, to copy to the robot computer once:

    python scripts/export_dagger_bundle.py --base ../ckpts/intent-seated-kernel-h1 --out ../data/dagger-bundle-kernel-h1

Contents: agent/pretrain/dagger_data.py's bundle (the base run's demo dataset with 128 px images, its soft targets
and their kernel settings, the vocabulary, the labeller and kernel_targets.py, the base checkpoint).
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from agent.pretrain.dagger_data import export_bundle     # noqa: E402

HOME = pathlib.Path.home()

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--base', required=True, help='checkpoint dir (run.json, ckpt_best.pth) trained with --loss soft_frame')
    ap.add_argument('--out', required=True)
    ap.add_argument('--labeller', default=str(HOME / 'analysis/primitive-axes/intents_lib_taps.py'))
    ap.add_argument('--kernel_targets', default=str(HOME / 'analysis/intent-similarity/kernel_targets.py'))
    a = ap.parse_args()
    out = export_bundle(a.base, a.out, a.labeller, a.kernel_targets)
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'{out}: {size / 1e6:.0f} MB')
