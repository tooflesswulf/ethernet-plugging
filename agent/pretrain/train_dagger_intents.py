"""
Retrain (or fine-tune) an insert intent classifier on the demos plus DAgger episodes recorded with
agent/eval/dagger_intents.py --dagger override, offline (train_dagger.py does the same online, on the robot).

    python agent/pretrain/train_dagger_intents.py --bundle ../data/dagger-bundle-kernel-h1 \\
        --dagger ../data/dagger-intents/kernel-h1 --name intent-seated-kernel-h1-dag1
    # a full-insert classifier (insert ends on the network) from a bundle of one, e.g. on the seated vocabulary
    python agent/pretrain/train_dagger_intents.py --bundle ../data/dagger-bundle-v2v3-full-kernel \\
        --dagger ../data/dagger-intents/kernel-h1 --end network --name intent-dag-full-kernel

The bundle (scripts/export_dagger_bundle.py) gives the demos, the base run's training arguments and the labeller;
see agent/pretrain/dagger_data.py for the episode records (written into each episode as dagger_record/), the
window and the labels. This run: every record of the --dagger dirs, every --hold_every-th held out with the base
run's held-out demos, the others repeated --repeat more times; trained from scratch with the base run's arguments,
or fine-tuned from --init_ckpt; then the done / false-claim check of dagger_data.done_check on the held-out
episodes, for the new model and the bundle's base.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from agent.pretrain import dagger_data, train_intent     # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--dagger', action='append', required=True, help='dagger_intents.py --log_dir; repeat for several')
    ap.add_argument('--name', required=True, help='run name (checkpoints in --ckpt_dir/<name>)')
    ap.add_argument('--ckpt_dir', default='../ckpts')
    ap.add_argument('--repeat', type=int, default=3, help='extra copies of each training record')
    ap.add_argument('--hold_every', type=int, default=5, help='every n-th record is held out')
    ap.add_argument('--seated_steps', type=int, default=16)
    ap.add_argument('--end', choices=['seat', 'network'], default='seat',
                    help="where a DAgger episode's window ends: the seat (seated classifiers) or the network (full insert)")
    ap.add_argument('--init_ckpt', default=None, help='fine-tune this checkpoint instead of training from scratch')
    ap.add_argument('--epochs', type=int, default=None, help="default: the base run's")
    ap.add_argument('--build_only', action='store_true')
    a = ap.parse_args()

    bundle = dagger_data.Bundle(a.bundle)
    records = []
    for d in a.dagger:
        for ep in sorted(p for p in pathlib.Path(d).iterdir() if p.name.startswith('episode')):
            r = dagger_data.make_record(ep, bundle, a.seated_steps, end=a.end)
            if r is not None:
                records.append(r)
    assert records, 'no DAgger records'
    held = [r for i, r in enumerate(records) if i % a.hold_every == a.hold_every - 1]
    data = pathlib.Path('../data') / f'{a.name}_dataset'
    soft, val = dagger_data.build_dataset(bundle, records, data, a.repeat, held)
    print(f'{data}: {len(records)} records ({len(held)} held out: {[r.parent.name for r in held]}); held-out episodes {val}')
    if a.build_only:
        return
    argv = dagger_data.train_argv(bundle, data, soft, val, a.name, a.ckpt_dir, a.init_ckpt, a.epochs)
    print('train_intent.py ' + ' '.join(argv))
    args = train_intent.parse_args(argv)
    import torch
    torch.manual_seed(args.seed)
    train_intent.train(args)
    ck = pathlib.Path(a.ckpt_dir) / a.name / 'ckpt_best.pth'
    out = {'base': dagger_data.done_check(bundle.base_ckpt, data, val), a.name: dagger_data.done_check(ck, data, val)}
    json.dump(out, open(pathlib.Path(a.ckpt_dir) / a.name / 'done_check.json', 'w'), indent=1)
    for name, m in out.items():
        for g, v in m.items():
            print(f'{name:32s} {g:6s} ' + ', '.join(f'{k} {x:.3f}' for k, x in v.items()))


if __name__ == '__main__':
    main()
