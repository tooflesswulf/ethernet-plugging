"""
One DAgger round for the insert intent classifier, run between dagger_intents.py episodes on the robot computer:

    while true; do
      python agent/eval/dagger_intents.py
      python agent/eval/dagger_intents.py
      python agent/eval/dagger_intents.py
      python agent/pretrain/train_dagger.py
    done

dagger_intents.py runs <log_dir>/model/current.pth when it exists; this script trains the next model and points
current.pth at it. Defaults match dagger_intents.py's --log_dir; the bundle (scripts/export_dagger_bundle.py, copied
over once) gives the demos, the base run's arguments, the labeller and the base checkpoint.

    record   every episode of --watch not yet recorded: dagger_data.make_record (the insert window cut at the seat,
             the operator's labels and kernel targets, 128 px frames) into <episode>/dagger_record/. Episodes with no
             accepted seated claim are skipped. No new records: nothing to do, exit.
    train    fine-tune the current model (or the bundle's base, first round; --from_scratch: the base run's arguments
             from scratch) for --epochs on the demos + every record so far, the training records repeated --repeat
             more times; every --hold_every-th record is held out, with the base run's held-out demos.
    check    the base, the previous current and the new model on the held-out episodes (dagger_data.done_check: done
             at the confirmed seat, frames that would claim, label cross-entropy; demos and DAgger separately).
             Logged and printed, with a warning if the new model is worse beyond --tol_seat / --tol_false; it does
             not stop the swap.
    swap     current.pth -> rounds/round<N>/ckpt_best.pth (a relative symlink, replaced atomically).

<watch>/model/: current.pth, rounds/round<N>/ (checkpoints, run.json, train.log, check.json), data/ (the last
training set), history.json (one entry per round: records, held out, init, checkpoint, check, warnings).
"""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from agent.pretrain import dagger_data, train_intent     # noqa: E402


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()

    def isatty(self):
        return False


def worse(prev, new, tol_seat, tol_false):
    """Why the new model is worse than prev on the check, or None."""
    why = []
    for g, n in new.items():
        o = prev.get(g)
        if o is None:
            continue
        if n['done_seat'] < o['done_seat'] - tol_seat:
            why.append(f"{g}: done at the seat {o['done_seat']:.2f} -> {n['done_seat']:.2f}")
        for k in ('false_step0', 'false_blend'):
            if n[k] > o[k] + tol_false:
                why.append(f'{g}: {k} {o[k]:.3f} -> {n[k]:.3f}')
    return '; '.join(why) or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--watch', default='../dataset/dagger-intents/kernel-h1', help="dagger_intents.py's --log_dir")
    ap.add_argument('--bundle', default='../dataset/dagger-bundle-kernel-h1', help='scripts/export_dagger_bundle.py output')
    ap.add_argument('--epochs', type=int, default=15, help='fine-tuning epochs per round')
    ap.add_argument('--from_scratch', action='store_true', help="train from scratch with the base run's epochs instead")
    ap.add_argument('--repeat', type=int, default=3, help='extra copies of each training record')
    ap.add_argument('--hold_every', type=int, default=5, help='every n-th record is held out for the check')
    ap.add_argument('--seated_steps', type=int, default=16)
    ap.add_argument('--tol_seat', type=float, default=0.1, help='warn if done at the seat drops more than this')
    ap.add_argument('--tol_false', type=float, default=0.02, help='warn if the share of claiming frames rises more')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    watch = pathlib.Path(a.watch).resolve()
    model = watch / 'model'
    (model / 'rounds').mkdir(parents=True, exist_ok=True)
    hist_path = model / 'history.json'
    history = json.load(open(hist_path)) if hist_path.exists() else []
    seen = set(history[-1]['records']) if history else set()
    bundle = dagger_data.Bundle(a.bundle)

    records = []
    for ep in sorted(p for p in watch.iterdir() if p.name.startswith('episode')):
        r = dagger_data.make_record(ep, bundle, a.seated_steps)
        if r is not None:
            records.append(r)
    new = [r for r in records if str(r) not in seen]
    if not new:
        print(f'no new DAgger records in {watch}: nothing to train')
        return

    rnd = len(history) + 1
    out = model / 'rounds' / f'round{rnd}'
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'train.log', 'w')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)

    current = model / 'current.pth'
    prev = current.resolve() if current.exists() else bundle.base_ckpt
    init = None if a.from_scratch else prev
    held = [r for i, r in enumerate(records) if i % a.hold_every == a.hold_every - 1]
    print(f'round {rnd}: {len(records)} records ({len(new)} new: {[r.parent.name for r in new]}), held out '
          f'{[r.parent.name for r in held]}; ' + (f'fine-tuning {init}' if init else 'from scratch'))
    soft, val = dagger_data.build_dataset(bundle, records, model / 'data', a.repeat, held)
    argv = dagger_data.train_argv(bundle, model / 'data', soft, val, out.name, model / 'rounds', init_ckpt=init,
                                  epochs=None if a.from_scratch else a.epochs)
    print('train_intent.py ' + ' '.join(argv))
    args = train_intent.parse_args(argv)
    import torch
    torch.manual_seed(args.seed)
    train_intent.train(args)
    ckpt = out / 'ckpt_best.pth'

    images = torch.as_tensor(train_intent.load_images(model / 'data'), device=a.device)
    check = {name: dagger_data.done_check(c, model / 'data', val, a.device, images=images)
             for name, c in (('base', bundle.base_ckpt), ('previous', prev), ('new', ckpt))}
    json.dump(check, open(out / 'check.json', 'w'), indent=1)
    warn = worse(check['previous'], check['new'], a.tol_seat, a.tol_false)

    tmp = model / 'current.pth.tmp'
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(os.path.relpath(ckpt, model), tmp)
    os.replace(tmp, current)

    history.append(dict(round=rnd, time=time.strftime('%Y-%m-%d %H:%M:%S'), records=[str(r) for r in records],
                        new=[str(r) for r in new], held=[str(r) for r in held], init=str(init) if init else None,
                        ckpt=str(ckpt), check=check, warning=warn))
    json.dump(history, open(hist_path, 'w'), indent=1)
    print(f'\nheld-out check ({len(val)} episodes):')
    for name, m in check.items():
        for g, v in m.items():
            print(f'  {name:8s} {g:6s} done at seat {v["done_seat"]:.2f}  false claims step 0 {v["false_step0"]:.3f}'
                  f'  blended {v["false_blend"]:.3f}  label CE {v["label_ce"]:.2f}  ({v["episodes"]} episodes)')
    if warn:
        print(f'WARNING: the new model is worse than the previous on the held-out check: {warn}')
    print(f'current.pth -> {os.readlink(current)}')


if __name__ == '__main__':
    main()
