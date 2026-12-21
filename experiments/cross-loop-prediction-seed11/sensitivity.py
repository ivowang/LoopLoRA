"""Complete primary decoding and repeat new-task questions with each fold split in half."""

from argparse import ArgumentParser
from time import monotonic

import numpy as np
import torch

from .common import artifact, cal, inp, lease, op, run, sources, worker
from . import evaluate as ev, generate as gen, probes
from .decode import Decoder


def smaller(engine, rows, fold, probe, alphas):
    class Half:
        set_probe = engine.set_probe

        def predict(self, examples, task):
            cut = (len(examples) + 1) // 2
            first, second = examples[:cut], examples[cut:]
            if not second:
                raise ValueError("Cannot subdivide a single question.")
            a, r = engine.predict(first, task)
            b, s = engine.predict(second, task)
            return [*a, *b], [*r, *s]

    return gen.decode_panel(Half(), rows, fold, probe, alphas)


def signature(path, arm, main):
    return dict(main=main, primary=inp.sha(path / f"gen-{arm}.json"), source=sources("sensitivity"))


def verified(path, arm, sig, rows, fold):
    output = path / f"half-{arm}.json"
    raw = path / "predictions" / ("half-" + arm + ".json")
    meta = ev.saved(output, sig)
    inp.require_digest(raw, meta["raw"])
    values, points = gen.grade(rows, fold, sig["main"]["alphas"], inp.read(raw))
    with np.load(output.with_suffix(".npz")) as arr:
        if not np.array_equal(values, arr["score"], equal_nan=True) or points != meta["tasks"]:
            raise ValueError("Mismatched alternate batch score.")
    return values


def measure(engine, pair, arms):
    path = artifact(pair.model, pair.bench, pair.i)
    proof = gen.guard(pair.model, pair.bench)
    rows, fold, ident = gen.inputs(pair, path, engine.tokenizer)
    name = pair.order[pair.i]
    new = {name: rows[name]}
    subset = fold[-len(new[name]) :]
    bank, _ = probes.load(pair)
    # gen.process has restored this anchor. Only change grouping on the new side.
    for arm in arms:
        output = path / f"half-{arm}.json"
        with lease(output.with_suffix(".lock")) as own:
            if not own:
                continue
            full = gen.generation_id(path, arm, ident, proof)
            sig = signature(path, arm, full)
            if output.exists():
                verified(path, arm, sig, new, subset)
                continue
            start = monotonic()
            raw = smaller(engine, new, subset, bank.get(arm), full["alphas"])
            values, points = gen.grade(new, subset, full["alphas"], raw)
            dest = path / "predictions" / ("half-" + arm + ".json")
            run.write_json(dest, raw)
            ev.save_npz(output.with_suffix(".npz"), score=values)
            sec = monotonic() - start
            run.write_json(
                output,
                dict(
                    identity=sig,
                    raw=inp.sha(dest),
                    arrays=inp.sha(output.with_suffix(".npz")),
                    tasks=points,
                    seconds=sec,
                ),
            )
            verified(path, arm, sig, new, subset)
            worker.log(
                "grouping",
                m=pair.model,
                b=pair.bench,
                i=pair.i,
                arm=arm,
                seconds=sec,
                answers=int(np.isfinite(values).sum()),
            )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=inp.MODELS)
    cli.add_argument("pairs", nargs="*")
    cli.add_argument("--arms", nargs="+", choices=gen.ARMS, default=gen.ARMS)
    args = cli.parse_args()
    engine = None
    for b, i in cal.stages(args.model, args.pairs):
        gen.guard(args.model, b)
        if engine is None:
            engine = Decoder(args.model, b)
            torch.set_num_threads(1)
        pair = op.Pair(args.model, b, i, i + 1)
        gen.process(engine, pair, args.arms)
        measure(engine, pair, args.arms)
    worker.log("verified", model=args.model)


if __name__ == "__main__":
    main()
