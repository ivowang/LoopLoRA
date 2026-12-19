"""Supplementary common-anchor displacements at natural and matched amplitudes."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import evaluate as ev
from . import inputs as inp
from . import updates as op

MODES = ("natural", "global", "layer")


def labels():
    return {"zero": (None, None)} | {f"{arm}.{kind}": (arm, kind) for arm in inp.ARMS for kind in MODES}


def pairs(model, bench, i):
    return {a: op.Pair(model, bench, i, i+1, a) for a in inp.ARMS}


def budgets(cases):
    """The per-projection lower envelope defines one total budget for both matched arms."""
    keys = list(next(iter(cases.values())).delta)
    if any(list(p.delta) != keys for p in cases.values()):
        raise ValueError("Different projection order.")
    energies = np.array([[op.energy(*pair.delta[key]) for key in keys] for pair in cases.values()])
    if not np.isfinite(energies).all() or energies.min() <= 0:
        raise ValueError("All displacement blocks must carry positive energy.")
    target = energies.min(0)
    result = {}
    for arm, e in zip(cases, energies, strict=True):
        result[arm] = {}
        scales = {"natural": np.ones_like(e), "global": np.full_like(e, np.sqrt(target.sum()/e.sum())),
                  "layer": np.sqrt(target/e)}
        for kind, c in scales.items():
            expected = e.sum() if kind == "natural" else target.sum()
            observed = e*c**2
            if (not np.isclose(observed.sum(), expected, rtol=1.e-12, atol=0.)
                    or (kind == "layer" and not np.allclose(observed, target, rtol=1.e-12, atol=0.))
                    or c.min() <= 0. or c.max() > 1.+1.e-12):
                raise ValueError("Inexact or amplified energy matching.")
            result[arm][kind] = dict(scale=c.tolist(), energy=float(expected), blocks=observed.tolist())
    return result


def factors(pair, scales, device):
    values, errors = {}, []
    for (key, (a, b)), scale in zip(pair.delta.items(), scales, strict=True):
        x, y = a.float(), (b*scale).float()
        target = op.energy(a, b)*scale**2
        errors.append(abs(op.energy(x.double(), y.double())/target-1.))
        values[key] = x.to(device), y.to(device)
    if not max(errors) < 1.e-6:
        raise ValueError("Too much rounding in the transferred factors.")
    return values, max(errors)


def identity(cases):
    base = cases[inp.BASE]
    meta = ev.identity(base, __file__)
    meta.pop("directions", None)
    return meta | dict(editor=inp.sha(Path(ev.__file__)), trajectories={k: p.signature() for k,p in cases.items()})


@torch.inference_mode()
def evaluate(state, cases, path, meta, todo):
    be = state.backend
    base = cases[inp.BASE]
    schedule = budgets(cases)
    batch, cut = ev.batch_for(base, be)
    ev.assign(state, ev.fold(state.base, base, base.old))
    ref = batch.hidden(be, base.depth)
    old = ev.worker.fingerprint(ref[:batch.old.count])
    new = ev.worker.fingerprint(ref[batch.old.count:])
    for tag, (arm, kind) in todo.items():
        start = monotonic()
        if arm is None:
            pred, plan, error = ref, None, 0.
        else:
            plan = schedule[arm][kind]
            updates, error = factors(cases[arm], plan["scale"], batch.device)
            with ev.additive(be, updates):
                pred = batch.hidden(be, base.depth)
            del updates
        scores = batch.metrics(be, ref, pred)
        if arm is None and (scores["kl"] != 0).any():
            raise ValueError("Anchor changed.")
        values = dict(old_kl=float(scores["kl"][:cut].mean()), new_nll=float(scores["nll"][cut:].mean()))
        ev.store(path / f"{tag}.json", meta | dict(name=tag), scores, plan=plan, fp32=error,
                 ref=old, ref_new=new, inputs=cut, padded=batch.padded, seconds=monotonic()-start,
                 peak=torch.cuda.max_memory_allocated(), **values)
        ev.worker.log("transfer", m=base.model, b=base.bench, i=base.i, name=tag,
                      seconds=monotonic()-start, **values)
        del pred


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        state = None
        for bench, i in ev.stages(args.model, args.pairs):
            cases = pairs(args.model, bench, i)
            path = ev.directory(cases[inp.BASE], "transfer")
            with ev.lease(path) as claimed:
                if not claimed:
                    continue
                meta = identity(cases)
                todo = {tag: value for tag, value in labels().items()
                        if not ev.saved(path / f"{tag}.json", meta | dict(name=tag))}
                if not todo:
                    continue
                if state is None:
                    be, evidence = stack.enter_context(ev.worker.runtime(args.model))
                    state = ev.worker.Checkpoints(be)
                evaluate(state, cases, path, meta, todo)
    if state is not None:
        ev.worker.log("verified", model=args.model, runtime=evidence)


if __name__ == "__main__":
    main()
