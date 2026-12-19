"""Full-panel native terminal-logit Jacobian Grams from frozen checkpoints."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import evaluate as ev
from . import jacobian as j
from . import inputs as inp
from . import updates as op


def variants(arm):
    if arm not in inp.ARMS:
        raise ValueError(arm)
    return ("raw", *op.DIRECTIONS) if arm == inp.BASE else ("raw",)


def dense(factors, device):
    return {k: (b.to(device) @ a.to(device)).float() for k, (a, b) in factors.items()}


def relative(x, y):
    denom = torch.linalg.norm(y.double()).clamp_min(1.e-20)
    return float(torch.linalg.norm(x.double()-y.double()) / denom)


@torch.no_grad()
def analyze(be, plan, ref, delta, d, verify=False):
    columns = [j.derivative(be, plan, ref, delta, s) for s in torch.eye(d).int().tolist()]
    check = None
    vectors = columns.copy()
    if verify:
        together = j.derivative(be, plan, ref, delta, [1]*d)
        vectors.append(together)
        rows = np.cumsum([0, *plan.lengths[:-1]])
        reference = ref[rows]
        total = sum(j.projected(be, reference, x[rows])[1].float() for x in columns)
        z, dz = j.projected(be, reference, together[rows])
        check = dict(hidden=relative(together, sum(v.float() for v in columns)), logits=relative(dz, total))
    joint = j.measure(be, plan, ref, vectors)
    k = joint[:, :d, :d]
    if verify:
        # Fisher-norm of v_all - sum_t v_t over every answer position.
        matrix = joint.mean(0)
        signs = torch.tensor([1.]*d+[-1.], dtype=matrix.dtype)
        squared = float(signs @ matrix @ signs)
        check["full"] = float(matrix[-1, -1])
        check["metric"] = (max(0., squared)/max(float(matrix[:d, :d].sum()), 1.e-20))**.5
        if not all(np.isfinite(list(check.values()))):
            raise ValueError("Nonfinite additivity residual.")
    return k, j.validate(k), check


def identity(pair):
    return ev.identity(pair, __file__) | {"jvp": inp.sha(Path(j.__file__)), "editor": inp.sha(Path(ev.__file__))}


def prepare(be, pair, smoke):
    if not smoke:
        return ev.batch_for(pair, be, old_only=True)[0]
    prompts = inp.panel(pair.model, pair.bench, pair.tasks[0], be.tokenizer)[1]
    # Cover a full length group and a short multi-example group on the real weights.
    ordered = sorted(prompts, key=lambda p: len(p[0])+len(p[1]))
    budget = ev.BUDGET[pair.model]
    idx = ev.partition([len(x)+len(y) for x, y in ordered], budget, 64)
    selected = list(dict.fromkeys(idx[0]+idx[-1]))
    return ev.PrefixBatch(be, [ordered[i] for i in selected], budget)


@torch.no_grad()
def run_pair(state, pair, todo, path, meta, *, smoke=False):
    be = state.backend
    plan = prepare(be, pair, smoke)
    ev.assign(state, ev.fold(state.base, pair, pair.old))
    ref = plan.hidden(be, pair.depth)
    fingerprint = ev.worker.fingerprint(ref)
    editor = ev.Editor(pair)
    for name in todo:
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        bank = editor.prepare(ev.conditions(pair.model, "primary")[name])
        factors = pair.delta if name == "raw" else {k: op.displacement(pair.arm, pair.old[k], v)
                                                    for k, v in bank.items()}
        delta = dense(factors, plan.device)
        k, summary, check = analyze(be, plan, ref, delta, pair.depth, verify=(name == "raw"))
        del delta
        info = dict(factors=op.factor_hash(bank) if pair.arm == inp.BASE else None,
                    ref=fingerprint, inputs=len(plan.lengths), positions=plan.count,
                    padded=plan.padded, additivity=check, seconds=monotonic()-start,
                    peak=torch.cuda.max_memory_allocated(), **summary)
        if not smoke:
            ev.store(path / f"{name}.json", ev.marker(meta, name), dict(K=k.numpy()), **info)
        ev.worker.log("jvp", m=pair.model, b=pair.bench, i=pair.i, a=pair.arm, name=name, smoke=smoke, **info)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arms", choices=inp.ARMS, nargs="+", default=inp.ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        state = None
        for b, i in ev.stages(args.model, args.pairs):
            for arm in (inp.BASE,) if args.smoke else args.arms:
                pair = op.Pair(args.model, b, i, i+1, arm)
                path = ev.directory(pair, "tangent")
                with ev.lease(path) as claimed:
                    if not claimed:
                        continue
                    meta = identity(pair)
                    todo = ["raw"] if args.smoke else [n for n in variants(arm)
                        if not ev.saved(path / f"{n}.json", ev.marker(meta, n))]
                    if not todo:
                        continue
                    if state is None:
                        be, evidence = stack.enter_context(ev.worker.runtime(args.model))
                        state = ev.worker.Checkpoints(be)
                    run_pair(state, pair, todo, path, meta, smoke=args.smoke)
    if state is not None:
        ev.worker.log("verified", model=args.model, runtime=evidence)


if __name__ == "__main__":
    main()
