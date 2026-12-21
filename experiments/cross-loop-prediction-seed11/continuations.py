"""Independent continuation oracle and exact in-flight projection checks.

The arbitrary last eight tokens in evaluate.parity include prompt surprisal
for short answers. Preserve those stress results separately. Keep *every*
prefix, roll out four greedy tokens from the unmodified frozen Torch anchor,
then score the identical continuation under each branch. No selection on
probabilities, input lengths, task labels, or the outcome of a comparison.
"""

from argparse import ArgumentParser
from contextlib import ExitStack

import torch

from . import evaluate as ev, probes
from .common import artifact, cal, inp, op, restore, run, sources, worker


def fixed(raw, step):
    rows = []
    for seq, n in zip(raw["sequences"], raw["n"], strict=True):
        prefix = seq[:-n]
        if not prefix or len(prefix) + 4 > 2047:
            raise ValueError("Invalid parity prefix.")
        for _ in range(4):
            prefix.append(step(prefix))
        rows.append(prefix)
    return rows


@torch.inference_mode()
def oracle(state, pair):
    path = artifact(pair.model, pair.bench, pair.i, True)
    bank, meta = probes.load(pair, True)
    restore(state, pair.model, pair.bench, pair.i)
    be = state.backend
    raw = inp.read(path / "parity.json")
    if raw["probes"] != meta["sha256"]:
        raise ValueError("Oracle and fixed prefixes from different checkpoints.")

    def step(seq):
        ids = torch.tensor([seq], device="cuda")
        hidden = be.hidden(ids, torch.ones_like(ids), pair.depth)
        return int(be.project(hidden[0, -1:]).argmax())

    seqs = fixed(raw, step)
    refs = {}
    for arm in ("zero", "paired", "all", "diff"):
        with ExitStack() as stack:
            if arm != "zero":
                stack.enter_context(ev.inject(be, ev.moved(bank[arm], "cuda"), raw["alpha"], pair.depth))
            scores = []
            for seq in seqs:
                ids = torch.tensor([seq], device="cuda")
                hidden = be.hidden(ids, torch.ones_like(ids), pair.depth)
                logits = be.project(hidden[0, -5:-1]).float()
                scores.append(logits.log_softmax(-1).gather(1, ids[0, -4:, None]).flatten().tolist())
            refs[arm] = scores
    run.write_json(
        path / "continuations.json",
        dict(
            sequences=seqs,
            reference=refs,
            n=[4] * len(seqs),
            probes=meta["sha256"],
            alpha=raw["alpha"],
            stress=inp.sha(path / "parity.json"),
            source=sources("evaluate", "continuations"),
        ),
    )
    print(f"Oracle {pair.model} {pair.bench} {pair.i} {len(seqs)} prefixes", flush=True)


def start(model, probe, alpha):
    """Check each actual mixed-prefill row before q/v.copy_ mutates the native view."""
    if hasattr(model, "_cross_audit") or model.probes.keys() != probe.keys():
        raise ValueError("Nested audit or unexpected targets.")
    counts, last, errors, handles = {}, {}, {}, []

    def bind(key, branch):
        a, b, r, first = probe[key]
        a, b, r = [x.to(branch.a.device, copy=True) for x in (a, b, r)]
        counts[key] = [0, 0]
        errors[key] = []

        def on_call(mod, args, out):
            index, x, raw = args
            if index != counts[key][0] % branch.depth or (index == 0) != (key not in last):
                raise ValueError("Broken prefill state lifecycle.")
            z = x.float() @ a.T
            e = z if index == 0 else z - last.pop(key) @ r.T
            expected = (
                raw if not index and not first else (raw.float() + float(alpha) * (e @ b.T)).to(raw.dtype)
            )
            if index + 1 < branch.depth:
                last[key] = z
            errors[key].append((out != expected).sum())
            counts[key][0] += 1
            counts[key][1] += len(x)

        return on_call

    for key, branch in model.probes.items():
        handles.append(branch.register_forward_hook(bind(key, branch)))
    model._cross_audit = counts, last, errors, handles


def stop(model, rows):
    counts, last, errors, handles = model._cross_audit
    del model._cross_audit
    for h in handles:
        h.remove()
    if last or len(set(n for n, _ in counts.values())) != 1:
        raise ValueError("Missing final loop or different projection call counts.")
    for k, branch in model.probes.items():
        n, nt = counts[k]
        if not n or n % branch.depth or nt != rows * branch.depth:
            raise ValueError(f"Wrong number of prefill rows for {k}: {n}, {nt}, {rows}.")
    mismatch = int(torch.stack([v for items in errors.values() for v in items]).sum())
    if mismatch:
        raise ValueError(f"Non-identical live projection outputs: {mismatch}.")
    return dict(exact=True, targets=len(counts), calls=sum(n for n, _ in counts.values()), rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="+")
    args = parser.parse_args()
    with worker.runtime(args.model) as (be, evidence):
        be.model.eval()
        state = worker.Checkpoints(be)
        for b, i in cal.stages(args.model, args.pairs):
            oracle(state, op.Pair(args.model, b, i, i + 1))
    worker.log("verified", model=args.model, runtime=evidence)


if __name__ == "__main__":
    main()
