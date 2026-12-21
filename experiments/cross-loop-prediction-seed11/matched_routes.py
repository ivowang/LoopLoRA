"""Repeat the free/fixed routing diagnostic at the actual old-only, fold-specific choices."""

from argparse import ArgumentParser
from contextlib import ExitStack
from time import monotonic

import numpy as np
import torch

from . import evaluate as ev, probes, resolution as fine, routes as r
from .common import ROOT, artifact, cal, inp, lease, op, restore, run, sources, worker

FIELDS = ("kl", "gain", "fixed_kl", "fixed_gain")


def scales(matches):
    if set(matches) != set(r.RULES) or any(
        [m["fold"] for m in rows] != list(range(4)) for rows in matches.values()
    ):
        raise ValueError("Expected one complete path per routing condition.")
    a = np.asarray([[m["alpha"] for m in matches[rule]] for rule in r.RULES], dtype=float)
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("This diagnostic requires a positive selection for each held fold.")
    return a


def destination(pair):
    base = ROOT / "matched-routes" / (pair.model + "-" + pair.bench) / f"{pair.i:02d}"
    base.mkdir(exist_ok=True, parents=True)
    return base


def inputs(pair):
    original = fine.original(pair)
    if pair.model != "inkling" or not any(original[0]["flags"]):
        raise ValueError("Expected an Inkling switch with a supplementary scan.")
    fixed_doses = r.verify(pair, original)
    path = fine.destination(pair)
    selected = {name: fine.verify(path, name, original) for name in r.RULES}
    a = scales({name: receipt["matches"] for name, (receipt, _) in selected.items()})
    ref = {k: np.stack([selected[name][1]["held_" + k] for name in r.RULES]) for k in ("kl", "gain")}
    ident = dict(
        source=sources("matched_routes", "routes", "resolution", "evaluate"),
        original=original[0],
        rules=list(r.RULES),
        alpha=a.tolist(),
        columns=list(r.KEYS),
        free={name: inp.sha(path / f"tf-{name}.json") for name in r.RULES},
        routes=inp.sha(r.destination(pair) / "route.json"),
    )
    return original, ident, ref, fixed_doses["counts"][:, 0, :, :, 1::2].copy()


def allocate(n):
    values = {key: np.full((len(r.RULES), n), np.nan) for key in FIELDS}
    values["counts"] = np.zeros((len(r.RULES), 4, 2, 4), dtype=np.int64)
    return values


def validate(obs, expected, denominator):
    if set(obs) != {*FIELDS, "counts"}:
        raise ValueError("Unexpected matched routing fields.")
    for k in FIELDS:
        y = obs[k]
        if (
            y.shape != expected["kl"].shape
            or not np.isfinite(y).all()
            or (k.endswith("kl") and y.min() < -1e-11)
        ):
            raise ValueError("Missing or invalid routing observations.")
    if any(not np.array_equal(obs[k], expected[k]) for k in ("kl", "gain")):
        raise ValueError("A free-routing response differs from the selected held response.")
    a = obs["counts"]
    if (
        a.shape != (len(r.RULES), 4, 2, 4)
        or a.dtype != np.int64
        or a.min() < 0
        or not np.array_equal(a[..., 1::2], denominator)
        or (a[..., ::2] > a[..., 1::2]).any()
    ):
        raise ValueError("Invalid counts or different task exposure.")


def verify(pair, prepared=None):
    _, ident, ref, total = prepared if prepared is not None else inputs(pair)
    path = destination(pair) / "matched.json"
    rec = ev.saved(path, ident)
    if not rec["fixed_zero_equal"] or not rec["reference_equal"]:
        raise ValueError("Unverified zero control.")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        values = {k: archive[k] for k in archive.files}
    validate(values, ref, total)
    return rec, values


def measure(be, batch, depth, reference, idx, nll, bank, fold, alpha, obs):
    gates = [layer.mlp.gate for layer in be.model.model.layers]
    a, b = be.core_start, be.core_end
    order = gates[:a] + gates[a:b] * depth + gates[b:]
    masks = [
        (int(j >= len(batch.old.groups)), r.positions(block.attention))
        for j, (block, _, _, _) in enumerate(batch.groups)
    ]
    with r.routing(gates, order, masks) as ref:
        if not torch.equal(batch.hidden(be, depth), reference):
            raise ValueError("Gate recording changed the anchor.")
    with r.routing(gates, order, masks, ref, "lock"):
        if not torch.equal(batch.hidden(be, depth), reference):
            raise ValueError("Replayed expert indices changed the anchor.")
    for j, (probe, x) in enumerate(zip(bank, alpha, strict=True)):
        counts = torch.zeros((2, 4), device=reference.device, dtype=torch.long)
        for mode, prefix in (("live", ""), ("lock", "fixed_")):
            with r.routing(gates, order, masks, ref, mode, counts):
                hook = (
                    r.measured_write(be, probe, x, depth, masks, counts)
                    if mode == "live"
                    else ev.inject(be, probe, x, depth)
                )
                with hook:
                    states = batch.hidden(be, depth)
            measured = batch.metrics(be, reference, states)
            obs[prefix + "kl"][j, idx] = measured["kl"]
            obs[prefix + "gain"][j, idx] = nll[idx] - measured["nll"]
            del states
        obs["counts"][j, fold] = counts.cpu().numpy()


@torch.inference_mode()
def acquire(state, pair, prepared):
    original, ident, ref, total = prepared
    _, _, task, fold, nll = original
    start = monotonic()
    bank, _ = probes.load(pair)
    restore(state, pair.model, pair.bench, pair.i)
    be = state.backend
    group = ev.Panel(pair, be)
    group.reference(be)
    anchor = inp.read(artifact(pair.model, pair.bench, pair.i) / "anchor.json")
    if (
        group.ids != anchor["ids"]
        or group.fingerprint != anchor["fingerprint"]
        or not np.array_equal(task, group.task)
        or not np.array_equal(fold, group.fold)
    ):
        raise ValueError("Different held panel or checkpoint.")
    branches = [ev.moved(bank[name], "cuda") for name in r.RULES]
    out = allocate(len(task))
    alpha = np.asarray(ident["alpha"])
    for f, (idx, batch) in group.groups.items():
        measure(be, batch, pair.depth, group.ref[f], idx, nll, branches, f, alpha[:, f].tolist(), out)
        worker.log("matched-route-fold", b=pair.bench, i=pair.i, fold=f, elapsed=monotonic() - start)
    validate(out, ref, total)
    dest = destination(pair) / "matched.npz"
    ev.save_npz(dest, **out)
    run.write_json(
        dest.with_suffix(".json"),
        dict(
            identity=ident,
            arrays=inp.sha(dest),
            seconds=monotonic() - start,
            reference_equal=True,
            fixed_zero_equal=True,
        ),
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("inkling",))
    cli.add_argument("pairs", nargs="+")
    args = cli.parse_args()
    state = None
    with ExitStack() as stack:
        for b, i in cal.stages(args.model, args.pairs):
            pair = op.Pair(args.model, b, i, i + 1)
            folder = destination(pair)
            with lease(folder / "matched.lock") as own:
                if not own:
                    raise RuntimeError("Matched routing already in progress.")
                prepared = inputs(pair)
                if not (folder / "matched.json").exists():
                    if state is None:
                        be, _ = stack.enter_context(worker.runtime(args.model))
                        be.model.eval()
                        state = worker.Checkpoints(be)
                    acquire(state, pair, prepared)
                verify(pair, prepared)
    worker.log("verified", model=args.model, loaded_runtime=state is not None)


if __name__ == "__main__":
    main()
