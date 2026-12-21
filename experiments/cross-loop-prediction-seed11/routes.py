"""Teacher-forced comparison of free and anchor expert selection on Inkling.

Only observes projection writes and expert sets in the free pass. Under the
locked condition the original indices are replayed with current gate weights.
"""

from argparse import ArgumentParser
from contextlib import contextmanager, ExitStack
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from . import evaluate as ev, probes, resolution
from .common import ROOT, artifact, cal, inp, lease, op, restore, run, sources, worker

ALPHA = (2.0**-20, 2.0**-10, 1 / 32)
RULES = ("paired", "state")
KEYS = ("changed_sets", "eligible_sets", "changed_scalars", "eligible_scalars")


def fixed(router, output, ids):
    logits = output[0]
    scores = router.score_fn(logits).gather(1, ids)
    w = scores / (scores.sum(-1, keepdim=True) + 1e-20)
    return logits, w * router.routed_scaling_factor, ids


def positions(attention):
    m = attention.bool()
    return F.pad(m[:, :-1] & m[:, 1:], (0, 1)).reshape(-1)


def route_changes(anchor, actual, mask):
    if anchor.shape != actual.shape or len(anchor) != mask.numel():
        raise ValueError("Route shape mismatch.")
    delta = (anchor.sort(-1).values != actual.sort(-1).values).any(-1)
    return torch.stack(((delta & mask).sum(), mask.sum()))


def writes(before, after, mask):
    if (
        before.shape != after.shape
        or before.dtype != after.dtype
        or before.shape[-1] * mask.numel() != before.numel()
    ):
        raise ValueError("Projection shape mismatch.")
    changed = (before != after).reshape(mask.numel(), -1)
    return torch.stack(((changed & mask[:, None]).sum(), mask.sum() * before.shape[-1]))


@contextmanager
def routing(gates, order, masks, original=None, mode="record", counts=None):
    if mode not in ("record", "live", "lock") or len(set(gates)) != len(gates):
        raise ValueError("Malformed gate selection.")
    expected = len(order) * len(masks)
    if mode != "record" and (original is None or len(original) != expected):
        raise ValueError("Missing reference indices.")
    cached = []
    calls = 0

    def route(module, inputs, output):
        nonlocal calls
        j = calls
        calls += 1
        if j >= expected or module is not order[j % len(order)]:
            raise ValueError("Unexpected gate order.")
        ids = output[2]
        side, mask = masks[j // len(order)]
        if len(ids) != mask.numel():
            raise ValueError("Wrong number of routing positions.")
        if mode == "record":
            cached.append(ids.clone())
        elif mode == "lock":
            return fixed(module, output, original[j])
        else:
            counts[side, :2] += route_changes(original[j], ids, mask)

    with ExitStack() as stack:
        for gate in gates:
            stack.enter_context(gate.register_forward_hook(route))
        yield cached
    if calls != expected:
        raise ValueError("Incomplete routing sequence.")


@contextmanager
def measured_write(be, probe, alpha, depth, masks, counts):
    layers = ev.directions.linears(be)
    before = {}
    calls = {k: 0 for k in layers}

    def save(k):
        def remember(module, args, y):
            before[k] = y

        return remember

    def check(k):
        def observe(module, args, y):
            j = calls[k]
            if j >= len(masks) * depth or be.step != j % depth + 1:
                raise ValueError("Projection and loop are misaligned.")
            calls[k] += 1
            orig = before.pop(k)
            if be.step > 1:
                side, mask = masks[j // depth]
                counts[side, 2:] += writes(orig, y, mask)

        return observe

    with ExitStack() as stack:
        for k, layer in layers.items():
            stack.enter_context(layer.register_forward_hook(save(k)))
        stack.enter_context(ev.inject(be, probe, alpha, depth))
        for k, layer in layers.items():
            stack.enter_context(layer.register_forward_hook(check(k)))
        yield
    if before or set(calls.values()) != {len(masks) * depth}:
        raise ValueError("Incomplete projection statistics.")


def destination(pair):
    p = ROOT / "routes" / (pair.model + "-" + pair.bench) / f"{pair.i:02d}"
    p.mkdir(exist_ok=True, parents=True)
    return p


def ident(original):
    return dict(
        panel=original[0], source=sources("routes"), arms=list(RULES), alphas=list(ALPHA), columns=list(KEYS)
    )


def denominators(counts, task, fold, width, depth):
    if depth != 3 or width <= 0:
        raise ValueError("Wrong Inkling shape.")
    new = task == task.max()
    position = np.asarray([[counts[(fold == f) & m].sum() for m in (~new, new)] for f in range(4)])
    if position.min() < 1:
        raise ValueError("Empty routing mask.")
    return np.stack([position * 48, position * width * (depth - 1)], axis=-1)


def verify(pair, original):
    p = destination(pair)
    rec = ev.saved(p / "route.json", ident(original))
    if not rec["reference_equal"] or not rec["fixed_zero_equal"]:
        raise ValueError("Anchor changed.")
    with np.load(p / "route.npz") as f:
        data = {k: f[k] for k in f.files}
    size = (len(RULES), len(ALPHA), len(original[2]))
    for k in ("kl", "fixed_kl", "gain", "fixed_gain"):
        x = data[k]
        if x.shape != size or not np.isfinite(x).all() or (k.endswith("kl") and x.min() < -1.0e-11):
            raise ValueError("Invalid routing score.")
    n = data["counts"]
    if (
        n.shape != (*size[:2], 4, 2, 4)
        or n.min() < 0
        or np.any(n[..., ::2] > n[..., 1::2])
        or n[..., 1::2].min() < 1
        or not np.all(n[..., 1::2] == n[:1, :1, ..., 1::2])
    ):
        raise ValueError("Incorrect routing denominators.")
    bank, _ = probes.load(pair)
    width = sum(b.size(0) for _, b, _, _ in bank["paired"].values())
    with np.load(artifact(pair.model, pair.bench, pair.i) / "activation.npz") as data_at_anchor:
        positions_at_anchor = data_at_anchor["positions"].sum(axis=1)
    expected = denominators(positions_at_anchor, original[2], original[3], width, pair.depth)
    if not np.all(n[..., 1::2] == expected):
        raise ValueError("Routing exposure differs from the original panel positions.")
    for j, name in enumerate(RULES):
        for k in ("kl", "gain"):
            if not np.array_equal(data[k][j, -1], original[1][name][k][1]):
                raise ValueError("Coarse grid did not reproduce in monitored routing.")
    return data


def recorded(be, batch, depth, reference, idx, nll, probes_on_device, fold, out):
    gates = [layer.mlp.gate for layer in be.model.model.layers]
    a, b = be.core_start, be.core_end
    order = gates[:a] + gates[a:b] * depth + gates[b:]
    masks = [
        (int(j >= len(batch.old.groups)), positions(block.attention))
        for j, (block, _, _, _) in enumerate(batch.groups)
    ]
    with routing(gates, order, masks) as ref:
        observed = batch.hidden(be, depth)
    if not torch.equal(observed, reference):
        raise ValueError("Instrumenting the gates changed the reference state.")
    del observed
    with routing(gates, order, masks, ref, "lock"):
        if not torch.equal(batch.hidden(be, depth), reference):
            raise ValueError("Fixed experts did not reproduce the exact anchor.")
    for j, probe in enumerate(probes_on_device):
        for k, x in enumerate(ALPHA):
            counts = torch.zeros((2, 4), device=reference.device, dtype=torch.long)
            for mode, prefix in (("live", ""), ("lock", "fixed_")):
                with routing(gates, order, masks, ref, mode, counts):
                    inject = (
                        measured_write(be, probe, x, depth, masks, counts)
                        if mode == "live"
                        else ev.inject(be, probe, x, depth)
                    )
                    with inject:
                        states = batch.hidden(be, depth)
                y = batch.metrics(be, reference, states)
                out[prefix + "kl"][j, k, idx] = y["kl"]
                out[prefix + "gain"][j, k, idx] = nll[idx] - y["nll"]
                del states
            out["counts"][j, k, fold] = counts.cpu().numpy()


@torch.inference_mode()
def study(state, pair):
    orig = resolution.original(pair)
    sig, _, task, fold, nll = orig
    if pair.model != "inkling" or (not any(sig["flags"]) and pair.i != 1):
        raise ValueError("Wrong scope for the expert diagnostic.")
    path = destination(pair)
    with lease(path / "route.lock") as own:
        if not own:
            raise RuntimeError("Routing check already in progress.")
        if (path / "route.json").exists():
            verify(pair, orig)
            return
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
            or not np.array_equal(group.task, task)
            or not np.array_equal(group.fold, fold)
        ):
            raise ValueError("Different routing inputs.")
        p = [ev.moved(bank[name], "cuda") for name in RULES]
        out = {
            key: np.full((len(p), len(ALPHA), len(nll)), np.nan)
            for key in ("kl", "gain", "fixed_kl", "fixed_gain")
        }
        out["counts"] = np.zeros((len(p), len(ALPHA), 4, 2, 4), dtype=np.int64)
        for f, (idx, batch) in group.groups.items():
            recorded(be, batch, pair.depth, group.ref[f], idx, nll, p, f, out)
            worker.log("route-fold", b=pair.bench, i=pair.i, fold=f, elapsed=monotonic() - start)
        target = path / "route.npz"
        ev.save_npz(target, **out)
        run.write_json(
            path / "route.json",
            dict(
                identity=ident(orig),
                arrays=inp.sha(target),
                seconds=monotonic() - start,
                reference_equal=True,
                fixed_zero_equal=True,
            ),
        )
        verify(pair, orig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("inkling",))
    cli.add_argument("pairs", nargs="+")
    args = cli.parse_args()
    with worker.runtime(args.model) as (be, _):
        be.model.eval()
        state = worker.Checkpoints(be)
        for b, i in cal.stages(args.model, args.pairs):
            study(state, op.Pair(args.model, b, i, i + 1))
    worker.log("verified", model=args.model)


if __name__ == "__main__":
    main()
