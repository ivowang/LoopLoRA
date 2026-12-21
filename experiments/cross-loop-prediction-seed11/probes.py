"""Zero-output probes. One shared VJP gives the B gradient under every transition rule."""

from argparse import ArgumentParser
from contextlib import ExitStack
from time import monotonic
from math import sqrt

import torch
from torch.nn import functional as F

from .common import (
    artifact,
    cal,
    directions,
    examples,
    inp,
    op,
    run,
    sources,
    restore,
    worker,
    lease,
    checked_weights,
    training,
)
from . import history, mechanism as mech

ARCHIVE = tuple("arch_" + name for name in (*mech.PRIMARY, "exact"))


def taps(z, last):
    zeros = torch.zeros_like(z)
    return torch.cat((z, zeros, zeros) if last is None else (zeros, z, last), -1)


def combine(name, g, r, reverse):
    """G = (dL/dy)^T features. Row residual = current - lag R^T."""
    first, now, lag = g.chunk(3, dim=-1)
    if name == "all":
        return first + now
    if name == "state":
        return now
    if name == "diff":
        return now - lag
    if name == "current":
        return now - now @ (r @ reverse).T
    return now - lag @ r.T


def projected(a, mm, pm, pp, shared):
    """Apply shared Ouro Grams to separate Q and V directions without duplicating the Grams."""

    def apply(c):
        if not shared:
            return a @ c @ a.mT
        stacked = a.unflatten(0, (-1, 2))
        return (stacked @ c[:, None] @ stacked.mT).flatten(0, 1)

    return dict(full=apply(mm), forward=apply(pm), reverse=apply(pp))


def project_history(pair, features, smoke=False):
    records = {}
    totals = {key: {} for key in features}
    indices = [pair.i] if smoke else range(1, pair.i + 1)
    for i in indices:
        meta = history.receipt(pair.model, pair.bench, i, smoke)
        folder = artifact(pair.model, pair.bench, i, smoke)
        if meta["keys"] != pair.keys[:: 2 if meta["shared"] else 1]:
            raise ValueError("Wrong projection order.")
        full = checked_weights(folder / "exact.pt", meta["exact"], mmap=True)
        small = checked_weights(folder / "summary.pt", meta["summary"])
        if meta["shared"]:
            small = {k: v.repeat_interleave(2, dim=0) for k, v in small.items()}
        for label, a in features.items():
            record = projected(a, **full, shared=meta["shared"])
            record["mm"], record["paired"] = mech.reduced(a, small)
            av = a @ small["v"]
            for j in range(1, 5):
                record[f"shuffle{j}"] = (a @ small[f"shuffle{j}"]) @ av.mT
            for key, items in record.items():
                totals[label][key] = totals[label].get(key, 0) + items.double() / len(indices)
        records[str(i)] = inp.sha(folder / "history.json")
        del full, small
    out, stats = {}, {}
    for label, data in totals.items():
        mm = data["mm"]
        r = {
            name: mech.solve(mm, data["shuffle1" if name == "shuffle" else name])
            for name in ("paired", "shuffle", "shuffle2", "shuffle3", "shuffle4")
        }
        r["exact"] = mech.solve(data["full"], data["forward"])
        # Current-only diagnostic is given the full reverse regression, with the same R as 'paired'.
        r["reverse"] = mech.solve(data["reverse"], data["forward"].mT)
        eye = torch.eye(8, dtype=mm.dtype)
        if any(not torch.isfinite(x).all() for x in r.values()):
            raise ValueError("Nonfinite predictor.")
        out[label] = {
            **{k: v.float() for k, v in r.items()},
            "diff": eye.float().expand_as(mm),
            "all": torch.zeros_like(mm, dtype=torch.float32),
            "state": torch.zeros_like(mm, dtype=torch.float32),
        }

        def condition(x):
            damping = 1e-3 * x.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-12)
            return torch.linalg.cond(x + damping[:, None, None] * eye).tolist()

        stats[label] = dict(
            cond={key: condition(data[key]) for key in ("mm", "full", "reverse")},
            norm={k: torch.linalg.matrix_norm(v).tolist() for k, v in r.items()},
        )
    return out, stats, records


def vjp(be, batch, depth, features, denom, verify=False):
    """Exact B derivative at B=0. z is constant for this derivative, including on checkpoint replay."""
    layers = directions.linears(be)
    w = {
        k: torch.zeros(layer.out_features, 24, device=batch.ids.device, requires_grad=True)
        for k, layer in layers.items()
    }
    states = {k: [] for k in layers}

    def hook(name):
        def add(_, xs, y):
            d = be.step
            (x,) = xs
            z = x.detach().float() @ features[name].T
            store = states[name]
            if d == len(store) + 1:
                store.append(z)
            elif not 1 <= d <= len(store):
                raise ValueError(f"Unexpected replay call at {name}, {d}")
            prev = store[d - 2] if d > 1 else None
            return (y.float() + taps(z, prev) @ w[name].T).to(y.dtype)

        return add

    if verify:
        with torch.no_grad():
            baseline = directions.positions(be, batch, depth)
    handles = [layer.register_forward_hook(hook(key)) for key, layer in layers.items()]
    try:
        with torch.enable_grad(), be.calibration_context(), directions.replay_steps(be):
            h = directions.positions(be, batch, depth)
            if any(len(s) != depth for s in states.values()) or (verify and not torch.equal(h, baseline)):
                raise ValueError("Wrong loop or changed anchor at zero probe.")
            target = batch.labels[:, 1:]
            target = target[target != -100]
            adj = []
            for block, gold in zip(h.split(128), target.split(128), strict=True):
                x = block.detach().requires_grad_()
                loss = F.cross_entropy(be.project(x).float(), gold, reduction="sum") / denom
                adj.append(torch.autograd.grad(loss, x)[0])
            gradients = torch.autograd.grad(h, tuple(w.values()), grad_outputs=torch.cat(adj))
            return dict(zip(w, gradients, strict=True))
    finally:
        for handle in handles:
            handle.remove()


def directions_for(pair, state, smoke):
    be = state.backend
    keys = pair.keys
    torch.manual_seed(11 * 1009 + pair.k)
    a = {
        k: torch.nn.init.kaiming_uniform_(torch.empty(pair.delta[k][0].shape, device="cuda"), a=sqrt(5))
        for k in keys
    }
    features = {
        "initial": torch.stack(list(a.values())).cpu(),
        "archived": torch.stack([pair.delta[k][0] for k in keys]).float(),
    }
    if features["initial"].shape != features["archived"].shape or features["initial"].size(1) != 8:
        raise ValueError("Expected a single new rank-eight branch.")
    regs, diag, history_refs = project_history(pair, features, smoke)
    source, items = examples(pair.model, pair.bench, pair.k, "train", be.tokenizer)
    groups = cal.partition([len(x.ids) for x in items], *cal.BUDGET[pair.model])
    if smoke:
        groups = groups[:1]
    flat = [j for ids in groups for j in ids]
    denom = sum(len(items[j].target_ids) for j in flat)
    total = {}
    for j, group in enumerate(groups):
        batch = training.pack_examples([items[t] for t in group], be.tokenizer.pad_token_id, "cuda")
        for key, g in vjp(be, batch, pair.depth, a, denom, verify=j == 0).items():
            total[key] = total.get(key, 0) + g
    joint = {k: v.cpu() for k, v in total.items()}
    energy = sum(op.energy(*pair.delta[k]) for k in keys)
    if not 0 < energy < float("inf"):
        raise ValueError("Invalid archived branch energy.")
    probes, scales = {}, {}
    for name in (*mech.PRIMARY, *mech.EXTRA, *ARCHIVE):
        arch = name.startswith("arch_")
        key = name.removeprefix("arch_")
        tag = "archived" if arch else "initial"
        map_ = regs[tag]
        r = map_["paired" if key == "current" else key]
        lag = map_["reverse"]
        aa = features[tag]
        if arch:
            b = [pair.delta[k][1].float() for k in keys]
            c = 1.0
        else:
            b = [-combine(key, joint[k], r[j], lag[j]) for j, k in enumerate(keys)]
            size = sum(op.energy(x.double(), y.double()) for x, y in zip(aa, b, strict=True))
            if not 0 < size < float("inf"):
                raise ValueError(f"Degenerate {name} direction.")
            c = sqrt(energy / size)
        scales[name] = c
        if key == "current":
            aa = (torch.eye(8) - r @ lag) @ aa
            r = torch.zeros_like(r)
        probes[name] = {
            k: (aa[j].contiguous(), (b[j] * c).contiguous(), r[j].contiguous(), key == "all")
            for j, k in enumerate(keys)
        }
    return probes, dict(
        history=history_refs,
        energy=energy,
        scales=scales,
        diagnostics=diag,
        samples=len(flat),
        tokens=denom,
        ids=inp.ids_hash([source[j]["id"] for j in flat]),
    )


def identity(pair, smoke):
    return dict(
        model=pair.model,
        bench=pair.bench,
        i=pair.i,
        smoke=smoke,
        old=inp.checkpoint(pair.model, pair.bench, inp.BASE, pair.i)[1],
        updated=inp.checkpoint(pair.model, pair.bench, inp.BASE, pair.k)[1],
        source=sources("probes", "history"),
    )


def load(pair, smoke=False):
    path = artifact(pair.model, pair.bench, pair.i, smoke)
    meta = inp.read(path / "probes.json")
    if meta["identity"] != identity(pair, smoke):
        raise ValueError("Mismatched direction receipt.")
    for index, value in meta["history"].items():
        inp.require_digest(artifact(pair.model, pair.bench, int(index), smoke) / "history.json", value)
    return checked_weights(path / "probes.pt", meta["sha256"]), meta


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    model = args.model
    state = None
    evidence = {}
    with ExitStack() as stack:
        for bench, i in cal.stages(model, args.pairs):
            path = artifact(model, bench, i, args.smoke)
            with lease(path / "probes.lock") as claimed:
                if not claimed:
                    continue
                pair = op.Pair(model, bench, i, i + 1)
                if (path / "probes.json").exists():
                    load(pair, args.smoke)
                    continue
                if state is None:
                    be, evidence = stack.enter_context(cal.runtime(model))
                    state = worker.Checkpoints(be)
                start = monotonic()
                restore(state, model, bench, i)
                if any(p.requires_grad for p in be.model.parameters()):
                    raise ValueError("Unfrozen parameters.")
                versions = [p._version for p in be.model.parameters()]
                torch.cuda.reset_peak_memory_stats()
                probes, meta = directions_for(pair, state, args.smoke)
                if versions != [p._version for p in be.model.parameters()]:
                    raise ValueError("The archived model was mutated.")
                run.write_weights(path / "probes.pt", probes)
                sec = monotonic() - start
                run.write_json(
                    path / "probes.json",
                    dict(
                        **meta,
                        identity=identity(pair, args.smoke),
                        sha256=inp.sha(path / "probes.pt"),
                        peak=torch.cuda.max_memory_allocated(),
                        seconds=sec,
                    ),
                )
                worker.log(
                    "probes", m=model, b=bench, i=i, smoke=args.smoke, seconds=sec, tokens=meta["tokens"]
                )
    worker.log("verified", model=model, runtime=evidence)


if __name__ == "__main__":
    main()
