"""Old task calibration. One model pass, ephemeral CPU cache, then two reductions of the same exact activations."""

from pathlib import Path
from argparse import ArgumentParser
from contextlib import ExitStack
from time import monotonic

import torch

from .common import inp, cal, worker, directions, training, run, examples, artifact, restore, sources, lease
from .mechanism import derangements, compress


@torch.no_grad()
def moments(replay, permutations, count, width, device, q=12):
    """replay yields [projection,loop,valid tokens,width] chunks, always in the same order."""
    nsteps, repeats, ntokens = permutations.shape
    grams = {key: torch.zeros(count, width, width, device=device) for key in ("mm", "pm", "pp")}
    scale = 1.0 / (nsteps * ntokens)

    def accumulate(lo, hi, x):
        for u, v in zip(x.transpose(0, 1), x[:, 1:].transpose(0, 1)):
            u, v = u.float(), v.float()
            grams["mm"].baddbmm_(u.mT, u)
            grams["pm"].baddbmm_(v.mT, u)
            grams["pp"].baddbmm_(v.mT, v)

    replay(accumulate)
    for c in grams.values():
        c.mul_(scale)
    summary = compress(grams["mm"], grams["pm"], q)
    # Only the q-dimensional projected previous states are needed in the shuffle.
    lag = torch.empty(nsteps, ntokens, count, q, device="cpu")

    def project(lo, hi, x):
        for d in range(nsteps):
            lag[d, lo:hi].copy_((x[:, d].float() @ summary["v"]).transpose(0, 1))

    replay(project)
    accum = torch.zeros(count, width, repeats * q, device=device)
    idx = torch.as_tensor(permutations)

    def cross(lo, hi, x):
        for d in range(nsteps):
            prev = lag[d].index_select(0, idx[d, :, lo:hi].flatten()).to(device)
            features = prev.view(repeats, hi - lo, count, q).permute(2, 1, 0, 3).reshape(count, hi - lo, -1)
            accum.baddbmm_(x[:, d + 1].float().mT, features)

    replay(cross)
    for j, g in enumerate(accum.mul_(scale).split(q, -1)):
        summary[f"shuffle{j + 1}"] = g.contiguous()
    for data in (summary, grams):
        for key, x in data.items():
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite second moment {key}")
            data[key] = x.cpu()
    return summary, grams


def capture(be, batch, depth, layers, shared):
    calls = {key: [] for key in layers}
    valid = torch.where(batch.attention.flatten() != 0)[0]

    def record(name):
        def hook(module, args):
            (x,) = args
            if x.shape[:2] != batch.ids.shape or be.step != len(calls[name]) + 1:
                raise ValueError(f"Unexpected {name} input shape or recurrent step {be.step}")
            # On Ouro Q and V have the same pre-projection input. Verify each occurrence.
            if shared and name.endswith("v_proj"):
                q = calls[name.replace("v_proj", "q_proj")][-1]
                if q[0] != x.data_ptr() or q[1] != x.stride():
                    raise ValueError("Ouro Q and V no longer share their projection input.")
                calls[name].append(None)
            else:
                calls[name].append((x.data_ptr(), x.stride(), x.flatten(0, 1).index_select(0, valid)))

        return hook

    handles = [layer.register_forward_pre_hook(record(name)) for name, layer in layers.items()]
    try:
        hidden = be.hidden(batch.ids, batch.attention, depth)
        if not torch.isfinite(hidden).all() or any(len(x) != depth for x in calls.values()):
            raise ValueError("Missing call or nonfinite readout.")
        x = torch.stack([row[2] for history in calls.values() for row in history if row is not None])
        return x.unflatten(0, (-1, depth))
    finally:
        for handle in handles:
            handle.remove()


def identity(model, bench, i, smoke):
    return dict(
        model=model,
        bench=bench,
        i=i,
        smoke=smoke,
        source=sources("history"),
        task=inp.order(model, bench)[i - 1],
        checkpoint=inp.checkpoint(model, bench, inp.BASE, i)[1],
        manifest=inp.sha(Path(inp.config(model, bench).manifest)),
    )


def receipt(model, bench, i, smoke=False):
    path = artifact(model, bench, i, smoke) / "history.json"
    meta = inp.read(path)
    if meta["identity"] != identity(model, bench, i, smoke):
        raise ValueError(f"Stale calibration file at {path}")
    return meta


@torch.no_grad()
def collect(state, model, bench, i, smoke=False):
    start = monotonic()
    path = artifact(model, bench, i, smoke)
    be = state.backend
    restore(state, model, bench, i)
    prior = [p._version for p in be.model.parameters()]
    depth = inp.depth[model]
    rows, encoded = examples(model, bench, i, "calibration", be.tokenizer)
    groups = cal.partition([len(e.ids) for e in encoded], 3072 if model == "ouro" else 2048, 32)
    if smoke:
        groups = (
            [groups[0], max(groups, key=len)]
            if len(groups) > 1 and len(groups[0]) < max(map(len, groups))
            else [groups[0]]
        )
    flat = [j for group in groups for j in group]
    sample = [
        (rows[j]["id"], len(encoded[j].ids) - len(encoded[j].target_ids), len(encoded[j].target_ids))
        for j in flat
    ]
    if len(flat) != len(set(flat)) or (not smoke and len(flat) != 128):
        raise ValueError("Unexpected calibration ordering.")
    perms, audit = derangements(sample, depth - 1, f"{bench}-{i}")
    layers = directions.linears(be)
    width = next(iter(layers.values())).in_features
    shared = model == "ouro"
    keys = list(layers)[:: 2 if shared else 1]
    torch.cuda.reset_peak_memory_stats()

    cache = []

    def replay(accept):
        if cache:
            for lo, hi, host in cache:
                accept(lo, hi, host.to("cuda"))
            return
        lo = 0
        for group in groups:
            batch = training.pack_examples([encoded[j] for j in group], be.tokenizer.pad_token_id, "cuda")
            x = capture(be, batch, depth, layers, shared)
            hi = lo + x.size(2)
            if hi - lo != sum(len(encoded[j].ids) for j in group) or x.size(0) != len(keys):
                raise ValueError("Mismatched token count or shared projection.")
            cache.append((lo, hi, x.cpu()))
            accept(lo, hi, x)
            lo = hi
            del x
        if lo != perms.shape[-1]:
            raise ValueError("Different activation and shuffle observations.")

    try:
        summary, grams = moments(replay, perms, len(keys), width, "cuda")
        cached_bytes = sum(x.numel() * x.element_size() for _, _, x in cache)
        if len(cache) != len(groups):
            raise ValueError("One capture per calibration microbatch is required.")
    finally:
        cache.clear()
    if prior != [p._version for p in be.model.parameters()]:
        raise ValueError("Calibration mutated the anchor.")
    run.write_weights(path / "summary.pt", summary)
    run.write_weights(path / "exact.pt", grams)
    variance = summary["e"].sum(1) / grams["mm"].diagonal(dim1=1, dim2=2).sum(1)
    meta = dict(
        identity=identity(model, bench, i, smoke),
        keys=keys,
        shared=shared,
        samples=len(flat),
        forward_batches=len(groups),
        cached_bytes=cached_bytes,
        ids_sha256=inp.ids_hash([r[0] for r in sample]),
        tokens=perms.shape[-1],
        permutation=audit,
        summary=inp.sha(path / "summary.pt"),
        exact=inp.sha(path / "exact.pt"),
        variance=variance.tolist(),
        peak=torch.cuda.max_memory_allocated(),
        seconds=monotonic() - start,
    )
    run.write_json(path / "history.json", meta)
    worker.log(
        "history",
        m=model,
        b=bench,
        i=i,
        smoke=smoke,
        n=meta["tokens"],
        seconds=meta["seconds"],
        captured=float(variance.mean()),
        peak=meta["peak"],
    )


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
            with lease(path / "history.lock") as claimed:
                if not claimed:
                    continue
                if (path / "history.json").exists():
                    meta = receipt(model, bench, i, args.smoke)
                    for item in ("summary", "exact"):
                        inp.require_digest(path / (item + ".pt"), meta[item])
                    continue
                if state is None:
                    be, evidence = stack.enter_context(cal.runtime(model))
                    state = worker.Checkpoints(be)
                collect(state, model, bench, i, args.smoke)
    worker.log("verified", model=model, runtime=evidence)


if __name__ == "__main__":
    main()
