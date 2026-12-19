"""Frozen, common-checkpoint calibration. One adjacent task pair per receipt."""

import argparse
from contextlib import contextmanager
import fcntl
from importlib import import_module
from pathlib import Path
from time import monotonic

import torch
from looplora import run, training
from . import inputs as inp
from .directions import KINDS, DRAWS, WIDTH, Q, calibration_batch, leading, linears

worker = import_module("experiments.refinement-drift-seed11.worker")
BUDGET = {"ouro": (6144, 24), "inkling": (2048, 16)}


def partition(lengths, budget, maximum):
    return list(inp.protocol.batches(lengths, budget, maximum))


def validate(data, identity, keys, k):
    if data["identity"] != identity or data["keys"] != keys or set(data["bases"]) != set(KINDS):
        raise ValueError("Different input, basis or projection order.")
    for q in data["bases"].values():
        if q.ndim != 3 or q.size(0) != len(keys) or q.size(2) != k or not torch.allclose(
                q.mT @ q, torch.eye(k, dtype=q.dtype), rtol=1e-9, atol=1e-9):
            raise ValueError("Expected an orthonormal frame at every projection.")


def meta(model, bench, stage):
    task = inp.order(model, bench)[stage-1]
    cfg = inp.config(model, bench)
    return dict(model=model, bench=bench, i=stage, task=task, checkpoint=inp.checkpoint(model, bench, inp.BASE, stage)[1],
                manifest=inp.sha(Path(cfg.manifest)), q=Q, draws=DRAWS, width=WIDTH, depth=cfg.train_depth,
                seed=cfg.seed * 1009 + stage + 7, batch=list(BUDGET[model]),
                source={p.name: inp.sha(p) for p in (Path(__file__), Path(inp.__file__),
                        inp.HERE / "directions.py", Path(worker.__file__))} | {"looplora": run.source_hash()})


def destination(model, bench, i):
    return inp.ROOT / "directions" / f"{model}-{bench}" / f"{i:02}.pt"


def load(model, bench, i, keys):
    path = destination(model, bench, i)
    rec = inp.read(path.with_suffix(".json"))
    identity = meta(model, bench, i)
    if (rec["identity"] != identity or rec["samples"] != 128 or rec["tokens"] <= 0
            or not rec["frozen"] or rec["peak"] > 40 * 2**30):
        raise ValueError("Bad calibration record.")
    data = torch.load(inp.require_digest(path, rec["sha256"]), map_location="cpu", weights_only=True)
    validate(data, identity, keys, Q)
    return data["bases"]


@contextmanager
def runtime(model):
    with worker.runtime(model) as (be, metadata):
        if model == "ouro":
            be.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        be.model.eval()
        if not all(layer.gradient_checkpointing for layer in be.model.model.layers):
            raise ValueError("Expected nonreentrant activation checkpointing.")
        yield be, metadata


def extract(grams, tokens, valid):
    bases, stats = {}, {}
    for key in KINDS:
        gram = grams.pop(key)
        q, vals, trace = leading(gram, Q)
        scale = valid if key == "activation" else tokens * WIDTH * DRAWS
        bases[key] = q.cpu()
        stats[key] = {"trace": (trace / scale).tolist(), "spectrum": (vals / scale).tolist(),
                      "captured": float(vals.sum() / trace.sum())}
        del gram
    return bases, stats


def estimate(be, restore, model, bench, i, *, smoke=False):
    start = monotonic()
    info = meta(model, bench, i)
    task, d = info["task"], info["depth"]
    restore.restore(inp.record(model, bench), i, info["checkpoint"])
    cfg = inp.config(model, bench)
    source = inp.rows(model, bench, task, "calibration")[:cfg.calibration_cap]
    examples = [training.encode_pair(be.tokenizer, row, cfg.max_length) for row in source]
    if len(examples) != 128 or None in examples:
        raise ValueError("Incomplete calibration examples.")
    plan = partition([len(e.ids) for e in examples], *BUDGET[model])
    if smoke:
        # Include both the longest context and a multi-example group.
        plan = [plan[0], max(plan, key=len)] if len(plan) > 1 else plan
        plan = [list(x) for x in dict.fromkeys(map(tuple, plan))]
    versions = [p._version for p in be.model.parameters()]
    keys = list(linears(be))
    torch.cuda.reset_peak_memory_stats()
    grams, tokens, valid = {}, 0, 0
    for n, group in enumerate(plan):
        items = [examples[j] for j in group]
        batch = training.pack_examples(items, be.tokenizer.pad_token_id, "cuda")
        _, (count, observed) = calibration_batch(be, batch, d, info["seed"] + 104729*n, grams)
        if not observed == d * sum(len(x.ids) for x in items) or count != sum(len(x.target_ids) for x in items):
            raise ValueError("Missing valid prompt or target positions.")
        tokens += count
        valid += observed
        torch.cuda.synchronize()
        worker.log("batch", m=model, b=bench, i=i, task=task, n=n+1, batches=len(plan), size=len(group),
                   padded=batch.ids.numel(), tokens=count, seconds=monotonic()-start,
                   memory=round(torch.cuda.max_memory_allocated()/2**30, 2))
    if not smoke:
        referenced = inp.record(model, bench, "ours-rank8")["training"][str(i)]["calibration"]["tokens"]
        if tokens != referenced:
            raise ValueError("Calibration target count differs from the main run.")
    bases, stats = extract(grams, tokens, valid)
    if (versions != [p._version for p in be.model.parameters()]
            or any(p.grad is not None or p.requires_grad for p in be.model.parameters())):
        raise RuntimeError("Frozen weight changed or accumulated a gradient.")
    result = dict(identity=info, keys=keys, bases=bases)
    validate(result, info, keys, Q)
    proof = dict(identity=info, keys=keys, frozen=True, samples=sum(map(len, plan)), groups=plan, tokens=tokens,
                 valid=valid, stats=stats, seconds=monotonic()-start, peak=torch.cuda.max_memory_allocated(),
                 torch=str(torch.__version__))
    path = destination(model, bench, i)
    if smoke:
        path = inp.ROOT / "smoke" / f"{model}-{bench}-{i}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    run.write_weights(path, result)
    run.write_json(path.with_suffix(".json"), proof | dict(sha256=inp.sha(path)))
    worker.log("directions", m=model, b=bench, i=i, task=task, smoke=smoke, seconds=proof["seconds"],
               captured={k: stats[k]["captured"] for k in KINDS}, peak=proof["peak"])


def stages(model, selected):
    keys = [(b, i) for b in inp.BENCH for i in range(1, len(inp.order(model, b)))]
    if not selected:
        return keys
    mapping = {f"{b}-{i}": (b, i) for b, i in keys}
    return [mapping[k] for k in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with runtime(args.model) as (be, evidence):
        state = worker.Checkpoints(be)
        for b, i in stages(args.model, args.pairs):
            path = destination(args.model, b, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not args.smoke and path.with_suffix(".json").is_file():
                    load(args.model, b, i, list(linears(be)))
                    continue
                estimate(be, state, args.model, b, i, smoke=args.smoke)
    worker.log("verified", model=args.model, runtime=evidence)


if __name__ == "__main__":
    main()
