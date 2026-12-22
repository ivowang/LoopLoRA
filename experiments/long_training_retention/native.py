"""Paired, frozen-weight evaluation using the original native motivation decoders."""

from contextlib import contextmanager, nullcontext
import argparse
import json
import os
from pathlib import Path
import time

import torch
from looplora.training import AdapterBank, METHODS
from .catalog import Run, TAGS, digest, prefix, require, sha, tasks


def cells(count):
    """1-based (training stage, evaluated task). The last diagonal is the final cell."""
    yield from ((i, i) for i in range(1, count))
    yield from ((count, i) for i in range(1, count + 1))


@torch.no_grad()
def check_merge(layer, method, item):
    w = layer.base.weight
    if method == "fisher":
        pairs = item["all"]["branches"]
        a = torch.cat([p["a"] for p in pairs], dim=0).to(w.device)
        b = torch.cat([p["b"] for p in pairs], dim=1).to(w.device)
        delta = b @ a
        actual = layer._merged_base
    else:
        delta = torch.zeros_like(w, dtype=torch.float32)
        for a, b in item["updates"]:
            torch.addmm(delta, b.to(w.device), a.to(w.device), out=delta)
        actual = layer.merged_weight if layer.merged_weight is not None else w
    require(torch.equal(actual, (delta + w.float()).to(w.dtype)), "Independent projection check failed")


@contextmanager
def installed(backend, method, weights, depth):
    targets = list(backend.targets())
    old = [getattr(t.parent, t.attribute) for t in targets]
    versions = [layer.weight._version for layer in old]
    adapter = {"fisher": "shared_fisher_lora", "inflora": "inflora"}[method]
    try:
        bank = AdapterBank(backend, METHODS[adapter], depth, 2.0)
        if method == "fisher":
            weights = {k: {"all": dict(v["all"], history=[])} for k, v in weights.items()}
        bank.restore(weights)
        bank.set_folded(True)
        backend.model.eval()
        require(not any(p.requires_grad for p in backend.model.parameters()), "Unfrozen model")
        for name, layer in bank.layers.items():
            check_merge(layer, method, weights[name])
        yield bank
    finally:
        for t, layer in zip(targets, old, strict=True):
            setattr(t.parent, t.attribute, layer)
        require([layer.weight._version for layer in old] == versions, "Frozen base changed")


def process(backend, ev, opts, run, dev, selected):
    from experiments.ouro_crg_full_sft.common import write, lock

    names = tasks(opts.source, run.tag)
    weights, shapes, ref = run.verified(opts.source, opts.storage)
    depth = ev.settings(run.tag)[3]
    require(tuple(ev.settings(run.tag)[2]) == names, "Task order")
    proof = digest(ref)
    root = opts.output / run.slug
    code = digest(ev.code_id())
    for k in sorted({k for k, i in selected}):
        folder = root / f"stage-{k:02d}"
        state = prefix(weights, shapes[k - 1])
        with lock(folder / "worker.lock"), installed(backend, run.method, state, depth) as bank:
            key = ev.projection_key(backend, bank, run.method == "fisher")
            for stage, i in selected:
                if stage != k:
                    continue
                task = names[i - 1]
                rows = dev[i - 1]
                src = dict(
                    tag=run.tag,
                    method=run.method,
                    budget=run.budget,
                    k=k,
                    position=i,
                    step=ref["steps"][k - 1],
                    task=task,
                    depth=depth,
                    kind="primary",
                    model=ref["model"],
                    history=ref["hashes"][k - 1],
                    ids=digest([r["id"] for r in rows]),
                    decoder=code,
                    cap=ev.EVAL_TOKENS[task],
                    study=proof,
                )
                meta = folder / f"{task}.json"
                if not meta.exists():
                    print("start", run.slug, k, task, flush=True)
                    torch.cuda.reset_peak_memory_stats()
                    tic = time.monotonic()
                    items, extra = ev.generate(run.tag, backend, src, rows, folder, proof)
                    texts = [x["prediction"] for x in items]
                    score = ev.score_task(task, texts, rows)
                    out = folder / f"{task}.jsonl.gz"
                    ev.ink.save_gzip(
                        out, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in items)
                    )
                    write(
                        meta,
                        dict(
                            extra,
                            source=src,
                            projection_sha256=key,
                            rows=len(rows),
                            score=score,
                            texts=digest(texts),
                            rows_sha256=digest(items),
                            elapsed=time.monotonic() - tic,
                            sha256=sha(out),
                            gpu=str(torch.cuda.get_device_properties(0).uuid),
                            hardware=torch.cuda.get_device_name(0),
                            torch=str(torch.__version__),
                            peak=torch.cuda.max_memory_allocated(),
                            runner=sha(__file__),
                        ),
                    )
                result, items = ev.verified(folder, src, rows, proof)
                require(result["projection_sha256"] == key, "Stale projection")
                print(
                    "verified",
                    run.slug,
                    k,
                    task,
                    len(items),
                    round(result["score"] * 100, 5),
                    round(result["elapsed"], 2),
                    time.strftime("%H:%M:%S"),
                    flush=True,
                )
        del bank


def main():
    from experiments.inflora_scaling import evaluate as ev
    from experiments.inflora_scaling.report import decoder
    from experiments.ouro_crg_full_sft.common import lock

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--storage", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--positions", nargs="+", type=int)
    cli.add_argument("--part", choices=("both", "acquisition", "final"), default="both")
    cli.add_argument("--tag", choices=TAGS, required=True)
    cli.add_argument("--jobs", nargs="+", required=True, help="e.g. fisher/64000 fisher/256000 inflora/4000")
    opts = cli.parse_args()
    tag = opts.tag
    n = len(tasks(opts.source, tag))
    require(
        ev.REPO.resolve() == opts.source.resolve() and decoder() == digest(ev.code_id()),
        "Wrong native source",
    )
    selected = [
        (k, i)
        for k, i in cells(n)
        if (opts.positions is None or i in opts.positions)
        and (opts.part == "both" or (k == n) == (opts.part == "final"))
    ]
    require(
        selected and (opts.positions is None or set(opts.positions) <= set(range(1, n + 1))), "Task position"
    )
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(gpu in ("0", "1", "2", "3"), "One of the four study devices required")
    with lock(opts.output / "devices" / gpu):
        dev = ev.inputs(tag, "dev")
        backend = ev.initialize(tag)
        backend.model.eval()
        if tag == "inkling-trace":
            ev.stage_vocabulary(backend)
        if tag.startswith("ouro"):
            ev.ouro.validate_model(backend)
        with ev.ink.native(backend) if tag.startswith("inkling") else nullcontext():
            for job in opts.jobs:
                method, budget = job.split("/")
                require(method in {"fisher", "inflora"}, "Unknown approach")
                run = Run(method, tag, int(budget))
                process(backend, ev, opts, run, dev, selected)


if __name__ == "__main__":
    main()
