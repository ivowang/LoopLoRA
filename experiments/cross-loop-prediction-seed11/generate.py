"""One native greedy decode per matched fold and question, plus a fresh zero control."""

from argparse import ArgumentParser
from importlib import import_module
from importlib.metadata import version
from math import isfinite
from time import monotonic

import numpy as np
import torch

from .common import PRIOR, artifact, cal, inp, lease, op, run, sources, worker
from . import evaluate as ev, probes
from .decode import Decoder
from .mechanism import PRIMARY

native = import_module(PRIOR + "generate")
ARMS = ("zero", "state", "paired", "diff", "shuffle", "current", "all")


def guard(model, bench):
    i = 3 if bench == "trace" else 1
    path = artifact(model, bench, i, True)
    receipt = inp.read(path / "preflight.json")
    inp.require_digest(path / "continuations.json", receipt["parity"])
    src = sources(
        "history", "probes", "cache", "cache_ouro", "decode", "preflight", "continuations", "evaluate"
    ) | {"looplora": run.source_hash()}
    if (receipt["model"], receipt["bench"], receipt["i"], receipt["depth"], receipt["source"]) != (
        model,
        bench,
        i,
        inp.depth[model],
        src,
    ):
        raise ValueError("Preflight signature mismatch.")
    meta = inp.read(path / "probes.json")
    if receipt["anchor"] != meta["identity"]["old"] or receipt["probes"] != meta["sha256"]:
        raise ValueError("Preflight anchor mismatch.")
    metrics = receipt["metrics"]
    if not metrics["chunked_prefill"]["enabled"] or not all(
        metrics["live"][arm]["exact"] and metrics["worker"][arm]["exact"] for arm in ("paired", "all", "diff")
    ):
        raise ValueError("Missing exact native checks.")
    return inp.sha(path / "preflight.json"), receipt["vllm"]


def scales(item, name, anchor):
    matches = item["matches"]
    if (
        item["name"] != name
        or name not in PRIMARY
        or item["anchor"] != anchor
        or [x["fold"] for x in matches] != list(range(4))
    ):
        raise ValueError("Mismatched dose, arm, fold, or anchor.")
    alphas = [x["alpha"] for x in matches]
    if any(a is not None and (not isfinite(a) or not 0 <= a <= 2) for a in alphas):
        raise ValueError("Invalid probe scale.")
    return alphas


def decode_panel(decoder, rows, fold, probe, alphas):
    if sum(map(len, rows.values())) != len(fold) or len(alphas) != 4 or set(fold) != {0, 1, 2, 3}:
        raise ValueError("Unexpected fold dimensions.")
    raw = [None] * len(fold)
    for f, a in enumerate(alphas):
        if a is None:
            continue
        decoder.set_probe(probe if a else None, a)
        start = 0
        for task, examples in rows.items():
            indices = np.flatnonzero(fold[start : start + len(examples)] == f)
            selected = [examples[j] for j in indices]
            if not selected:
                raise ValueError("Missing task in this fold.")
            text, reasons = decoder.predict(selected, task)
            for j, entry in zip(indices, native.records(selected, text, reasons), strict=True):
                raw[start + j] = entry
            start += len(examples)
    return raw


def grade(rows, fold, alphas, raw):
    if len(raw) != len(fold) or sum(map(len, rows.values())) != len(fold):
        raise ValueError("Missing generated records.")
    values = np.full(len(fold), np.nan)
    start = 0
    points = {}
    for task, examples in rows.items():
        end = start + len(examples)
        valid = []
        for j, row in enumerate(examples, start):
            if (alphas[fold[j]] is None) != (raw[j] is None) or (
                raw[j] is not None and raw[j]["id"] != row["id"]
            ):
                raise ValueError("Unmatched or reordered prompt.")
            if raw[j] is not None:
                valid.append(j)
        if valid:
            values[valid], points[task] = native.score(
                task, [examples[j - start] for j in valid], [raw[j] for j in valid]
            )
        start = end
    return values, points


def inputs(pair, path, tokenizer=None):
    identity = ev.identity(pair, False, path)
    anchor = ev.saved(path / "anchor.json", identity)
    inp.require_digest(path / "activation.npz", anchor["activation"])
    rows = {}
    for t in pair.order[: pair.k]:
        if tokenizer is not None:
            rows[t] = inp.panel(pair.model, pair.bench, t, tokenizer)[0]
        else:
            by_id = {x["id"]: x for x in inp.rows(pair.model, pair.bench, t, "dev")}
            rows[t] = [by_id[k] for k in inp.read(inp.ROOT / f"panel-{pair.bench}.json")["tasks"][t]["ids"]]
    ids = [r["id"] for task_rows in rows.values() for r in task_rows]
    labels = np.repeat(np.arange(len(rows)), list(map(len, rows.values())))
    with np.load(path / "anchor.npz") as data:
        fold = data["fold"]
        if (
            anchor["tasks"] != list(rows)
            or anchor["ids"] != ids
            or anchor["keys"] != pair.keys
            or not np.array_equal(labels, data["task"])
            or not np.array_equal(fold, ev.folds_for(ids, labels))
        ):
            raise ValueError("Unpaired teacher-forced and generated panels.")
    return rows, fold, identity


def replay(task, fold, rec, arr):
    """Recompute old-only brackets and selection. No new-task value enters a choice."""
    kl = arr["kl"]
    if (
        tuple(rec["grid"]) != ev.GRID
        or kl.shape != (len(ev.GRID), len(task))
        or arr["gain"].shape != kl.shape
        or not np.isfinite(kl).all()
        or not np.isfinite(arr["gain"]).all()
        or np.any(kl < -1e-11)
        or len(rec["matches"]) != 4
    ):
        raise ValueError("Invalid primary grid.")
    for i, m in enumerate(rec["matches"]):
        curve = [ev.cost(y, task, fold, i) for y in kl]
        if (
            m["fold"] != i
            or not np.allclose(curve, m["curve"], rtol=1e-12, atol=1e-14)
            or m["nonmonotone"] != bool((np.diff(curve) < 0).any())
        ):
            raise ValueError("Fold mismatch.")
        bracket = ev.crossing(curve, ev.TARGET)
        for key in ("held_kl", "held_gain"):
            y = arr[key][fold == i]
            if not (np.isnan(y).all() if bracket is None else np.isfinite(y).all()):
                raise ValueError("Missing or spurious held observations.")
        trials = m["trials"]
        if bracket is None:
            if m["alpha"] is not None or trials or "achieved" in m:
                raise ValueError("Unexpected extrapolation.")
            continue
        j, x = bracket
        left, right = ev.GRID[j : j + 2]
        candidates = []
        if not 1 <= len(trials) <= 5:
            raise ValueError("Invalid trial count.")
        for t, (a, b) in enumerate(trials):
            if abs(a - x) > 1e-12 or not isfinite(a + b) or b < 0:
                raise ValueError("Inconsistent old-side trial.")
            candidates.append((a, b))
            done = abs(b - ev.TARGET) <= 0.025 * ev.TARGET or t == 4
            if done != (t + 1 == len(trials)):
                raise ValueError("Invalid stopping point.")
            if b < ev.TARGET:
                left = a
            else:
                right = a
            x = (left + right) * 0.5
        candidates.extend((ev.GRID[k], curve[k]) for k in (j, j + 1))
        selected = min(candidates, key=lambda xy: abs(xy[1] - ev.TARGET))
        if (m["alpha"], m.get("achieved")) != selected:
            raise ValueError("Dose differs from old-fold minimum error.")


def generation_id(path, name, identity, proof):
    anchor = inp.sha(path / "anchor.json")
    alphas = [0.0] * 4
    digest = None
    if name != "zero":
        curve = path / f"tf-{name}.json"
        item = ev.saved(curve, identity)
        digest = inp.sha(curve)
        alphas = scales(item, name, anchor)
        with np.load(path / "anchor.npz") as labels, np.load(curve.with_suffix(".npz")) as arr:
            replay(labels["task"], labels["fold"], item, arr)
    return dict(
        name=name,
        anchor=anchor,
        preflight=proof[0],
        version=proof[1],
        source=sources("generate") | {"native": inp.sha(inp.HERE / "generate.py")},
        curve=digest,
        alphas=alphas,
    )


def validated(path, name, signature, rows, fold):
    out = path / f"gen-{name}.json"
    raw = path / "predictions" / (name + ".json")
    meta = ev.saved(out, signature)
    inp.require_digest(raw, meta["raw"])
    values, points = grade(rows, fold, signature["alphas"], inp.read(raw))
    with np.load(out.with_suffix(".npz")) as arr:
        if not np.array_equal(values, arr["score"], equal_nan=True) or meta["tasks"] != points:
            raise ValueError("Prediction rescore failed.")
    return values


def process(engine, pair, names):
    proof = guard(pair.model, pair.bench)
    if version("vllm") != proof[1]:
        raise ValueError("Use the vLLM from the verified engine.")
    config = inp.config(pair.model, pair.bench)
    fields = (
        *run.EVALUATOR_SETTINGS,
        "max_length",
        "train_depth",
        "model",
        "dtype",
        "cache_dir",
        "method",
        "rank",
        "half_life",
        "continuation",
        "eval_batch",
        "max_new_tokens",
    )
    if any(getattr(engine.config, k) != getattr(config, k) for k in fields):
        raise ValueError("Changed native generation config.")
    path = artifact(pair.model, pair.bench, pair.i)
    rows, fold, identity = inputs(pair, path, engine.tokenizer)
    bank, _ = probes.load(pair)
    engine.anchor(pair.old)
    (path / "predictions").mkdir(exist_ok=True)
    for name in names:
        out = path / f"gen-{name}.json"
        with lease(out.with_suffix(".lock")) as own:
            if not own:
                continue
            sig = generation_id(path, name, identity, proof)
            if out.exists():
                validated(path, name, sig, rows, fold)
                continue
            start = monotonic()
            raw = decode_panel(engine, rows, fold, bank.get(name), sig["alphas"])
            values, points = grade(rows, fold, sig["alphas"], raw)
            dest = path / "predictions" / (name + ".json")
            run.write_json(dest, raw)
            ev.save_npz(out.with_suffix(".npz"), score=values)
            seconds = monotonic() - start
            run.write_json(
                out,
                dict(
                    identity=sig,
                    raw=inp.sha(dest),
                    arrays=inp.sha(out.with_suffix(".npz")),
                    tasks=points,
                    seconds=seconds,
                ),
            )
            validated(path, name, sig, rows, fold)
            worker.log(
                "generated",
                m=pair.model,
                b=pair.bench,
                i=pair.i,
                arm=name,
                seconds=seconds,
                answers=int(np.isfinite(values).sum()),
            )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", choices=inp.MODELS)
    p.add_argument("pairs", nargs="*")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    engine = None
    for b, i in cal.stages(args.model, args.pairs):
        guard(args.model, b)
        if engine is None:
            engine = Decoder(args.model, b)
            torch.set_num_threads(1)
        process(engine, op.Pair(args.model, b, i, i + 1), args.arms)
    worker.log("verified", model=args.model)


if __name__ == "__main__":
    main()
