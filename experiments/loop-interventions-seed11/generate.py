"""Primary greedy-generation check using the same saved folds as the native readout study."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from looplora import deferred, run
from looplora.scoring import score_task
from . import evaluate as ev
from . import inputs as inp
from . import updates as op


def records(rows, text, reasons):
    if not len(rows) == len(text) == len(reasons) or set(reasons) - {"stop", "length"}:
        raise ValueError("Missing or unfinished completions.")
    return [dict(id=row["id"], prediction=pred, finish_reason=reason)
            for row, pred, reason in zip(rows, text, reasons, strict=True)]


def score(task, rows, items):
    if not rows or [x["id"] for x in items] != [x["id"] for x in rows]:
        raise ValueError("Generation order differs from the paired panel.")
    text = [x["prediction"] for x in items]
    if records(rows, text, [x["finish_reason"] for x in items]) != items:
        raise ValueError("Invalid predicted record.")
    point = run.measured_score(task, rows, text)
    values = np.asarray([score_task(task, [p], [x]) for x, p in zip(rows, text, strict=True)], dtype=np.float64)
    if not np.isclose(values.mean(), point["score"], rtol=0, atol=1e-11) or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Incorrect per-question score or task aggregate.")
    return values, point


def inventory(model):
    specs = ev.conditions(model, "primary")
    return specs | {"repeat-raw": specs["raw"], "repeat-zero": specs["zero"]}


def identity(pair):
    return ev.identity(pair, __file__) | {"editor": inp.sha(Path(ev.__file__))}


def compare_hashes(pair, name, value):
    original = name.removeprefix("repeat-")
    path = ev.directory(pair) / f"{original}.json"
    if path.is_file() and inp.read(path)["factors"] != value:
        raise ValueError("Different intervention in teacher forcing and generation.")


def generate(engine, pair, todo, path, meta):
    cfg = engine.config
    check = inp.config(pair.model, pair.bench)
    fields = (*run.EVALUATOR_SETTINGS, "max_length", "max_new_tokens", "train_depth", "method", "eval_batch",
              "model", "rank", "dtype", "cache_dir", "half_life", "continuation")
    if any(getattr(cfg, k) != getattr(check, k) for k in fields):
        raise ValueError("Incompatible native vLLM configuration.")
    editor = ev.Editor(pair)
    tasks = {task: inp.panel(pair.model, pair.bench, task, engine.tokenizer)[0] for task in pair.tasks}
    for name, spec in todo.items():
        start = monotonic()
        bank = editor.prepare(spec)
        sha = op.factor_hash(bank)
        compare_hashes(pair, name, sha)
        engine.restore(bank)
        entries, points, samples = {}, {}, {}
        for task, rows in tasks.items():
            text, reasons = engine.predict_details(rows, pair.depth, task)
            entries[task] = records(rows, text, reasons)
            samples[task], points[task] = score(task, rows, entries[task])
        out = path / f"{name}.json"
        raw = path / "predictions" / out.name
        raw.parent.mkdir(exist_ok=True, parents=True)
        run.write_json(raw, entries)
        ev.store(out, ev.marker(meta, name), samples, factors=sha, spec=spec, tasks=points, version=version("vllm"),
                 seconds=monotonic()-start, predictions=inp.sha(raw))
        ev.worker.log("generated", m=pair.model, b=pair.bench, i=pair.i, name=name,
                      scores=[p["score"] for p in points.values()], seconds=monotonic()-start)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    engine = None
    for bench, i in ev.stages(args.model, args.pairs):
        pair = op.Pair(args.model, bench, i, i+1)
        path = ev.directory(pair, "generation")
        with ev.lease(path) as claimed:
            if not claimed:
                continue
            meta = identity(pair)
            todo = {name: spec for name, spec in inventory(pair.model).items()
                    if not ev.saved(path / f"{name}.json", ev.marker(meta, name))}
            if not todo:
                continue
            if engine is None:
                engine = deferred._vllm_backend(inp.config(args.model, bench), pair.depth, len(pair.order))
                torch.set_num_threads(1)
            generate(engine, pair, todo, path, meta)


if __name__ == "__main__":
    main()
