"""Lightweight manuscript validation from the checked-in files, without model weights or a GPU."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from looplora.metrics import summarize_depth

REPORT = Path(__file__).resolve().parent / "report"
LABELS = {"wm": "Ours", "wm-lora": "Ours + LoRA", "wm-inflora": "Ours + InfLoRA"}
SIZES = {"ouro": (4, 2048, 256, 48), "inkling": (3, 2304, 120, 24)}


def _read(path):
    return json.loads(path.read_bytes())


def _baseline(model, bench, adapter):
    root = REPORT.parents[1]
    if (model, bench) == ("ouro", "crg"):
        data = _read(root / "trace-crg-shared-fisher-seed11/report/summary.json")["benchmarks"]["crg"]
        return data, data["methods"][adapter], data["frozen_reference"]["scores"]
    data = _read(root / f"trace-native-ce-seed11/report/{model}-{bench}/{adapter}.json")
    return data, data["run"], data["frozen_scores"]


def validate(model, bench, arm, doc):
    depth, hidden, width, count = SIZES[model]
    cfg = doc["config"]
    native = cfg["native_recipe"]
    adapter = "inflora" if arm == "wm-inflora" else "lora"
    baseline, ref, frozen = _baseline(model, bench, adapter)
    checksum = sha256(json.dumps(ref, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (arm not in LABELS or (model, bench, arm) != (doc["model"], doc["benchmark"], doc["arm"])
            or cfg["arm"] != arm or cfg["benchmark"] != bench or cfg["order"] != baseline["order"]
            or doc["order"] != baseline["order"] or doc["frozen"] != frozen or cfg["baseline_sha256"] != checksum
            or cfg["hidden"] != hidden or cfg["width"] != width or cfg["controller_lr"] != .0003
            or cfg["radius"] != .02 or cfg["qv"] != (None if arm == "wm" else adapter)):
        raise ValueError("Mismatched trajectory, controller or frozen reference.")
    expected = {"model": model, "rank": 8, "train_depth": depth, "seed": 11, "auxiliary_depth_weight": 0.,
                "method": adapter, "eval_split": "test", "eval_backend": "vllm", "eval_cap": 0,
                "stage_limit": 0, "full_task_grid": True, "epochs": 5 if bench == "trace" else 3}
    if any(native[k] != v for k, v in expected.items()):
        raise ValueError("Changed terminal supervision, backbone, adapter or population.")
    tasks = doc["order"]
    stages = {str(i+1) for i in range(len(tasks))}
    if any(set(doc[field]) != stages for field in ("stages", "matrix", "regraded")):
        raise ValueError("Incomplete trajectory.")
    total = 0
    for i, task in enumerate(tasks, 1):
        key = str(i)
        row, stage = doc["matrix"][key], doc["stages"][key]
        log = stage["training"]
        checks = ("updates", "tokens", "padded_tokens", "train_examples", "example_exposures")
        if (log["task"] != task or any(log[k] != ref["training"][key][k] for k in checks)
                or stage["verified_qv"] != (0 if arm == "wm" else count)
                or not 0 <= log["projected"] <= log["updates"]
                or not 0 <= log["max_history_rms"] <= cfg["radius"]
                or len(stage["drift"]["rms_by_task"]) != i
                or not math.isclose(math.hypot(*stage["drift"]["rms_by_task"]),
                                    log["end_history_rms"], abs_tol=1e-7)):
            raise ValueError("Unmatched stage, adapter, projection budget or token count.")
        if any(set(x) != set(tasks) for x in (row, doc["regraded"][key], stage["inference"])):
            raise ValueError("Missing item audit or inference records.")
        for name in tasks:
            cell = row[name]
            n = baseline["samples"][name]["count"]
            if (cell["count"] != n or cell["ids_sha256"] != baseline["samples"][name]["ids_sha256"]
                    or doc["regraded"][key][name]["count"] != n or stage["inference"][name]["reached"] != n
                    or stage["inference"][name]["requests"] != n or not 0 <= cell["score"] <= 1
                    or bench == "crg" and cell["score"] != cell["correct"]/n):
                raise ValueError("Test panel or deployed prompt coverage differs.")
            total += n
    if total != doc["predictions"] or total != (62352 if bench == "trace" else 40000):
        raise ValueError("Prediction volume changed.")
    scores = {"0": frozen, **doc["matrix"]}
    metrics = summarize_depth({k: {str(depth): v} for k, v in scores.items()}, tasks, depth)
    if (any(not math.isclose(metrics[k], doc["metrics"][k], abs_tol=1e-12, rel_tol=0.) for k in
            ("average", "immediate", "acquisition", "bwt", "forward_transfer"))
            or doc["metrics"]["per_task"] != metrics["per_task"]):
        raise ValueError("Summary differs from recomputed matrix scores.")
    return metrics


def published(key, arm):
    model, bench = key.split("_")
    folder = REPORT / f"{model}-{bench}"
    path = folder / f"{arm}.json"
    page = path.with_suffix(".md")
    log = folder / f"{arm}-training.csv"
    if not page.is_file() or not path.is_file() or not log.is_file():
        raise ValueError(f"Missing matrix, results or training logs for {key}/{arm}.")
    doc = _read(path)
    stats = validate(model, bench, arm, doc)
    with log.open(encoding="utf-8", newline="") as f:
        actual = [(int(v["stage"]), int(v["update"]), int(v["optimizer_update"])) for v in csv.DictReader(f)]
    step, expected = 0, []
    for i, _ in enumerate(doc["order"], 1):
        updates = doc["stages"][str(i)]["training"]["updates"]
        expected.extend((i, n, step+n) for n in [1, *range(10, updates+1, 10)])
        step += updates
    if actual != expected:
        raise ValueError(f"Incomplete training log for {key}/{arm}.")
    return stats, "../" + page.relative_to(REPORT.parents[2]).as_posix()


def control_metrics(bench, adapter, doc):
    baseline, ref, frozen = _baseline("ouro", bench, adapter)
    tasks = baseline["order"]
    stages = {str(i + 1) for i in range(len(tasks))}
    if doc["order"] != tasks or set(doc["bindings"]) != stages or set(doc["matrix"]) != stages:
        raise ValueError("Incomplete execution-mode control.")
    for key, row in doc["matrix"].items():
        binding = doc["bindings"][key]
        if (binding["checkpoint"] != ref["artifacts"]["checkpoints"][key]["sha256"]
                or any(len(bytes.fromhex(binding[field])) != 32 for field in ("weights", "stage"))
                or set(row) != set(tasks)):
            raise ValueError("Unmatched eager checkpoint or test grid.")
        for task, cell in row.items():
            if (not 0 <= cell["score"] <= 1 or any(cell[k] != baseline["samples"][task][k]
                                                    for k in ("count", "ids_sha256"))
                    or bench == "crg" and cell["score"] != cell["correct"] / cell["count"]):
                raise ValueError("Different test panel in the execution-mode control.")
    scores = {"0": frozen, **doc["matrix"]}
    metrics = summarize_depth({k: {"4": row} for k, row in scores.items()}, tasks, 4)
    if metrics != doc["metrics"]:
        raise ValueError("Incorrect execution-mode summary.")
    return metrics


def _rows(name, keys):
    with (REPORT / name).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(row[k] for k in keys): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate entries in {name}.")
    return indexed


def _compare(row, expected):
    for k, value in expected.items():
        if isinstance(value, float):
            if math.isclose(float(row[k]), value, rel_tol=0, abs_tol=1e-10):
                continue
        elif row[k] == str(value):
            continue
        raise ValueError(f"Published CSV value differs for {k}.")


def check():
    """Recompute all stage metrics and the eight paired contrasts from the portable archive."""
    keys = ("model", "benchmark", "arm")
    results = _rows("results.csv", keys)
    grid = _rows("cells.csv", (*keys, "stage", "evaluated"))
    pairs = _rows("matched.csv", ("model", "benchmark", "adapter"))
    counts = {"trajectories": len(results), "stages": 0, "cells": len(grid), "predictions": 0,
              "optimizer_steps": 0, "target_tokens": 0, "eager_predictions": 0, "comparisons": len(pairs)}
    for model in SIZES:
        for bench in ("trace", "crg"):
            for arm, label in LABELS.items():
                stats, _ = published(f"{model}_{bench}", arm)
                doc = _read(REPORT / f"{model}-{bench}/{arm}.json")
                n = len(doc["order"])
                training = [v["training"] for v in doc["stages"].values()]
                steps = sum(v["updates"] for v in training)
                tokens = sum(v["tokens"] for v in training)
                counts["optimizer_steps"] += steps
                counts["target_tokens"] += tokens
                counts["predictions"] += doc["predictions"]
                counts["stages"] += n
                row = results.pop((model, bench, arm))
                _compare(row, {"method": label, "qv_rank": "" if arm == "wm" else 8, "seed": 11,
                               "depth": SIZES[model][0], "matrix": f"{model}-{bench}/{arm}.md",
                               "updates": steps, "target_tokens": tokens, "predictions": doc["predictions"],
                               "trainable": max(v["trainable_parameters"] for v in training),
                               **{k: stats[k] * 100 for k in ("average", "immediate", "acquisition", "bwt",
                                                              "forward_transfer")}})
                for stage, data in doc["matrix"].items():
                    for task, cell in data.items():
                        _compare(grid.pop((model, bench, arm, stage, task)),
                                 {"trained": doc["order"][int(stage)-1], "score_pct": cell["score"] * 100,
                                  **{k: cell[k] for k in ("ids_sha256", "predictions_sha256", "count")}})
                if arm == "wm":
                    continue
                adapter = arm.removeprefix("wm-")
                original = _baseline(model, bench, adapter)[1]["metrics"]
                base = original
                if model == "ouro":
                    replay = _read(REPORT / "ouro-eager" / f"{bench}-{adapter}.json")
                    base = control_metrics(bench, adapter, replay)
                    counts["eager_predictions"] += sum(v["count"] for r in replay["matrix"].values()
                                                       for v in r.values())
                delta = {k: 100 * (stats[k] - base[k]) for k in ("average", "immediate", "bwt")}
                _compare(pairs.pop((model, bench, adapter)),
                         {"archive": 100 * original["average"], "eager_control": 100 * base["average"],
                          "joint": 100 * stats["average"], "final_delta": delta["average"],
                          "immediate_delta": delta["immediate"], "bwt_delta": delta["bwt"],
                          "subsequent": delta["average"] - delta["immediate"],
                          "execution_delta": 100 * (base["average"] - original["average"]),
                          "archive_delta": 100 * (stats["average"] - original["average"])})
    if results or grid or pairs:
        raise ValueError("Unexpected rows in the published tables.")
    return counts


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
