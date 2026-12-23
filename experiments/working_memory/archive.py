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
