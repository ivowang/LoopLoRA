"""Export 72 published trajectories once each, including old-task drift where measured."""

import argparse
import csv
from importlib import import_module
import io
import json
from math import isclose
from pathlib import Path
from statistics import mean

from looplora.metrics import summarize_depth


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/results.csv"
DRIFT = tuple(ROOT / "experiments" / f"{name}-seed11/report/cells.csv"
              for name in ("refinement-drift", "inkling-fisher-ablation", "fisher-paths"))
TRAJECTORY = import_module("experiments.trace-native-ce-seed11.trajectory")
PATHS = {"final-local": "Final Local", "multi-local": "Multi-depth Local", "prediction-only": "Prediction-only"}
SCORES = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


def drift_cells(files):
    """Repeated references in the three studies have to agree before deduplication."""
    cells = {}
    for path in files:
        with path.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["subset"] != "all":
                    continue
                run = row["model"], row["bench"], row["arm"]
                pair = int(row["i"]), int(row["k"])
                last = "L4" if row["model"] == "ouro" else "L3"
                point = (row["task"], *(float(row[k]) for k in ("acquired", "score", "M", "R", last)))
                if cells.setdefault(run, {}).setdefault(pair, point) != point:
                    raise ValueError(f"Conflicting drift measurements for {run}, {pair}.")
    return cells


def endpoint(cells, metrics, order):
    tasks = metrics["per_task"]
    n = len(order)
    if set(order) != set(tasks) or len(tasks) != n:
        raise ValueError("Unexpected test task set.")
    if set(cells) != {(i, k) for i in range(1, n) for k in range(i + 1, n + 1)}:
        raise ValueError("Incomplete old-task drift matrix.")
    terminal = [cells[i, n] for i in range(1, n)]
    for task, (observed, acquired, final, *_) in zip(order[:-1], terminal, strict=True):
        if (observed != task or not isclose(acquired, 100 * tasks[task]["acquired"], abs_tol=1e-9)
                or not isclose(final, 100 * tasks[task]["final"], abs_tol=1e-9)):
            raise ValueError(f"Drift cells and trajectory scores disagree for {task}.")
    return [1000 * mean(point[j] for point in terminal) for j in (3, 4, 5)]


def path_control(model, bench, depth, arm, order):
    path = DRIFT[-1].parent / f"{model}-{bench}" / f"{arm}.json"
    doc = json.loads(path.read_bytes())
    run = doc["run"]
    expected = {"model": model, "rank": 8, "seed": 11, "train_depth": depth,
                "auxiliary_depth_weight": 0, "method": "shared_fisher_lora"}
    estimator = run["estimator"]
    readouts = [depth] if arm == "final-local" else list(range(2, depth + 1))
    if ((doc["model"], doc["benchmark"], doc["arm"]) != (model, bench, arm)
            or any(run["config"][k] != v for k, v in expected.items()) or doc["order"] != order
            or estimator["estimator"] != arm or estimator["depths"] != readouts
            or estimator["calls_with_probe"] != ("all" if arm == "prediction-only" else "readout_only")):
        raise ValueError(f"Mismatched path control in {path}.")
    scores = {"0": doc["frozen_scores"], **run["matrix"]}
    metrics = summarize_depth({k: {str(depth): row} for k, row in scores.items()}, doc["order"], depth)
    if any(metrics[k] != run["metrics"][k] for k in SCORES):
        raise ValueError(f"Incorrect scores in {path}.")
    return metrics, path.with_suffix(".md").relative_to(ROOT).as_posix()


def render():
    cells = drift_cells(DRIFT)
    reference = TRAJECTORY.INK.BASE.archive()
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["model", "benchmark", "role", "method", "lora_rank", "seed", "depth",
                     "final", "immediate", "acquisition", "bwt", "fwt", "prediction_mnat",
                     "refinement_mnat", "terminal_kl_mnat", "archive_key", "matrix"])
    for key, bench, depth, title in TRAJECTORY.compare.COLUMNS:
        model = key.split("_")[0]
        order = reference[bench]["order"]
        controls = ("without-fisher", "fisher24" if model == "ouro" else "fisher2")
        roles = dict.fromkeys(TRAJECTORY.compare.TABLE_METHODS, "baseline")
        roles["ours-rank32"] = "capacity"
        roles.update({"wm": "ours", "wm-lora": "combination", "wm-inflora": "combination"})
        roles.update(dict.fromkeys(controls, "readout_control"))
        roles.update(dict.fromkeys(PATHS, "path_control"))
        roles["lora-mixed"] = "offline"
        for arm, role in roles.items():
            if arm in PATHS:
                metrics, matrix = path_control(model, bench, depth, arm, order)
                label = PATHS[arm]
            else:
                metrics, address = TRAJECTORY.published(key, arm)
                if metrics is None:
                    raise ValueError(f"Missing trajectory for {key}/{arm}.")
                matrix = address.removeprefix("../")
                label = {"without-fisher": "No Fisher", "lora-mixed": "LoRA + mixed training"}.get(arm)
                label = label or TRAJECTORY.working_memory.LABELS.get(arm) or TRAJECTORY.LABELS[arm].split("（")[0]
            rank = "" if arm == "wm" or arm.endswith("-prompt") else (32 if arm == "ours-rank32" else 8)
            values = ([100 * metrics["average"]] + [None] * 4 if role == "offline"
                      else [100 * metrics[k] for k in SCORES])
            drift = ([None] * 3 if role in ("offline", "ours", "combination")
                     else endpoint(cells.pop((model, bench, arm)), metrics, order))
            writer.writerow([title.split()[0], bench.upper(), role, label, rank, 11, depth,
                             *("" if v is None else f"{v:.6f}" for v in values + drift), arm, matrix])
    if cells:
        raise ValueError(f"Unmatched drift records: {sorted(cells)}")
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the existing index without writing.")
    args = parser.parse_args()
    text = render()
    if args.check:
        if OUTPUT.read_text(encoding="utf8") != text:
            raise ValueError(f"Stale index: {OUTPUT}")
    else:
        OUTPUT.write_text(text, encoding="utf8")
