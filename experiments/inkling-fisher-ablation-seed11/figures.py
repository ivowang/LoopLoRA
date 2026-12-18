"""Render Inkling calibration contrasts with the same scales and conventions as Ouro."""

import argparse
import csv
from importlib import import_module
import json
from math import isclose
from pathlib import Path
from statistics import mean

style = import_module("experiments.refinement-drift-seed11.figures")
REPORT = Path(__file__).resolve().parent / "report"
COMPARE = {"final-fisher": "F(3)", "fisher2": "F(2)", "without-fisher": "No Fisher"}
ARMS = (*COMPARE, style.FOCUS)
NAMES = {"without-fisher": "No Fisher", "final-fisher": "Fisher (3)", "fisher2": "Fisher (2)",
         style.FOCUS: "Fisher (2,3)"}


def check_pairs(group, rows):
    order = group["order"]
    n = len(order)
    targets = {(i, k, a) for i in range(1, n) for k in range(i + 1, n + 1) for a in ARMS}
    for row in rows:
        if row["subset"] != "all":
            continue
        key = int(row["i"]), int(row["k"]), row["arm"]
        if (row["model"] != "inkling" or row["bench"] != group["bench"] or key not in targets
                or row["task"] != order[key[0] - 1]):
            raise ValueError("Unpaired or duplicated old task.")
        targets.remove(key)
    if targets or set(group["arms"]) != set(ARMS) or group["model"] != "inkling":
        raise ValueError("Missing Inkling control or stage pair.")
    for a in ARMS:
        terminal = mean(float(r["R"]) for r in rows if r["subset"] == "all" and r["arm"] == a and int(r["k"]) == n)
        expected = group["arms"][a]["profile"]["all"]["terminal"]["R"]
        if not isclose(terminal, expected, abs_tol=1e-12):
            raise ValueError("Refinement drift in source rows differs from the endpoint table.")
    return style.task_deltas(rows, n, list(COMPARE))


def draw(directory, preview):
    summaries = json.loads((directory / "summary.json").read_bytes())["groups"]
    with (directory / "cells.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for bench in ("trace", "crg"):
        subset = [r for r in rows if r["bench"] == bench]
        check_pairs(summaries[bench], subset)
        groups["inkling-" + bench] = summaries[bench], subset
    style.configure()
    styles = dict(zip(NAMES, style.STYLES.values(), strict=True))
    style.save(style.tasks(groups, model="inkling", comparisons=COMPARE), directory, "tasks", preview)
    style.save(style.first_task(groups, model="inkling", styles=styles, labels=NAMES), directory, "first-task", preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT)
    parser.add_argument("--preview", type=Path)
    options = parser.parse_args()
    draw(options.directory, options.preview)
