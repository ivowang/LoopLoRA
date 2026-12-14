"""Consolidate the four audited native-final comparisons for the manuscript."""

import argparse
from importlib import import_module
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.report import _table
from looplora.run import dataset_hash, write_json


ARCHIVE_REPORT = import_module("experiments.trace-crg-seven-methods-seed11.report")
BASE = Path("/data0/ziyi/looplora")
BUNDLE = Path(__file__).resolve().parent
METHODS = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt", "ours-rank8", "ours-rank32")
LABELS = ARCHIVE_REPORT.LABELS | {"ours-rank8": "Ours（秩 8）", "ours-rank32": "Ours（秩 32）"}
COLUMNS = (
    ("ouro_trace", "trace", 4, "Ouro TRACE OP"),
    ("ouro_crg", "crg", 4, "Ouro CRG pass@1"),
    ("inkling_trace", "trace", 3, "Inkling TRACE OP"),
    ("inkling_crg", "crg", 3, "Inkling CRG pass@1"),
)


def audited_benchmark(path, name, depth):
    benchmark = _read_json(path)["benchmarks"][name]
    order = benchmark["order"]
    count = {"trace": 8, "crg": 10}[name]
    if len(set(order)) != count or set(order) != set(benchmark["samples"]) or set(benchmark["methods"]) != set(METHODS):
        raise ValueError(f"Incomplete comparison in {path}.")
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in benchmark["samples"].items()}
    for method, run in benchmark["methods"].items():
        config = run["config"].get("training", run["config"])
        if (config.get("auxiliary_depth_weight", 0.) != 0 or config["train_depth"] != depth
                or config["seed"] != 11 or config.get("initial_stage_checkpoint")):
            raise ValueError(f"{method} in {path} is incompatible with fresh native-final supervision.")
        matrix = run["matrix"]
        if set(matrix) != {str(stage) for stage in range(1, count + 1)}:
            raise ValueError(f"Incomplete stage coverage for {method} in {path}.")
        for stage, row in matrix.items():
            samples = {task: (point["count"], point["ids_sha256"]) for task, point in row.items()}
            if samples != identities:
                raise ValueError(f"Unexpected sample IDs for {method} stage {stage} in {path}.")
        if any(not isfinite(run["metrics"][metric]) for metric in ("average", "immediate", "bwt", "forward_transfer")):
            raise ValueError(f"Non-finite metrics for {method} in {path}.")
    return benchmark, identities


def consolidate(reports, output):
    benchmarks, identities, provenance = {}, {}, {}
    for key, name, depth, _ in COLUMNS:
        path = reports[key].resolve()
        benchmarks[key], samples = audited_benchmark(path, name, depth)
        previous = identities.setdefault(name, (benchmarks[key]["order"], samples))
        if previous != (benchmarks[key]["order"], samples):
            raise ValueError(f"Task order or test IDs differ between backbones for {name}.")
        provenance[key] = {"file": str(path), "sha256": dataset_hash(path), "depth": depth, "benchmark": name}

    metrics = {method: {key: {field: benchmark["methods"][method]["metrics"][field] for field in
                               ("average", "immediate", "bwt", "forward_transfer")}
                        for key, benchmark in benchmarks.items()} for method in METHODS}
    counts = {"matrices": len(METHODS) * len(benchmarks),
              "stages": len(METHODS) * sum(len(benchmark["order"]) for benchmark in benchmarks.values()),
              "cells": len(METHODS) * sum(len(benchmark["order"]) ** 2 for benchmark in benchmarks.values())}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", {"seed": 11, "auxiliary_depth_weight": 0., "coverage": counts,
                                             "reports": provenance, "metrics": metrics})
    lines = ["# TRACE and CRG with native-final supervision", "",
             "TRACE reports final OP. CRG reports final macro pass@1. BWT is in percentage points.", ""]
    header = ["Method", *(title for _, _, _, title in COLUMNS)]
    for field, title in (("average", "Final score"), ("bwt", "Backward transfer")):
        rows = []
        for method in METHODS:
            scores = [ARCHIVE_REPORT.percent(metrics[method][key][field], signed=field == "bwt")
                      for key, _, _, _ in COLUMNS]
            rows.append([LABELS[method], *scores])
        lines.extend([f"## {title}", "", *_table(header, rows), ""])
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = BASE / "trace-native-ce-seed11"
    parser.add_argument("--ouro-trace", type=Path, default=root / "ouro/report/summary.json")
    parser.add_argument("--ouro-crg", type=Path, default=BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")
    parser.add_argument("--inkling-trace", type=Path, default=root / "inkling/report/summary.json")
    parser.add_argument("--inkling-crg", type=Path,
                        default=BASE / "inkling-mini-trace-crg-seed11/report-crg/summary.json")
    parser.add_argument("--output", type=Path, default=BUNDLE / "report")
    args = parser.parse_args()
    consolidate({key: getattr(args, key) for key, _, _, _ in COLUMNS}, args.output.resolve())


if __name__ == "__main__":
    main()
