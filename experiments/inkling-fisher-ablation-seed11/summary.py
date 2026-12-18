"""Aggregate the four Inkling controls and cross-check the shared first-task anchors."""

import argparse
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from looplora.deferred import _read_json
from looplora.reproduce import require_digest
from looplora.run import write_json
from . import drift, results, runner
from .drift import analysis, protocol
from .results import LABELS, MAIN

direction = import_module(drift.DRIFT + ".direction")
trim = import_module(runner.NATIVE + ".trace_whitespace")
REFERENCES = ("fisher2", "final-fisher", MAIN)


def gap(a, b, size):
    values = {key: a[key] - b[key] for key in ("A", "I", "BWT")}
    values["retention"] = values["BWT"] * (size - 1) / size
    if not isclose(values["A"], values["I"] + values["retention"], abs_tol=1e-10):
        raise ValueError("Terminal score gap does not equal acquisition plus retention.")
    return values


def coverage(order, tasks, n):
    total = len(order)
    def repeated(key):
        return n * sum((total - stage) * tasks[t][key] for stage, t in enumerate(order, 1))
    return {"trajectories": n, "stages": n * total, "cells": n * total**2,
            "predictions": n * total * sum(tasks[t]["count"] for t in order),
            "pairs": n * total * (total - 1) // 2, "responses": repeated("count"),
            "positions": repeated("positions"), "eos": repeated("eos")}


@torch.inference_mode()
def cross_eval(bench, order, runs):
    """Fix the first-task sketch per column and apply it to every trajectory."""
    n = len(order)
    if set(runs) != set(LABELS):
        raise ValueError("An ablation run is missing.")
    for arm, bank in runs.items():
        if bank.keys() != runs[MAIN].keys():
            raise ValueError("Inconsistent projection names.")
        for name, state in bank.items():
            first = runs[MAIN][name]["branches"][0]
            if (len(state["branches"]) != n or len(state["history"]) != (n if arm in REFERENCES else 0)
                    or any(not torch.equal(first[f], state["branches"][0][f]) for f in ("a", "b"))):
                raise ValueError(f"Different first-stage anchor at {name}.")
    rows = []
    for k in range(2, n + 1):
        for arm in LABELS:
            for ref in REFERENCES:
                values = [direction.energy(runs[arm][name]["branches"][1:k], runs[ref][name]["history"][0])
                          for name in sorted(runs[MAIN])]
                rows.append({"bench": bench, "task": order[0], "stage": k, "arm": arm,
                             "reference": ref, **direction.aggregate(values)})
    return rows


def history(record, length):
    cfg = protocol.config(record)
    previous = None
    for k in range(1, length + 1):
        file = require_digest(*protocol.checkpoint(record, k))
        previous = runner.SHARED.check_stage(file, k, cfg, previous, record["training"][str(k)])
    if len(previous) != 24:
        raise ValueError("Expected 24 Inkling Q/V projections.")
    return {key: part["all"] for key, part in previous.items()}


def check_contrasts(arms, paired):
    for sub, estimates in paired.items():
        for arm, row in estimates.items():
            for field in analysis.keys("inkling"):
                def value(a):
                    return arms[a]["profile"][sub]["terminal"][field]
                if not isclose(value(MAIN) - value(arm), row[field]["delta"], abs_tol=1e-12):
                    raise ValueError("Paired mean differs from the corresponding endpoint contrast.")


def contrasts(bench, rows, order, paired):
    """Report old-task differences and leave-one-task-out estimates without re-selecting tasks."""
    final = {(r["arm"], r["task"]): r for r in rows if r["subset"] == "all" and r["k"] == len(order)}
    output = []
    for arm in runner.ARMS:
        diffs = []
        for task in order[:-1]:
            main, alt = final[MAIN, task], final[arm, task]
            fields = ("J", "M", "R", "L2", "L3", "acquired", "score", "forgetting")
            diffs.append({"bench": bench, "task": task, "reference": MAIN, "subtract": arm,
                          **{name: main[name] - alt[name] for name in fields}})
        for metric in ("M", "R", "L3"):
            if not isclose(mean(r[metric] for r in diffs), paired["all"][arm][metric]["delta"], abs_tol=1e-12):
                raise ValueError("Unexpected old-task weights.")
        for row in diffs:
            others = [r["R"] for r in diffs if r["task"] != row["task"]]
            output.append(row | {"R_without_task": mean(others)})
    return output


def group(bench):
    common = drift.reference(bench)
    order = common.meta["order"]
    tasks = common.meta["tasks"]
    rows, endpoints, arms, logs, runs = [], {}, {}, {}, {}
    for arm in LABELS:
        data = results.read(bench, arm)
        study = common if arm == MAIN else drift.control(bench, arm)
        record = data["run"]
        cells, sample, info, log = drift.verified(study, arm, record)
        if arm != MAIN and (log["metadata"]["torch"] != logs[MAIN]["metadata"]["torch"]
                            or log["pairs"][0]["anchor_sha256"] != logs[MAIN]["pairs"][0]["anchor_sha256"]):
            raise ValueError("First-task hidden states or model runtime differ.")
        if arm == MAIN:
            prior = _read_json(protocol.HERE / "report/summary.json")["groups"][f"inkling-{bench}"]["arms"][MAIN]
            if info != prior:
                raise ValueError("Reconstructed main measurement disagrees with the published table.")
        rows.extend(cells)
        endpoints[arm] = sample
        arms[arm] = info
        logs[arm] = log
        runs[arm] = history(record, len(order))
    groups = [analysis.clusters(common.candidates[t]["token_ids"]) for t in order[:-1]]
    paired = analysis.paired("inkling", order, endpoints, group_ids=groups)
    check_contrasts(arms, paired)
    gaps = {a: gap(arms[MAIN]["scores"], arms[a]["scores"], len(order)) for a in runner.ARMS}
    counts = coverage(order, tasks, len(runner.ARMS))
    checks = [pair for a in runner.ARMS for pair in logs[a]["pairs"]]
    if (len(checks) != counts["pairs"] or sum(x["positions"] for x in checks) != counts["positions"] + counts["eos"]
            or sum(r["count"] for r in rows if r["arm"] != MAIN and r["subset"] == "all") != counts["responses"]):
        raise ValueError("Missing reference tokens, stage pairs or items.")
    summary = {"model": "inkling", "bench": bench, "order": order, "arms": arms, "tasks": tasks, "paired": paired,
               "differences": gaps, "new_runs": counts, "max_chain_error": max(p["checks"]["joint"] for p in checks),
               "unique_prompts": {t: len(np.unique(v)) for t, v in zip(order[:-1], groups, strict=True)}}
    return rows, summary, logs, cross_eval(bench, order, runs), contrasts(bench, rows, order, paired)


def trace_whitespace():
    """Re-score the original four exact-match tasks using the existing TRACE diagnostic."""
    original = _read_json(trim.BUNDLE / "report/trace-whitespace.json")
    old = original["models"]["inkling"]
    if (original["order"] != trim.ORDER or original["trace_revision"] != trim.TRACE_EVALUATION_REVISION
            or old["depth"] != 3 or set(original["exact_match_tasks"]) != trim.TRACE_EXACT_MATCH_TASKS):
        raise ValueError("TRACE whitespace protocol has changed.")
    root = runner.main_directory("trace", False).parent
    reference = require_digest(root / "frozen-reference.json", old["frozen_reference_sha256"])
    manifest = require_digest(Path(runner.main_recipe("trace").manifest), old["manifest_sha256"])
    meta = _read_json(manifest)
    examples = {}
    for task in trim.ORDER:
        trim.verify_split_hash(manifest, meta, task, "test")
        examples[task] = trim.load_rows(manifest, task, "test")
    scores = _read_json(reference)["scores"]["0"]["3"]
    frozen, counts = trim.rescore_row(root, 0, 3, scores, examples)
    if counts != old["frozen_counts"]:
        raise ValueError("Changed frozen outputs.")
    arms = {}
    for arm in LABELS:
        run = results.read("trace", arm)["run"]
        strict = {key: run["metrics"][key] for key in old["runs"][MAIN]["strict"]}
        rows, changes = {"0": {"3": frozen}}, {}
        directory = Path(run["config"]["run_dir"])
        for stage, row in run["matrix"].items():
            adjusted, changes[stage] = trim.rescore_row(directory, stage, 3, row, examples)
            rows[stage] = {"3": adjusted}
        arms[arm] = dict(strict=strict, trimmed=trim.summarize_depth(rows, trim.ORDER, 3), counts=changes)
    if arms[MAIN] != old["runs"][MAIN]:
        raise ValueError("Could not reproduce the original TRACE formatting diagnostic.")
    return arms


def publish(output):
    summaries, cells, directions, comparisons, intervals = {}, [], [], [], []
    logs = output.parent / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    for bench in runner.STORAGE.ROOTS:
        rows, summary, records, measures, diffs = group(bench)
        cells.extend(rows)
        directions.extend(measures)
        comparisons.extend(diffs)
        summaries[bench] = summary
        for sub, estimates in summary["paired"].items():
            for arm, row in estimates.items():
                for field in analysis.keys("inkling"):
                    intervals.append(dict(bench=bench, subset=sub, reference=MAIN, subtract=arm,
                                          metric=field, **row[field]))
        write_json(logs / f"drift-{bench}.json", records)
    totals = {k: sum(s["new_runs"][k] for s in summaries.values()) for k in summaries["trace"]["new_runs"]}
    write_json(output / "summary.json", {"groups": summaries, "new_runs": totals, "bootstrap_draws": analysis.DRAWS})
    write_json(output / "trace-whitespace.json", trace_whitespace())
    for name, rows in (("cells", cells), ("directions", directions), ("task-differences", comparisons),
                       ("intervals", intervals)):
        analysis.write_csv(output / f"{name}.csv", rows)
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=results.REPORT)
    publish(parser.parse_args().output)
