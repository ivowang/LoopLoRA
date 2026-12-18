"""Bind paired drift to the same evaluation panels and reconstruct the archived controls."""

from argparse import ArgumentParser
from importlib import import_module
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from looplora.reproduce import require_digest
from looplora.run import write_json
from . import drift, manifest, results, runner, uncertainty
from .drift import analysis
from .runner import ARMS, DEPTH, MAIN, protocol, read

ink = import_module("experiments.inkling-fisher-ablation-seed11.summary")
direction = import_module(drift.ORIGINAL + ".direction")
CONTRASTS = {
    "final-path": ("final-fisher", "final-local"),
    "multi-path": (MAIN, "multi-local"),
    "local-readouts": ("multi-local", "final-local"),
    "full-readouts": (MAIN, "final-fisher"),
    "refinement": (MAIN, "prediction-only"),
    "history": (MAIN, "without-fisher"),
}


def interaction(effects):
    path = effects["multi-path"] - effects["final-path"]
    readouts = effects["full-readouts"] - effects["local-readouts"]
    if not isclose(path, readouts, abs_tol=1e-11):
        raise ValueError("The two paths through the factorial contrast disagree.")
    return path


def paired(model, order, endpoints, clusters, arms):
    """Reuse the original within-task resampling, with identical item draws for each comparison."""
    output = {}
    for ref in dict.fromkeys(a for a, _ in CONTRASTS.values()):
        comparison = {k: b for k, (a, b) in CONTRASTS.items() if a == ref}
        arrays = {k: endpoints[k] for k in (ref, *comparison.values())}
        estimates = analysis.paired(model, order, arrays, group_ids=clusters, reference=ref)
        for name, b in comparison.items():
            output[name] = {sub: block[b] for sub, block in estimates.items()}
            for sub, point in output[name].items():
                x, y = (arms[a]["profile"][sub]["terminal"] for a in (ref, b))
                for field in analysis.keys(model):
                    if not isclose(point[field]["delta"], x[field] - y[field], abs_tol=1e-12):
                        raise ValueError("Inconsistent endpoint averaging or sign.")
    return output


def differences(model, bench, order, arms, stats, rows):
    """Signed task and overall differences. Provide all omissions for the primary old-task mean."""
    last = len(order)
    by_task = {(r["arm"], r["task"]): r for r in rows if r["k"] == last and r["subset"] == "all"}
    metrics = ("M", "R", "J", *(f"L{d}" for d in range(2, DEPTH[model] + 1)))
    gaps, details = {}, []
    for name, (a, b) in CONTRASTS.items():
        gap = ink.gap(arms[a]["scores"], arms[b]["scores"], last)
        gap["G"] = arms[a]["scores"]["G"] - arms[b]["scores"]["G"]
        block = []
        for t in order[:-1]:
            lhs, rhs = by_task[a, t], by_task[b, t]
            item = {k: lhs[k] - rhs[k] for k in (*metrics, "acquired", "score", "forgetting")}
            block.append(
                dict(
                    model=model,
                    bench=bench,
                    contrast=name,
                    reference=a,
                    subtract=b,
                    task=t,
                    count=lhs["count"],
                    **item,
                )
            )
        if not isclose(-mean(r["forgetting"] for r in block), gap["BWT"], abs_tol=1e-10):
            raise ValueError("BWT sign or old-task coverage mismatch.")
        for k in metrics:
            gap[k] = stats[name]["all"][k]["delta"]
            if not isclose(mean(r[k] for r in block), gap[k], abs_tol=1e-12):
                raise ValueError("Unequal old-task weighting.")
        if not isclose(gap["J"], gap["R"] + gap["M"], abs_tol=1e-10):
            raise ValueError("Joint drift identity failed for a contrast.")
        for r in block:
            for k in ("R", "M", "forgetting"):
                r[f"{k}_without_task"] = mean(s[k] for s in block if s["task"] != r["task"])
        details.extend(block)
        gaps[name] = gap
    gaps["interaction"] = {k: interaction({c: g[k] for c, g in gaps.items()}) for k in gaps["refinement"]}
    return gaps, details


def archived_measurements(model, bench, arm, original, record):
    if model == "inkling" and arm != MAIN:
        group = ink.drift.control(bench, arm)
        if group.record(arm) != record or group.meta["original_inputs_sha256"] != protocol.digest(original.meta):
            raise ValueError("Different historical data or weights.")
        path = results.INKLING.REPORT / "summary.json"
        values = ink.drift.verified(group, arm, record)
        name = bench
    else:
        group = original
        path = protocol.HERE / "report/summary.json"
        values = analysis.read_trajectory(group.path / arm, group.meta, arm, record=record)
        name = f"{model}-{bench}"
    if values[2] != read(path)["groups"][name]["arms"][arm]:
        raise ValueError(f"Rebuilt {name} {arm} differs from the published drift study.")
    return values


def history(model, record, n):
    cfg = protocol.config(record)
    bank = None
    for i in range(1, n + 1):
        stage = require_digest(*protocol.checkpoint(record, i))
        bank = runner.SHARED.check_stage(stage, i, cfg, bank, record["training"][str(i)])
    if len(bank) != {"inkling": 24, "ouro": 48}[model]:
        raise ValueError("Missing Q/V projectors.")
    return {k: v["all"] for k, v in bank.items()}


def curvature(columns):
    """Trace and squared Frobenius norm of the retained block diagonal input metric."""
    blocks = {k: float((c.T @ c).square().sum()) for k, c in columns.items()}
    trace = sum(float(c.square().sum()) for c in columns.values())
    if not blocks or not all(isfinite(v) and v > 0 for v in [trace, *blocks.values()]):
        raise ValueError("Missing or degenerate Fisher block at the shared anchor.")
    return {"trace": trace, "norm2": sum(blocks.values()), "blocks": blocks}


def from_products(products, left, right):
    keys = products.keys()
    if not keys or keys != left["blocks"].keys() or keys != right["blocks"].keys():
        raise ValueError("Mismatched input projections.")
    cosines = [products[k] / sqrt(left["blocks"][k] * right["blocks"][k]) for k in keys]
    cosine = sum(products.values()) / sqrt(left["norm2"] * right["norm2"])
    if not all(0 <= v <= 1 + 1e-10 for v in [cosine, *cosines]):
        raise ValueError("Invalid similarity between positive semidefinite metrics.")
    return dict(
        products=products, cosine=cosine, mean_cosine=mean(cosines), trace_ratio=left["trace"] / right["trace"]
    )


def shape_comparison(x, y, left, right):
    if x.keys() != y.keys():
        raise ValueError("Missing projection.")
    # <CC',DD'>_F = ||C'D||_F^2. The result is invariant to a rotation of either sketch.
    products = {k: float((x[k].T @ y[k]).square().sum()) for k in sorted(x)}
    return from_products(products, left, right)


@torch.inference_mode()
def anchor(runs):
    sketches = {
        a: {name: bank[name]["history"][0].double() for name in sorted(bank)}
        for a, bank in runs.items()
        if a != "without-fisher"
    }
    moments = {a: curvature(c) for a, c in sketches.items()}
    pairs = {
        k: shape_comparison(sketches[a], sketches[b], moments[a], moments[b])
        for k, (a, b) in CONTRASTS.items()
        if b != "without-fisher"
    }
    return {"moments": moments, "pairs": pairs}


@torch.inference_mode()
def directions(model, bench, order, runs):
    """Compare all later updates to five different sketches from exactly the same first task."""
    if set(runs) != set(results.LABELS):
        raise ValueError("Expected all six paths.")
    n = len(order)
    names = sorted(runs[MAIN])
    refs = [a for a in results.LABELS if a != "without-fisher"]
    for arm, bank in runs.items():
        if sorted(bank) != names:
            raise ValueError("Different projection names.")
        for name, state in bank.items():
            first = runs[MAIN][name]["branches"][0]
            if (
                len(state["branches"]) != n
                or len(state["history"]) != (n if arm in refs else 0)
                or any(not torch.equal(first[f], state["branches"][0][f]) for f in ("a", "b"))
            ):
                raise ValueError(f"Unequal first-stage factors or missing frozen history at {name}.")
    rows = []
    for stage in range(2, n + 1):
        for arm, bank in runs.items():
            for ref in refs:
                pieces = [
                    direction.energy(bank[name]["branches"][1:stage], runs[ref][name]["history"][0])
                    for name in names
                ]
                rows.append(
                    dict(
                        model=model,
                        bench=bench,
                        task=order[0],
                        stage=stage,
                        arm=arm,
                        reference=ref,
                        **direction.aggregate(pieces),
                    )
                )
    return rows


def first_predictions(order, main, arm):
    """First-stage vLLM differences relative to the published main arm, with unchanged inferred parameters."""
    rows = {}
    for task in order:
        answers = []
        for rec in (main, arm):
            cfg = protocol.config(rec)
            path = Path(cfg.run_dir) / "predictions" / f"stage-1-depth-{cfg.train_depth}" / f"{task}.json"
            cell = rec["matrix"]["1"][task]
            answers.append(protocol.read(require_digest(path, cell["predictions_sha256"])))
        values = results.INKLING.first_differences(*answers)
        scores = [rec["matrix"]["1"][task]["score"] for rec in (main, arm)]
        rows[task] = values | {"main": scores[0], "trial": scores[1], "delta": scores[1] - scores[0]}
    return rows


def group(model, bench):
    original = drift.original(model, bench)
    order, tasks = original.meta["order"], original.meta["tasks"]
    main = results.existing(model, bench, MAIN)["run"]
    rows, tips, arms, costs, logs, states, first = [], {}, {}, {}, {}, {}, {}
    questions = {}
    for arm in results.LABELS:
        record = results.validated(model, bench, arm)["run"]
        questions[arm] = uncertainty.per_task(record, order, original.candidates)
        if arm in ARMS:
            study = drift.control(model, bench, arm)
            data = drift.verified(study, arm)
            first[arm] = first_predictions(order, main, record)
        else:
            data = archived_measurements(model, bench, arm, original, record)
        cells, tips[arm], arms[arm], logs[arm] = data
        rows.extend(cells)
        states[arm] = history(model, record, len(order))
        costs[arm] = results.history(record["training"])
    for log in logs.values():
        if (
            log["metadata"]["torch"] != logs[MAIN]["metadata"]["torch"]
            or log["pairs"][0]["anchor_sha256"] != logs[MAIN]["pairs"][0]["anchor_sha256"]
        ):
            raise ValueError("Different first-task anchors or PyTorch builds.")
    groups = [analysis.clusters(original.candidates[t]["token_ids"]) for t in order]
    stats = paired(model, order, tips, groups[:-1], arms)
    gaps, details = differences(model, bench, order, arms, stats, rows)
    score_intervals = uncertainty.intervals(order, questions, groups, CONTRASTS)
    uncertainty.check(score_intervals, gaps)
    counts = ink.coverage(order, tasks, len(ARMS))
    counts["terminal_pairs"] = len(ARMS) * (len(order) - 1)
    checks = [pair for arm in ARMS for pair in logs[arm]["pairs"]]
    if (
        len(checks) != counts["pairs"]
        or sum(p["positions"] for p in checks) != counts["positions"] + counts["eos"]
        or sum(r["count"] for r in rows if r["arm"] in ARMS and r["subset"] == "all") != counts["responses"]
    ):
        raise ValueError("Incomplete new stage-pair outputs.")
    angles = directions(model, bench, order, states)
    summary = dict(
        model=model,
        bench=bench,
        order=order,
        tasks=tasks,
        arms=arms,
        costs=costs,
        effects=gaps,
        score_intervals=score_intervals,
        paired=stats,
        new_runs=counts,
        first=first,
        anchor=anchor(states),
        max_chain_error=max(p["checks"]["joint"] for p in checks),
        unique_prompts={t: len(np.unique(v)) for t, v in zip(order, groups, strict=True)},
    )
    return summary, rows, details, angles, {a: logs[a] for a in ARMS}


def publish(output):
    results.development()
    output.mkdir(exist_ok=True, parents=True)
    logs = output.parent / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    cells, details, alignments, intervals, groups = [], [], [], [], {}
    for m, b in results.GROUPS:
        key = f"{m}-{b}"
        summary, rows, tasks, angles, audit = group(m, b)
        if output.resolve() != results.REPORT.resolve():
            (output / key).mkdir(exist_ok=True)
            for arm in ARMS:
                name = f"{arm}.json"
                (output / key / name).write_bytes((results.REPORT / key / name).read_bytes())
        print(key, summary["new_runs"], flush=True)
        groups[key] = summary
        write_json(logs / f"{key}.json", audit)
        cells.extend(rows)
        details.extend(tasks)
        alignments.extend(angles)
        for contrast, estimates in summary["paired"].items():
            left, right = CONTRASTS[contrast]
            for sub, study in estimates.items():
                for metric in analysis.keys(m):
                    intervals.append(
                        dict(
                            model=m,
                            bench=b,
                            contrast=contrast,
                            reference=left,
                            subtract=right,
                            subset=sub,
                            metric=metric,
                            **study[metric],
                        )
                    )
    counts = {k: sum(g["new_runs"][k] for g in groups.values()) for k in summary["new_runs"]}
    expected = {
        "trajectories": 12,
        "stages": 108,
        "cells": 984,
        "predictions": 614112,
        "pairs": 438,
        "terminal_pairs": 96,
    }
    if any(counts[k] != v for k, v in expected.items()) or len(cells) != 2 * counts["pairs"] * len(
        analysis.SUBSETS
    ):
        raise ValueError("Incorrect aggregate coverage.")
    for name, values in (
        ("cells", cells),
        ("task-differences", details),
        ("directions", alignments),
        ("intervals", intervals),
    ):
        analysis.write_csv(output / f"{name}.csv", values)
    write_json(output / "summary.json", {"seed": 11, "draws": analysis.DRAWS, "groups": groups, "new_runs": counts})
    manifest.seal(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=results.REPORT)
    publish(parser.parse_args().output)
