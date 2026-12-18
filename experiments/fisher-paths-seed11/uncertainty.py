"""Conditional paired test-set intervals for acquisition, retention and final performance."""

from math import isclose
from pathlib import Path

import numpy as np

from looplora import run
from looplora.reproduce import require_digest
from looplora.scoring import score_task
from .drift import analysis
from .runner import protocol

FIELDS = ("A", "I", "BWT")


def individual(path, task, rows, point):
    answers = protocol.read(require_digest(path, point["predictions_sha256"]))
    ids = [x["id"] for x in rows]
    if (
        point["count"] != len(rows)
        or [x["id"] for x in answers] != ids
        or protocol.digest(ids) != point["ids_sha256"]
    ):
        raise ValueError("Test IDs or order differ between generation and paired scoring.")
    scores = np.array([score_task(task, [a["prediction"]], [r]) for a, r in zip(answers, rows, strict=True)])
    if not isclose(float(scores.mean()), point["score"], abs_tol=1e-11, rel_tol=0.0):
        raise ValueError("Per-example scores do not reproduce the task score.")
    return scores


def per_task(record, order, panel):
    cfg = protocol.config(record)
    depth, n = cfg.train_depth, len(order)
    values = {}
    for i, task in enumerate(order, 1):
        rows = run.evaluation_records(cfg, Path(cfg.manifest), task, depth)
        stage = {}
        for k in dict.fromkeys((i, n)):
            path = Path(cfg.run_dir) / "predictions" / f"stage-{k}-depth-{depth}" / f"{task}.json"
            point = record["matrix"][str(k)][task]
            if panel[task]["ids_sha256"] != point["ids_sha256"]:
                raise ValueError("Inconsistent test set for identical-prompt clusters.")
            stage[k] = individual(path, task, rows, point)
        values[task] = np.column_stack([stage[i], stage[n]])
    return values


def intervals(order, samples, clusters, contrasts):
    """Resample each question once per draw for all methods and both checkpoints."""
    pairs = []
    n = len(order)
    if n < 2 or len(clusters) != n or any(set(x) != set(order) for x in samples.values()):
        raise ValueError("Missing tasks for paired test-set estimates.")
    for task, ids in zip(order, clusters, strict=True):
        values = {}
        for a, trajectory in samples.items():
            row = trajectory[task]
            if row.shape != (len(ids), 2) or not len(row) or not np.all((0 <= row) & (row <= 1)):
                raise ValueError("Invalid task scores.")
            acquired, final = row.T
            if task == order[-1] and not np.array_equal(acquired, final):
                raise ValueError("The last task has only one acquisition and final checkpoint.")
            # The last task has zero gap. Weight by n/(n-1) before averaging all n tasks.
            values[a] = 100.0 * np.column_stack([final, acquired, (final - acquired) * n / (n - 1)])
        differences = {k: values[a] - values[b] for k, (a, b) in contrasts.items()}
        if {"multi-path", "final-path"} <= differences.keys():
            differences["interaction"] = differences["multi-path"] - differences["final-path"]
        # The shared bootstrap helper contrasts the first column with the others.
        delta = np.column_stack(list(differences.values()))
        pairs.append(np.stack((delta, np.zeros_like(delta)), axis=1))
    actual, low, high = analysis.bootstrap(pairs)
    _, p_low, p_high = analysis.bootstrap(pairs, group_ids=clusters)
    fields = ["delta", "lower", "upper", "prompt_lower", "prompt_upper"]
    rows = np.stack([x[1] for x in (actual, low, high, p_low, p_high)], axis=-1)
    return {
        k: {f: dict(zip(fields, vals.tolist(), strict=True)) for f, vals in zip(FIELDS, block, strict=True)}
        for k, block in zip(differences, rows.reshape(len(differences), len(FIELDS), len(fields)), strict=True)
    }


def check(data, expected):
    if set(data) != set(expected):
        raise ValueError("Missing score contrasts.")
    for name, row in data.items():
        for f in FIELDS:
            stats = row[f]
            if (
                not isclose(stats["delta"], expected[name][f], abs_tol=1e-9, rel_tol=0.0)
                or not all(np.isfinite(v) for v in stats.values())
                or stats["lower"] > stats["upper"]
                or stats["prompt_lower"] > stats["prompt_upper"]
            ):
                raise ValueError("Unmatched point estimate or invalid paired interval.")
