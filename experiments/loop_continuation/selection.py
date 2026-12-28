"""Retrospective choice among existing endpoints, with no training or development selection."""
import csv
from statistics import fmean

import numpy as np

from . import evidence, generate, measure, risk


def compare(pool, score, ref):
    """Use the reference only after choosing. Average uniformly within this candidate set."""
    seq = sorted(pool, key=lambda row: int(row["k"]))
    if len(seq) < 2 or len({int(r["k"]) for r in seq}) != len(seq):
        raise ValueError("Need at least two distinct candidates")
    pred = np.array([r[score] for r in seq], float)
    actual = np.array([r[ref] for r in seq], float)
    if not np.isfinite([pred, actual]).all():
        raise ValueError("Non-finite score")
    pick, best = int(pred.argmin()), int(actual.argmin())
    err = pred - actual
    gap = float(actual[pick] - actual[best])
    return dict(score=score, ref=ref, n=len(seq), chosen=int(seq[pick]["k"]), best=int(seq[best]["k"]),
                pool_error=fmean(err), chosen_error=float(err[pick]), pool_abs=fmean(abs(err)),
                chosen_abs=abs(float(err[pick])), chosen_ref=float(actual[pick]),
                best_ref=float(actual[best]), regret=gap, hit=int(gap == 0.))


def step(history):
    """Columns 10 and 11 are points (not pure directions) before and after the same AdamW step."""
    values = [p["erosion"][:, :, 10:12] for p in history.values() if p["erosion"].shape[1]]
    if not values:
        raise ValueError("Empty history")
    w = np.concatenate([np.full(x.shape[1], 1. / x.shape[1]) for x in values]) / len(values)
    both = np.concatenate(values, axis=1)
    exact = [risk.risks(*both[:, :, j], w)["upper"] for j in (0, 1)]
    panel = history[max(history)]
    output = {}
    for score in ("upper", "hashed", "lowrank"):
        pair = exact if score == "upper" else risk.row_upper(panel["merged_" + score][:, :, 10:12])
        if not np.isfinite(pair).all():
            raise ValueError("Non-finite step score")
        before, after = map(float, pair)
        delta = after - before
        output[score + "_before"] = before
        output[score + "_after"] = after
        output[score + "_delta"] = delta
        output[score + "_sign"] = int(delta > 1e-12) - int(delta < -1e-12)
    return output


def run(out=measure.REPORT, folder=evidence.RECORDS):
    dest = out / "approximation"
    with (dest / "risk.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train" and r["scope"] == "history"]
    choices, adjacent = [], []
    for arm in generate.ARMS:
        _, values = evidence.load(arm, "train", folder=folder)
        adjacent.append(dict(arm=arm, **step(values)))
        for i in range(1, 9):
            pool = [r for r in rows if r["arm"] == arm and int(r["i"]) == i]
            if sorted(int(r["k"]) for r in pool) != list(range(i + 1, 11)):
                raise ValueError("Expected all future stages exactly once")
            for score, ref in (("lowrank", "upper"), ("lowrank", "actual_tail"), ("upper", "actual_tail")):
                choices.append(dict(arm=arm, i=i, **compare(pool, score, ref)))
    measure.save(dest / "selection.csv", choices)
    measure.save(dest / "step-choice.csv", adjacent)


if __name__ == "__main__":
    run()
