"""Which same-item verdict patterns can a uniform Q/V interpolation reproduce?"""

import argparse
from pathlib import Path

import numpy as np

from experiments.order_scale.panels import emit, read_csv
from . import BUDGETS, MASKS
from .frontier_math import U, ALL, GRID, panel, decode
from .evidence import TABLES

TASK_LABELS = ("old", "new")


def assess(target, uniform, grid):
    y = np.asarray(target)
    q = np.asarray(uniform)
    if (
        y.ndim != 2
        or y.shape[0] != 2
        or y.shape[1] == 0
        or q.shape != (*y.shape, len(grid))
        or not grid
        or tuple(grid) != tuple(sorted(set(grid)))
        or any(type(x) is not int or not 0 <= x <= 8 for x in grid)
        or not np.isin(y, (0, 1)).all()
        or not np.isin(q, (0, 1)).all()
    ):
        raise ValueError("Expected aligned binary responses and ordered eighths")
    # Compare independent item sets for old and new. Only the coefficient is shared.
    hit = y.astype(bool)[..., None]
    ref = q.astype(bool)
    gain = (hit & ~ref).sum(axis=1)
    loss = (~hit & ref).sum(axis=1)
    shared = (hit & ref).sum(axis=1)
    mistakes = gain + loss
    fixed = mistakes.sum(axis=0)
    score = np.abs(gain - loss).sum(axis=0)
    best = int(fixed.argmin())
    closest = min(range(len(grid)), key=lambda i: (score[i], fixed[i], grid[i]))
    per_task = mistakes.argmin(axis=1)
    none_right = (hit & ~ref).all(axis=2).sum(axis=1)
    all_right = (~hit & ref).all(axis=2).sum(axis=1)
    count = int(fixed[best])
    tasks = int(mistakes.min(axis=1).sum())
    item = int((none_right + all_right).sum())
    if not (
        0 <= item <= tasks <= count <= y.size and score[closest] <= count <= fixed[closest]
    ):
        raise ValueError("Inconsistent nested minima")
    summary = dict(
        n=y.size,
        best_fixed=grid[best],
        fixed=count,
        task=tasks,
        item=item,
        shared_cost=count - tasks,
        task_cost=tasks - item,
        none_correct=int(none_right.sum()),
        all_correct=int(all_right.sum()),
        best_score=grid[closest],
        score_L1=int(score[closest]),
        score_hamming=int(fixed[closest]),
        cancelled=int(fixed[closest] - score[closest]),
    )
    for t, task in enumerate(TASK_LABELS):
        summary.update(
            {
                f"{task}_best": grid[per_task[t]],
                f"{task}_min": int(mistakes[t, per_task[t]]),
                f"{task}_none_correct": int(none_right[t]),
                f"{task}_all_correct": int(all_right[t]),
            }
        )
    cases = []
    for j, eighths in enumerate(grid):
        row = dict(eighths=eighths, hamming=int(fixed[j]), score_L1=int(score[j]))
        for t, task in enumerate(TASK_LABELS):
            row.update(
                {
                    f"{task}_gain": int(gain[t, j]),
                    f"{task}_loss": int(loss[t, j]),
                    f"{task}_both": int(shared[t, j]),
                    f"{task}_neither": int(y.shape[1] - mistakes[t, j] - shared[t, j]),
                }
            )
        cases.append(row)
    return summary, cases


def tables(y):
    full, held, comparisons = [], [], []
    for budget, raw in zip(BUDGETS, panel(y).transpose(1, 0, 2, 3), strict=True):
        keep = tuple(range(9))

        def test(mask, omitted=None):
            use = tuple(i for i in keep if i != omitted)
            ref = raw[:, :, [U[j] for j in use]]
            summary, details = assess(raw[:, :, ALL.index(mask)], ref, use)
            base = dict(budget=budget, mask=mask, omitted=omitted)
            comparisons.extend(dict(**base, **r) for r in details)
            return dict(**base, **summary)

        for mask in MASKS:
            result = test(mask)
            full.append(result)
            if mask in GRID:
                if result["fixed"] or result["item"]:
                    raise ValueError("Unmatched common endpoint")
            else:
                held.append(test(mask, mask.count("1") * 2))
        for i in range(1, 8):
            held.append(test(GRID[i], i))
    return {
        "equivalence-full": full,
        "equivalence-grid": held,
        "equivalence-pairs": comparisons,
    }


def compute(folder, check):
    from .frontier_report import public

    public(folder)
    raw = decode(read_csv(folder, "frontier-patterns"))
    result = tables(raw)
    for name, rows in result.items():
        emit(folder, name, rows, check)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=TABLES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print({name: len(rows) for name, rows in compute(args.folder, args.check).items()})
