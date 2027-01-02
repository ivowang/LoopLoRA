"""Compact paired counts and aligned question intervals for the six primary panels."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import numpy as np
from . import panels, inference
from .design import FULL, SEEDS
from .letter_calibration import REVIEW, pieces
from .panels import INTERNAL, OBJECTIVES, ARC, MMLU, BUDGETS, ref

COLUMNS = ("mean", *INTERNAL, ARC, MMLU)


def record(a, b):
    if (
        a.shape != b.shape
        or a.ndim not in (2, 3)
        or (a.ndim == 3 and a.shape[1] != 3)
        or a.size == 0
        or not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all())
    ):
        raise ValueError("Expected aligned questions within each domain and seed")
    diff = a.astype(float) - b
    mean, lo, hi = inference.percent(inference.point_ci(diff.mean(axis=0)))
    w, lost, common = (
        int((diff > 0).sum()),
        int((diff < 0).sum()),
        int(((a == b) & (b == 1)).sum()),
    )
    if (
        abs(mean - 100 * (w - lost) / a.size) > 1.0e-6
        or w + common != a.sum()
        or lost + common != b.sum()
    ):
        raise ValueError("Unpaired counts")
    return [a.size, w, lost, common, lo, hi]


def matrix(folder, review=False):
    seeds = (211,) if review else SEEDS
    keys = (
        [
            "start",
            *(
                ref(211, o, k, 192)
                for o, k in product(OBJECTIVES, ("MCI", "RR", "MIX"))
            ),
        ]
        if review
        else panels.registry()
    )
    scores = panels.recover(folder, keys)
    y = {k: x.success for k, x in scores.items()}
    y["mean"] = np.stack([y[k] for k in INTERNAL], axis=1)
    v = scores[MMLU]
    rows = {}
    for o, n in product(OBJECTIVES, (192,) if review else BUDGETS):
        names = ("MCI", "RR") if review or n != 192 else FULL[:-1]
        for left, s in product(names, (*seeds, "all") if not review else seeds):
            group = seeds if s == "all" else (s,)
            ix, jx = [
                [keys.index(ref(i, o, schedule, n)) for i in group]
                for schedule in (left, "MIX")
            ]
            estimates = [record(y[k][ix], y[k][jx]) for k in COLUMNS]
            if not np.array_equal(
                np.sum(np.asarray(estimates[1:4])[:, :4], axis=0), estimates[0][:4]
            ):
                raise ValueError("Development totals do not add up")
            parts = pieces(
                v.success[ix], v.success[jx], v.aux[ix], v.aux[jx], v.first_gold
            )
            labels = [int(parts[t].sum()) for t in ("gold_A", "error_A", "other")]
            if sum(labels) != estimates[-1][1] - estimates[-1][2]:
                raise ValueError("Letter components do not add up")
            rows[f"{o}/{n}/{left}/{s}"] = [*estimates, labels]
    return rows


def verify(folder, rows):
    table = {
        (r["objective"], r["budget"], r["contrast"], r["task"]): r
        for r in panels.read_csv(folder, "effects")
    }
    for key, observations in rows.items():
        o, n, k, s = key.split("/")
        for c, (total, won, lost, _, lo, hi) in zip(
            COLUMNS, observations[:-1], strict=True
        ):
            r = table[o, n, k + "-MIX", c]
            value = float(r["difference" if s == "all" else s])
            if abs(100 * (won - lost) / total - value) > 1.0e-6 or (
                s == "all" and (lo != float(r["lo"]) or hi != float(r["hi"]))
            ):
                raise ValueError("Pair view inconsistent with primary report")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--review", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    folder = args.folder or (REVIEW if args.review else panels.PUBLIC)
    result = matrix(folder, args.review)
    if not args.review:
        verify(folder, result)
    args.output.write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(len(result), "paired comparisons")
