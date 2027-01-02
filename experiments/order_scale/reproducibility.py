"""Repeated changes across independent training seeds, conditional on the same warmup and pool."""

import argparse
import itertools
from pathlib import Path
import numpy as np

from .compare import MACRO, pct
from .inference import point_ci, percent
from .panels import (
    PUBLIC,
    SEEDS,
    OBJECTIVES,
    SUITES,
    INTERNAL,
    ARC,
    MMLU,
    BUDGETS,
    registry,
    ref,
    emit,
)
from .transfer import EXTERNAL, ART, SIZES, load, endpoint_keys, CONTRASTS


def estimates(a, b):
    """Shape = seed × [stratum ×] question. Resample the very same items across seeds."""
    x, y = map(np.asarray, (a, b))
    if (
        x.shape != y.shape
        or x.ndim not in (2, 3)
        or not x.size
        or len(x) != len(SEEDS)
        or not all(np.isin(z, [0, 1]).all() for z in (x, y))
    ):
        raise ValueError("Expected aligned binary panels for all three seeds")
    x, y = x.astype(np.int16), y.astype(np.int16)
    d = x - y

    def mismatch(u, v):
        return (u != v).astype(float)

    pieces = {}
    for i, j in itertools.combinations(range(len(SEEDS)), 2):
        cross = (mismatch(x[i], y[j]) + mismatch(x[j], y[i])) / 2
        within = (mismatch(x[i], x[j]) + mismatch(y[i], y[j])) / 2
        u = d[i] * d[j]
        if not np.array_equal(u, cross - within):
            raise ValueError("Unequal direct and mismatch contrasts")
        matched = (mismatch(x[i], y[i]) + mismatch(x[j], y[j])) / 2
        mu = (d[i].mean(-1) * d[j].mean(-1)).mean()
        pieces[f"{SEEDS[i]}+{SEEDS[j]}"] = dict(
            u=u,
            between=cross,
            within=within,
            matched=matched,
            same=u == 1,
            opposite=u == -1,
            mean_shift=mu,
        )
    all_pairs = {
        k: np.mean([p[k] for p in pieces.values()], 0)
        for k in next(iter(pieces.values()))
    }
    pieces["all"] = all_pairs
    rows = []
    for key, v in pieces.items():
        val, lo, hi = percent(point_ci(v["u"]))
        if not np.allclose(v["u"], v["same"].astype(float) - v["opposite"]):
            raise ValueError("Nonexhaustive direction split")
        m = {k: pct(levels.mean()) for k, levels in v.items() if k != "u"}
        rows.append(
            dict(
                pair=key,
                n=d[0].size,
                u=val,
                lo=lo,
                hi=hi,
                heterogeneity=pct(v["u"].mean() - v["mean_shift"]),
                **m,
            )
        )
    return rows


def seed_rates(a, b):
    if (
        a.shape != b.shape
        or len(a) != len(SEEDS)
        or not a.size
        or not all(np.isin(x, [0, 1]).all() for x in (a, b))
    ):
        raise ValueError("Seed rate panel")
    out = []
    for s, d in zip(SEEDS, a.astype(np.int16) - b.astype(np.int16), strict=True):
        out.append(
            dict(
                seed=s,
                n=d.size,
                left_only=int((d == 1).sum()),
                right_only=int((d == -1).sum()),
                net=pct(d.mean()),
                matched=pct((d != 0).mean()),
            )
        )
    return out


def reproducibility_tables(panels, y, z, raw=False):
    full = registry()
    end = endpoint_keys()
    sets = [(full, k, "score", panels[k].success) for k in SUITES]
    sets.append(
        (full, MACRO, "score", np.stack([panels[k].success for k in INTERNAL], 1))
    )
    sets.extend((full, k, "A", panels[k].aux) for k in (ARC, MMLU))
    if y is not None:
        sets.extend((end, k, "score", y[k]) for k in SIZES)
        sets.append((end, ART, "A", z[ART]))
    rows = []
    for keys, name, mode, data in sets:
        if len(keys) != len(data):
            raise ValueError("Mismatched state count")
        for n, obj, (left, right) in itertools.product(
            (192,) if name in SIZES else BUDGETS, OBJECTIVES, CONTRASTS
        ):
            a, b = (
                [keys.index(ref(s, obj, arm, n)) for s in SEEDS]
                for arm in (left, right)
            )
            for row in (seed_rates if raw else estimates)(data[a], data[b]):
                rows.append(
                    dict(
                        target=obj,
                        budget=n,
                        contrast=left + "-" + right,
                        suite=name,
                        readout=mode,
                        **row,
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, default=PUBLIC)
    p.add_argument("--folder", type=Path, default=EXTERNAL)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    _, y, z, panels = load(args.folder, args.main)
    rows = reproducibility_tables(panels, y, z)
    emit(args.main, "seed-replication", rows, args.check)
    emit(
        args.main,
        "seed-rates",
        reproducibility_tables(panels, y, z, raw=True),
        args.check,
    )
    print("verified", len(rows), "contrasts across seeds")


if __name__ == "__main__":
    main()
