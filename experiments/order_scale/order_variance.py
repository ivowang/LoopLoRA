"""Cross-seed prediction error for six permutations. All evaluations use the same questions."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from .design import SEEDS, ORDERS
from .compare import MACRO
from .panels import (
    PUBLIC,
    OBJECTIVES,
    SUITES,
    ARC,
    MMLU,
    INTERNAL,
    emit,
    recover,
    registry,
    ref,
)


def center(y):
    v = np.asarray(y, dtype=float)
    if (
        v.shape != (len(SEEDS), len(ORDERS))
        or not np.isfinite(v).all()
        or not ((0 <= v) & (v <= 100)).all()
    ):
        raise ValueError("Expected 3 paired seeds × 6 percentages")
    return v - v.mean(1, keepdims=True)


def projection(z, group):
    if group not in ("first", "last"):
        raise ValueError("Unknown order grouping")
    j = 0 if group == "first" else -1
    a = np.asarray([x[j] for x in ORDERS])
    b = z @ ((a[:, None] == a[None, :]) / 2)
    if not np.allclose(b @ (z - b).T, 0, rtol=0, atol=1e-9):
        raise ValueError("Nonorthogonal partition")
    return b


def evaluate(y):
    z = center(y)
    parts = dict(
        none=np.zeros_like(z),
        first=projection(z, "first"),
        last=projection(z, "last"),
        full=z,
    )
    squared = {}
    for k, g in parts.items():
        err = np.array(
            [
                (np.delete(g, i, axis=0).mean(0) - truth) ** 2
                for i, truth in enumerate(z)
            ]
        )
        squared[k] = err
    return [
        dict(
            seed=seed,
            **{
                k: round(float(np.sqrt(np.mean(errors[idx]))), 6)
                for k, errors in squared.items()
            },
        )
        for seed, idx in [*zip(SEEDS, range(3)), ("all", slice(None))]
    ]


def decompose(y, group):
    z = center(y)
    b = projection(z, group)
    w = z - b
    result = []
    for name, indices in [
        ("variance", [(i, i) for i in range(3)]),
        ("covariance", list(combinations(range(3), 2))),
    ]:
        parts = dict(total=z, between=b, within=w)
        moments = {
            k: np.array([np.mean(a[i] * a[j]) for i, j in indices])
            for k, a in parts.items()
        }
        if not np.allclose(
            moments["total"], moments["between"] + moments["within"], rtol=0, atol=1e-9
        ):
            raise ValueError("Incorrect decomposition")
        for i in range(4):
            if i < 3:
                lft, rgt = indices[i]
                label = str(SEEDS[lft]) if lft == rgt else f"{SEEDS[lft]}+{SEEDS[rgt]}"
            else:
                label = "all"
            result.append(
                dict(
                    moment=name,
                    fold=label,
                    **{
                        k: round(float(x[i] if i < 3 else x.mean()), 6)
                        for k, x in moments.items()
                    },
                )
            )
    return result


def tables(panels):
    keys = registry()
    answers = {(n, "score"): panels[n].success.mean(1) for n in SUITES}
    answers[(MACRO, "score")] = np.mean([answers[k, "score"] for k in INTERNAL], 0)
    answers.update({(k, "A"): panels[k].aux.mean(1) for k in (ARC, MMLU)})
    rms, proj = [], []
    for obj in OBJECTIVES:
        indices = np.array(
            [[keys.index(ref(s, obj, arm, 192)) for arm in ORDERS] for s in SEEDS]
        )
        for (name, readout), v in answers.items():
            scores = v[indices] * 100
            meta = dict(target=obj, suite=name, readout=readout)
            rms.extend(dict(meta, **r) for r in evaluate(scores))
            for g in ("first", "last"):
                proj.extend(dict(meta, group=g, **r) for r in decompose(scores, g))
    return rms, proj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=PUBLIC)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rms, proj = tables(recover(a.folder, registry()))
    emit(a.folder, "order-prediction", rms, a.check)
    emit(a.folder, "order-covariance", proj, a.check)
    print("verified", len(rms), "held-out errors and", len(proj), "decompositions")
