"""Offline reconstruction of eleven external panels from anonymous counts."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import numpy as np

from .panels import (
    DOC,
    PUBLIC,
    MMLU,
    SEEDS,
    OBJECTIVES,
    ref,
    registry,
    emit,
    recover,
    canonical_bits,
    read_bits,
    read_csv,
)
from .compare import pct, MAIN
from .inference import point_ci, percent

EXTERNAL = DOC / "external"
ART = "arc_challenge_test"
SIZES = dict(
    math500=500,
    gsm8k=1319,
    aime2024=30,
    aime2025=30,
    humanevalplus=164,
    mbppplus=378,
    ifeval=541,
    ifbench=300,
    arc_challenge_test=1172,
    livecodebench_v6=182,
)
CONTRASTS = (("MCI", "MIX"), ("RR", "MIX"), ("MCI", "RR"))


def endpoint_keys():
    return [
        "start",
        *(ref(s, obj, arm, 192) for s, obj, arm in product(SEEDS, OBJECTIVES, MAIN)),
    ]


def positions(keys, obj, arm):
    return [keys.index(ref(s, obj, arm, 192)) for s in SEEDS]


def packed(name, y, aux):
    if name not in SIZES or y.shape != aux.shape or y.ndim != 2 or not y.size:
        raise ValueError("Invalid paired panels")
    patterns = Counter(
        (canonical_bits(v), canonical_bits(a)) for v, a in zip(y.T, aux.T, strict=True)
    )
    return [
        dict(suite=name, n=n, score=v, aux=a) for (v, a), n in sorted(patterns.items())
    ]


def unpacked(name, rows, m, n):
    hit, aux = [], []
    for r in rows:
        k = int(r["n"])
        if r["suite"] != name or not 0 < k <= n - len(hit):
            raise ValueError("Invalid frequency")
        hit.extend([read_bits(r["score"], m)] * k)
        aux.extend([read_bits(r["aux"], m)] * k)
    if len(hit) != n:
        raise ValueError("Incomplete external items")
    y, z = np.array(hit).T, np.array(aux).T
    if packed(name, y, z) != [dict(r, n=int(r["n"])) for r in rows]:
        raise ValueError("Noncanonical external table")
    return y, z


def verify(folder):
    keys = endpoint_keys()
    states = read_csv(folder, "states")
    if [(int(r["index"]), r["key"]) for r in states] != list(enumerate(keys)):
        raise ValueError("Invalid external state order")
    raw = read_csv(folder, "anonymous-items")
    if set(r["suite"] for r in raw) != set(SIZES):
        raise ValueError("Incomplete transfer")
    y, z = {}, {}
    for name, n in SIZES.items():
        y[name], z[name] = unpacked(
            name, [r for r in raw if r["suite"] == name], len(keys), n
        )
    table = read_csv(folder, "scores")
    if [(r["key"], r["suite"]) for r in table] != list(product(keys, SIZES)):
        raise ValueError("Invalid score rows")
    for r in table:
        i, n = keys.index(r["key"]), r["suite"]
        if tuple(int(r[k]) for k in ("n", "hit", "aux")) != (
            SIZES[n],
            int(y[n][i].sum()),
            int(z[n][i].sum()),
        ):
            raise ValueError("Inconsistent transfer counts")
    return y, z


def matrix(keys, y):
    v = np.asarray(y)
    if v.ndim != 2 or len(v) != len(keys) or not v.size or not np.isin(v, [0, 1]).all():
        raise ValueError("Invalid binary result")
    return v.astype(np.int16)


def views():
    for j, s in enumerate(SEEDS):
        yield s, [j]
    yield "all", list(range(len(SEEDS)))


def base_rows(keys, suite, y):
    y = matrix(keys, y)

    def one(obj, order, s, z):
        gained = int(((z == 1) & (y[0] == 0)).sum())
        lost = int(((z == 0) & (y[0] == 1)).sum())
        hit = int(z.sum())
        if hit - z.shape[0] * y[0].sum() != gained - lost:
            raise ValueError("Unbalanced warm comparison")
        return dict(
            suite=suite,
            target=obj,
            order=order,
            seed=s,
            questions=y.shape[1],
            n=z.size,
            hit=hit,
            score=pct(z.mean()),
            gained=gained,
            lost=lost,
            delta=pct(z.mean() - y[0].mean()),
        )

    rows = [one("warm", "start", "shared", y[:1])]
    for obj, order in product(OBJECTIVES, MAIN):
        v = y[positions(keys, obj, order)]
        rows.extend(one(obj, order, s, v[idx]) for s, idx in views())
    return rows


def paired(keys, suite, y):
    y = matrix(keys, y)
    rows = []
    for obj, (a, b) in product(OBJECTIVES, CONTRASTS):
        u = y[positions(keys, obj, a)] - y[positions(keys, obj, b)]
        for s, idx in views():
            v = u[idx]
            diff, lo, hi = percent(point_ci(v.mean(0)))
            rows.append(
                dict(
                    suite=suite,
                    target=obj,
                    contrast=f"{a}-{b}",
                    seed=s,
                    questions=v.shape[1],
                    n=v.size,
                    wins=int((v == 1).sum()),
                    losses=int((v == -1).sum()),
                    warm_right_net=int(v[:, y[0] == 1].sum()),
                    warm_wrong_net=int(v[:, y[0] == 0].sum()),
                    diff=diff,
                    lo=lo,
                    hi=hi,
                )
            )
    return rows


def natural(keys, panel, total=158, with_a=27):
    panel.validate()
    if panel.name != MMLU:
        raise ValueError("MMLU-Pro only")
    y = matrix(keys, panel.success)
    by_id = defaultdict(list)
    for i, k in enumerate(panel.ids):
        by_id[k].append(i)
    if any(len(v) > 2 for v in by_id.values()):
        raise ValueError("Unexpected family")
    pairs = np.array(
        [
            sorted(v, key=lambda j: -int(panel.first_gold[j]))
            for v in by_id.values()
            if len(v) == 2
        ],
        dtype=int,
    )
    if pairs.shape != (total, 2) or (panel.first_gold[pairs[:, 1]] != 0).any():
        raise ValueError("Different gold structure")
    a = panel.first_gold[pairs[:, 0]] == 1
    if int(a.sum()) != with_a:
        raise ValueError("Different A subset")
    rows = []
    for k, v in zip(keys, y, strict=True):
        for label, group in (("all", pairs), ("A", pairs[a]), ("non-A", pairs[~a])):
            c = v[group]
            n = c.sum(1)
            row = dict(
                key=k,
                subset=label,
                pairs=len(c),
                both=int((n == 2).sum()),
                one=int((n == 1).sum()),
                neither=int((n == 0).sum()),
                score=pct(c.mean()),
                a_correct="",
                other_correct="",
                diff="",
                lo="",
                hi="",
            )
            if label == "A":
                diff, lo, hi = percent(point_ci(c[:, 0] - c[:, 1]))
                row.update(
                    a_correct=int(c[:, 0].sum()),
                    other_correct=int(c[:, 1].sum()),
                    diff=diff,
                    lo=lo,
                    hi=hi,
                )
            rows.append(row)
    return rows


def load(folder, main):
    keys = endpoint_keys()
    y, z = verify(folder)
    all_keys = registry()
    panels = recover(main, all_keys)
    rows = {r["key"]: r for r in read_csv(main, "states")}
    for state in read_csv(folder, "states"):
        p = state["key"]
        if any(
            state[k] != rows[p][k]
            for k in ("warm", "adapter", "qkv", "evaluator", "verifier")
        ):
            raise ValueError("Different external weights or evaluator")
    mm = panels[MMLU]
    ix = [all_keys.index(p) for p in keys]
    y[MMLU] = mm.success[ix]
    z[MMLU] = mm.aux[ix]
    return keys, y, z, panels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=EXTERNAL)
    ap.add_argument("--main", type=Path, default=PUBLIC)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    keys, y, _, panels = load(args.folder, args.main)
    for name, f in (("accuracy", base_rows), ("effects", paired)):
        rows = [r for k, v in y.items() for r in f(keys, k, v)]
        emit(args.folder, name, rows, args.check)
    pairs = natural(registry(), panels[MMLU])
    emit(args.folder, "reordered", pairs, args.check)
    print(
        "verified",
        len(keys),
        "states ×",
        len(y),
        "external tasks,",
        len(pairs) // 3,
        "MMLU-Pro states with natural pairs",
    )


if __name__ == "__main__":
    main()
