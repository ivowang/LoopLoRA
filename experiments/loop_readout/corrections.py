"""Compare d4 on the same questions and option orders, stratified by both d3 outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import numpy as np
from experiments.order_scale.inference import bootstrap_weights
from experiments.order_scale.panels import read_csv, emit
from .design import N_TEST, N_CAL, K
from .measure import coordinate, choice
from .report import prepare
from .transitions import FOLDER

CLASSES = (
    "both_wrong",
    "same_wrong",
    "different_wrong",
    "both_right",
    "seq_right",
    "mix_right",
)
SPLIT = (0, 3, 4, 5)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def cohorts(x, y, g):
    need(
        g.ndim == 2
        and g.shape[1] in (3, K)
        and x.shape == y.shape == (2, *g.shape)
        and np.isin(x, range(K)).all()
        and np.isin(y, range(K)).all()
        and np.isin(g, range(K)).all(),
        "Different question order",
    )
    a, b = x[0] == g, y[0] == g
    left, r = x[1] == g, y[1] == g
    neither = ~a & ~b
    same = x[0] == y[0]
    masks = [neither, neither & same, neither & ~same, a & b, a & ~b, ~a & b]

    def block(keep):
        return np.column_stack(
            [
                (p & keep).sum(1)
                for p in (
                    np.ones_like(keep),
                    left & ~r,
                    ~left & r,
                    left & r,
                    ~left & ~r,
                )
            ]
        )

    return np.stack([block(m) for m in masks], axis=1)


def ratio(v, bootstrap):
    avail = v[:, 0] > 0
    if bootstrap or avail.all():
        y = np.full(len(v), np.nan)
        y[avail] = 100 * (v[avail, 1] - v[avail, 2]) / v[avail, 0]
        return y
    raise ValueError("Missing comparisons")


def rows(values):
    arr = np.asarray(values)
    total = arr[:, SPLIT, 0].sum()
    need(
        arr.ndim == 3
        and arr.shape[1:] == (6, 5)
        and len(arr) > 1
        and np.all(arr[:, SPLIT, 0].sum(1) == total // len(arr)),
        "Wrong thresholds",
    )
    w = bootstrap_weights(len(arr))
    out = []
    for j, name in enumerate(CLASSES):
        raw = arr[:, j]
        n, left, r, b, d = map(int, raw.sum(0))
        start = 1 if j == 4 else (-1 if j == 5 else 0)
        contrib = 100 * (raw[:, 1] - raw[:, 2] - start * raw[:, 0]) / (total / len(arr))
        lo, hi = np.quantile(w @ contrib, [0.025, 0.975])
        boot = w @ raw[:, :3]

        def point(z):
            return round(float(z), 6)

        ci = (
            np.quantile(ratio(boot, True), [0.025, 0.975])
            if np.all(boot[:, 0] > 0)
            else ("", "")
        )
        out.append(
            dict(
                subset=name,
                n=n,
                seq_only=left,
                mix_only=r,
                both=b,
                neither=d,
                seq=point(100 * (left + b) / n) if n else "",
                mix=point(100 * (r + b) / n) if n else "",
                gap=point(100 * (left - r) / n) if n else "",
                gap_lo=point(ci[0]) if ci[0] != "" else "",
                gap_hi=point(ci[1]) if ci[1] != "" else "",
                change=point(contrib.mean()),
                change_lo=point(lo),
                change_hi=point(hi),
            )
        )
    return out


def validate(data):
    need([r["subset"] for r in data] == list(CLASSES), "Missing cohorts")
    for k in ("n", "seq_only", "mix_only", "both", "neither"):
        need(
            int(data[0][k]) == int(data[1][k]) + int(data[2][k]),
            "Failed distractor partition",
        )
    total = sum(int(data[j]["n"]) for j in SPLIT)
    for j, row in enumerate(data):
        n, left, r, b, d = [
            int(row[k]) for k in ("n", "seq_only", "mix_only", "both", "neither")
        ]
        need(n == left + r + b + d and min(n, left, r, b, d) >= 0, "Cohort counts")
        if n:
            need(
                all(
                    abs(float(row[k]) - 100 * p / n) < 1e-6
                    for k, p in (("seq", left + b), ("mix", r + b), ("gap", left - r))
                ),
                "Gap changed",
            )
        else:
            need(row["gap"] == row["seq"] == row["mix"] == "", "Empty comparison")
        start = 1 if j == 4 else (-1 if j == 5 else 0)
        need(
            abs(float(row["change"]) - 100 * (left - r - n * start) / total) < 1e-6,
            "Invalid gain or loss contribution",
        )
    return total


def publish(folder, group, check):
    from .probe import verified
    from .inputs import selected, get
    from experiments.posttraining.common import verified_corpus

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    base = verified_corpus()["base_weights"]
    get("shift")
    raw, ids = selected()
    g = coordinate([raw[i]["answer_index"] for i in ids[N_CAL : N_CAL + N_TEST]])
    keys, pairs = prepare(group)
    predictions = {
        k: choice(verified("shift", k, base)[2:4, N_CAL:, :, 0, :]) for k in keys
    }
    store = defaultdict(list)
    result = []

    def add(seed, o, t, x):
        result.extend(dict(seed=seed, objective=o, order=t, **r) for r in rows(x))

    for s, o, t, k, later in pairs:
        v = cohorts(predictions[k], predictions[later], g)
        store[o, t].append(v)
        add(s, o, t, v)
    if group == "main":
        for (o, t), batch in store.items():
            need(len(batch) == 3, "Incomplete seeds")
            add("mean", o, t, np.sum(batch, axis=0))
    emit(folder, group + "-corrections", result, check)
    audit(folder, group)


def audit(folder, group):
    raw = read_csv(folder, group + "-corrections")
    pairs = [r for r in read_csv(folder, group + "-pairs") if r["loop"] == "4-3"]
    need(len(raw) == len(pairs) * len(CLASSES), "Missing partitions")
    for r in pairs:
        obs = [
            a for a in raw if all(a[k] == r[k] for k in ("seed", "objective", "order"))
        ]
        n = validate(obs)
        need(n == N_TEST * K * (3 if r["seed"] == "mean" else 1), "Coverage")
        need(
            abs(sum(float(obs[j]["change"]) for j in SPLIT) - float(r["gap"])) < 4e-6,
            "Changed fourth versus third contrast",
        )
    print("verified", len(pairs), "cohort decompositions")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "main"))
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files:
        publish(a.folder, a.group, a.check)
    else:
        audit(a.folder, a.group)
