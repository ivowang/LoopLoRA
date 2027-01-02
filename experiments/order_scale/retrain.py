"""Technical retraining duplicates use a distinct namespace and do not add training seeds."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
from .compare import pct, MACRO
from .panels import (
    DOC,
    PUBLIC,
    SEEDS,
    INTERNAL,
    SUITES,
    ARC,
    MMLU,
    ref,
    emit,
    read_csv,
    recover,
)
from .transfer import CONTRASTS


FOLDER = DOC / "technical-repeat"
COPY = ("primary", "repeat")
ORDERS = ("MCI", "MIX", "RR")


def points():
    return [ref(s, "sft", o, 192) for s, o in product(SEEDS, ORDERS)] + [
        ref(211, "rl", "MCI", 192)
    ]


def keys():
    return [f"{copy}/{p}" for copy, p in product(COPY, points())]


def paired(x, y):
    if (
        x.shape != y.shape
        or not x.size
        or not all(np.isin(v, [0, 1]).all() for v in (x, y))
    ):
        raise ValueError("Aligned binary observations required")
    diff = y.astype(np.int16) - x.astype(np.int16)
    return dict(
        n=x.size,
        first=pct(x.mean()),
        second=pct(y.mean()),
        loss=int((diff < 0).sum()),
        gain=int((diff > 0).sum()),
        net=pct(diff.mean()),
        flipped=pct((diff != 0).mean()),
    )


def compare(y):
    if len(y) != len(keys()):
        raise ValueError("Wrong states")
    m = len(points())
    rows = [dict(key=k, **paired(y[i], y[m + i])) for i, k in enumerate(points())]
    # First nine states in each block form a complete seed × scheduler SFT design.
    a, b = y[:9], y[m : m + 9]
    table = np.stack((a, b)).reshape(2, len(SEEDS), len(ORDERS), -1).astype(float)
    if table.shape[-1] != a[0].size:
        raise ValueError("Expected fixed question set")
    pairs = []
    for i, s in enumerate(SEEDS):
        for x, z in CONTRASTS:
            p = table[:, i, ORDERS.index(x)] - table[:, i, ORDERS.index(z)]
            delta = p.mean(1)
            pairs.append(
                dict(
                    seed=s,
                    contrast=f"{x}-{z}",
                    primary=pct(delta[0]),
                    repeat=pct(delta[1]),
                    shift=pct(delta[1] - delta[0]),
                    matched_pct=pct((p[0] == p[1]).mean()),
                    same_direction=int((p[0] * p[1] > 0).sum()),
                    opposite_direction=int((p[0] * p[1] < 0).sum()),
                    both_zero=int(((p[0] == 0) & (p[1] == 0)).sum()),
                    one_zero=int(((p[0] == 0) ^ (p[1] == 0)).sum()),
                    n=p.shape[-1],
                )
            )
    other_seed = np.mean(
        [np.mean(table[:, i] != table[:, j]) for i, j in combinations(range(3), 2)]
    )
    other_schedule = np.mean(
        [
            np.mean(table[:, :, i] != table[:, :, j])
            for i, j in combinations(range(3), 2)
        ]
    )
    summary = dict(
        technical=pct((a != b).mean()),
        different_seed=pct(other_seed),
        different_schedule=pct(other_schedule),
    )
    return rows, pairs, summary


def readouts(panels):
    levels = [(k, "score", panels[k].success) for k in SUITES]
    levels.append(
        (MACRO, "score", np.stack([panels[k].success for k in INTERNAL], axis=1))
    )
    levels.extend((k, "A", panels[k].aux) for k in (ARC, MMLU))
    rows, pairs, gaps = [], [], []
    for name, mode, array in levels:
        r, c, d = compare(array)
        info = dict(suite=name, readout=mode)
        rows.extend(dict(info, **u) for u in r)
        pairs.extend(dict(info, **u) for u in c)
        gaps.append(dict(info, **d))
    return rows, pairs, gaps


def certify_rollouts(rows, stats):
    fields = ("tokens", "stop", "reward", "logp", "any")
    if (
        len(rows) != 192
        or int(stats["responses"]) != 96 * 192
        or stats["key"] != points()[-1]
    ):
        raise ValueError("Incomplete response comparisons")
    for t, r in enumerate(rows, 1):
        levels = [int(r[k]) for k in fields]
        if (
            int(r["step"]) != t
            or r["key"] != stats["key"]
            or min(levels) < 0
            or not max(levels[:-1]) <= levels[-1] <= min(96, sum(levels[:-1]))
        ):
            raise ValueError("Invalid rollout comparison")
    for k in fields:
        first = next((int(r["step"]) for r in rows if int(r[k])), 0)
        if first != int(stats["first_diff_" + k]) or sum(
            int(r[k]) for r in rows
        ) != int(stats["changed_" + k]):
            raise ValueError("Incorrect rollout summary")


def check_original(folder, main):
    for name in ("states", "scores"):

        def selected(rows, technical):
            ret = {}
            for row in rows:
                key = row["key"]
                if technical:
                    if not key.startswith("primary/"):
                        continue
                    key = key.removeprefix("primary/")
                if key in points():
                    idx = (key, row.get("suite"))
                    if idx in ret:
                        raise ValueError("Repeated state")
                    ret[idx] = {
                        k: v for k, v in row.items() if k not in ("index", "key")
                    }
            return ret

        source = selected(read_csv(main, name), False)
        if len(source) != len(points()) * (
            len(SUITES) if name == "scores" else 1
        ) or source != selected(read_csv(folder, name), True):
            raise ValueError("Not the primary study")


def run(folder, check, main=None):
    p = recover(folder, keys())
    m = len(points())
    states = read_csv(folder, "states")
    steps = read_csv(folder, "training")
    if [v["key"] for v in steps] != points():
        raise ValueError("Unexpected technical runs")
    certify_rollouts(read_csv(folder, "rollouts"), steps[-1])
    if main is not None:
        check_original(folder, main)
    for i, (x, y, r) in enumerate(zip(states[:m], states[m:], steps, strict=True)):
        if (
            any(x[k] != y[k] for k in ("warm", "evaluator", "verifier"))
            or x["session"] == y["session"]
            or r["primary_sha"] != x["adapter"]
            or r["repeat_sha"] != y["adapter"]
        ):
            raise ValueError("Mismatched technical models")
        if (
            int(r["matched_prompts"]) != 2304
            or int(r["matched_steps"]) != 192
            or not 0 <= int(r["first_weight_difference"]) <= 192
        ):
            raise ValueError("Incomplete training records")
        if i < 9 and (r["primary_tokens"] != r["repeat_tokens"] or r["device"] != "3"):
            raise ValueError("Different SFT conditions")
        if i == 9 and (r["device"] != "0" or int(r["responses"]) != 18432):
            raise ValueError("Different GRPO conditions")
    for name, rows in zip(
        ("effect", "schedule-shift", "sft-mismatches"), readouts(p), strict=True
    ):
        emit(folder, name, rows, check)
    print("verified", m, "technical replicates, each paired on", len(SUITES), "panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--main", type=Path, default=PUBLIC)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.check, args.main)
