"""Freeze membership at loop three and test transfer across independently shifted labels."""

from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import os

import numpy as np
from experiments.order_scale.inference import matrix_ci, bootstrap_weights
from experiments.order_scale.panels import emit, read_csv
from .corrections import need, rows, cohorts, validate, CLASSES, SPLIT
from .design import N_TEST, N_CAL, N_CROSS, K
from .measure import state, coordinate
from .report import prepare
from .permutation import permutations, gold_slots, COUNT
from .permutation_effects import fit, decision, EPS
from .transitions import FOLDER

METHODS = ("raw", "global", "local")


def contributions(data):
    def counts(view):
        part = [r for r in data if r["view"] == view]
        need([r["subset"] for r in part] == list(CLASSES), "Missing outcomes")
        n, left, r, b = np.array(
            [
                [int(part[i][k]) for k in ("n", "seq_only", "mix_only", "both")]
                for i in SPLIT
            ],
            dtype=np.int64,
        ).T
        return n, left + b, r + b

    n, a, b = counts("raw")
    new, c, d = counts("local")
    need(np.array_equal(n, new), "Changed membership")
    return n, c - a, d - b


def tell_apart(shift, cross, gold):
    # For each displayed letter a, slot = a - marker rotation t and
    # content = slot - content shift r. Exclude standard numbering t=0.
    n = len(gold)
    need(
        cross.shape == (n, K, K, K)
        and shift.z.shape[0] >= n
        and np.isfinite(cross).all(),
        "Incomplete crossing",
    )
    c = np.asarray(cross[:, :, 1:, :], float)
    z = c - c.mean(-1, keepdims=True)
    t = np.arange(1, K)[None, None, :, None]
    r = np.arange(K)[None, :, None, None]
    a = np.arange(K)[None, None, None, :]
    p = (a - t) % K
    j = (p - r) % K
    anchor = (coordinate(gold)[:, :, None] + t[..., 0]) % K
    pref = shift.z[:n].mean(1)[:, None, None, :]
    content = np.take_along_axis(shift.c[:n, None, None, :], j, axis=-1)
    by_letter = z - pref
    by_slot = z - np.take_along_axis(pref, p, axis=-1)

    def hit(logits):
        return (
            (logits.max(-1, keepdims=True) - logits <= EPS).argmax(-1) == anchor
        ).mean((1, 2))

    def mse(residual):
        return ((residual - content) ** 2).mean((1, 2, 3))

    lhit, shit = hit(by_letter), hit(by_slot)
    lm, sm = mse(by_letter), mse(by_slot)
    return dict(
        raw=hit(z),
        letter=lhit,
        slot=shit,
        letter_minus_slot=lhit - shit,
        mse_letter=lm,
        mse_slot=sm,
        mse_slot_minus_letter=sm - lm,
    )


def combine(arrays):
    need(len(arrays) == 3, "Exactly three seeds")
    return np.sum(np.stack(arrays), axis=0)


def native_pairs(x, y, g):
    def moves(z):
        a, b = z[2:]
        third = decision(a.z)
        return [
            np.stack([third, decision(val)])
            for val in (b.z, b.z - b.offset, b.z - b.offset - b.conditional)
        ]

    return np.stack([cohorts(i, j, g) for i, j in zip(moves(x), moves(y), strict=True)])


def held_rows(values):
    need(
        values.shape == (len(METHODS), values.shape[1], len(CLASSES), 5)
        and np.all(values[:, :, :, 0] == values[0, :, :, 0]),
        "Redefined loop-3 memberships",
    )
    raw = values[0]
    out = []
    w = bootstrap_weights(len(raw))
    for name, x in zip(METHODS, values, strict=True):
        for j, row in enumerate(rows(x)):
            deltas = x[:, j, 1:4] - raw[:, j, 1:4]
            ds = deltas[:, 0] + deltas[:, 2]
            dm = deltas[:, 1] + deltas[:, 2]
            trip = np.column_stack([ds, dm, ds - dm])
            total = row["n"]
            denom = w @ raw[:, j, 0]
            ci_ok = (denom > 0).all()
            if ci_ok:
                ci = np.quantile(
                    (w @ trip) * 100 / denom[:, None], [0.025, 0.975], axis=0
                )
            changes = {}
            for i, k in enumerate(("seq_delta", "mix_delta", "delta_gap")):
                changes[k] = (
                    round(float(100 * trip[:, i].sum() / total), 6) if total else ""
                )
                for u, suffix in enumerate(("_lo", "_hi")):
                    changes[k + suffix] = round(float(ci[u, i]), 6) if ci_ok else ""
            out.append(dict(view=name, **row, **changes))
    return out


def different_labels(series):
    out = []
    for d, values in enumerate(series, 1):
        row = dict(loop=d, n=N_CROSS)
        means = matrix_ci(np.stack(list(values.values()), axis=1))
        for j, k in enumerate(values):
            for suffix, c in zip(("", "_lo", "_hi"), means, strict=True):
                row[k + suffix] = round(
                    float(c[j]) * (1 if k.startswith("mse") else 100), 8
                )
        out.append(row)
    return out


def publish(group, folder, check):
    from . import inputs, probe, permute_probe
    from experiments.posttraining.common import digest, verified_corpus
    from experiments.posttraining.records import read

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    inputs.get("shift")
    inputs.get("cross")
    permute_probe.get()
    raw, sel = inputs.selected()
    items = [raw[i] for i in sel[N_CAL : N_CAL + N_TEST]]
    p = np.stack([permutations(r["question_id"]) for r in items])
    stamp = read(inputs.target() / permute_probe.PANEL / "cache.json")
    need(
        stamp["selection"] == digest(sel) and stamp["order"] == digest(p.tolist()),
        "Wrong item permutation",
    )
    gold = np.array([r["answer_index"] for r in items])
    g = gold_slots(p, gold)
    base = verified_corpus()["base_weights"]
    keys, pairs = prepare(group)
    states = {}
    split = []
    scores = []
    for k in keys:
        shifts = probe.verified("shift", k, base)[:, :, :, 0, :]
        cross = probe.verified("cross", k, base)
        held = permute_probe.verified(k, base)
        a = [state(z, N_CAL) for z in shifts]
        states[k] = [fit(s, v, p) for s, v in zip(a, held, strict=True)]
        parts = [
            tell_apart(s, z, gold[:N_CROSS]) for s, z in zip(a, cross, strict=True)
        ]
        split.extend(dict(key=k, **r) for r in different_labels(parts))
    store = defaultdict(list)

    def put(seed, obj, order, data):
        scores.extend(
            dict(seed=seed, objective=obj, order=order, **r) for r in held_rows(data)
        )

    for seed, obj, order, x, y in pairs:
        v = native_pairs(states[x], states[y], g)
        store[obj, order].append(v)
        put(seed, obj, order, v)
    if group == "main":
        for (obj, order), z in store.items():
            put("mean", obj, order, combine(z))
    emit(folder, group + "-numbering", split, check)
    emit(folder, group + "-held-strata", scores, check)
    audit(group, folder)


def audit(group, folder):
    keys, pairs = prepare(group)
    split = read_csv(folder, group + "-numbering")
    if group == "pilot":
        original = {
            (r["key"], r["loop"]): r for r in read_csv(folder, "pilot-letter-slot")
        }
    need(
        [(r["key"], int(r["loop"])) for r in split]
        == [(k, j) for k in keys for j in range(1, 5)],
        "Missing letter permutations",
    )
    for r in split:
        need(
            int(r["n"]) == N_CROSS
            and abs(
                float(r["letter"]) - float(r["slot"]) - float(r["letter_minus_slot"])
            )
            < 2e-7
            and abs(
                float(r["mse_slot"])
                - float(r["mse_letter"])
                - float(r["mse_slot_minus_letter"])
            )
            < 2e-7,
            "Numbering error",
        )
        if group == "pilot":
            need(
                abs(float(r["raw"]) - float(original[r["key"], r["loop"]]["odd_hit"]))
                < 1.0e-6,
                "Original letter scores differ",
            )
    held = read_csv(folder, group + "-held-strata")
    original = [r for r in read_csv(folder, group + "-perm-pairs") if r["loop"] == "4"]
    need(
        len(held) == len(original) * len(METHODS) * len(CLASSES),
        "Incomplete held-out comparisons",
    )
    for p in original:
        data = [
            r for r in held if all(r[k] == p[k] for k in ("seed", "objective", "order"))
        ]
        for name in METHODS:
            obs = [r for r in data if r["view"] == name]
            n = validate(obs)
            need(
                n == N_TEST * COUNT * (3 if p["seed"] == "mean" else 1),
                "Different denominators",
            )
            diff = sum(int(obs[j]["seq_only"]) - int(obs[j]["mix_only"]) for j in SPLIT)
            need(
                abs(100 * diff / n - float(p[name])) < 1.0e-6,
                "Cannot recover the fourth-loop difference",
            )
            for a, b in zip(data[: len(CLASSES)], obs, strict=True):
                need(a["n"] == b["n"], "Changed cohort")
                if int(a["n"]) > 0:
                    for base, delta in (
                        ("seq", "seq_delta"),
                        ("mix", "mix_delta"),
                        ("gap", "delta_gap"),
                    ):
                        need(
                            abs(float(a[base]) + float(b[delta]) - float(b[base]))
                            < 3e-6,
                            "Changed adjustment",
                        )
    print(
        "verified",
        group,
        len(pairs),
        "paired panels",
        len(split),
        "letter masking comparisons",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "main"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files:
        publish(a.group, a.folder, a.check)
    else:
        audit(a.group, a.folder)
