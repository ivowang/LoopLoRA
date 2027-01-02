"""Resolve loop 3 to 4 changes into gains, losses and changed wrong answers."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os
import numpy as np
from experiments.order_scale.inference import point_ci, percent
from experiments.order_scale.panels import read_csv, emit
from .design import N_TEST, N_CAL, readout_names, K
from .measure import coordinate, choice
from .report import prepare
from .transitions import FOLDER


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def moved(first, last, g):
    need(
        first.shape == last.shape == g.shape == (len(g), K)
        and np.isin([first, last, g], range(K)).all(),
        "Wrong choice arrays",
    )
    was, now = first == g, last == g
    out = dict(
        start=was,
        finish=now,
        gain=~was & now,
        lost=was & ~now,
        changed=first != last,
        switched_wrong=~was & ~now & (first != last),
        gain_from_a=~was & now & (first == 0),
        lost_to_a=was & ~now & (last == 0),
    )
    values = {k: v.mean(1) for k, v in out.items()}
    values["net"] = values["finish"] - values["start"]
    return values


def summarize(items):
    row = dict(n=len(items["net"]))
    for k, x in items.items():
        for suffix, v in zip(("", "_lo", "_hi"), percent(point_ci(x)), strict=True):
            row[k + suffix] = v
    check_row(row)
    return row


def check_row(row):
    def v(k):
        return float(row[k])

    need(
        abs(v("net") + v("lost") - v("gain")) < 3e-6
        and abs(v("changed") - v("gain") - v("lost") - v("switched_wrong")) < 4e-6
        and abs(v("net") - v("finish") + v("start")) < 3e-6,
        "Direction mismatch",
    )


def contrast(a, b):
    return summarize({k: a[k] - b[k] for k in a})


def publish(folder, group, check):
    from .probe import verified
    from .inputs import selected, get
    from .pilot import saved
    from experiments.posttraining.common import verified_corpus

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    base = verified_corpus()["base_weights"]
    get("shift")
    raw, ids = selected()
    ix = ids[N_CAL : N_CAL + N_TEST]
    g = coordinate([raw[j]["answer_index"] for j in ix])
    keys, pairs = prepare(group)
    archive = saved() if group == "pilot" else None
    level = {}
    anchor = []
    for k in keys:
        z = verified("shift", k, base)[:, N_CAL:, :, 0, :]
        a, b = choice(z[2]), choice(z[3])
        level[k] = moved(a, b, g)
        if group == "pilot":
            pred = archive["cyclic"][readout_names("pilot").index(k), ix, :]
            anchor.append(dict(key=k, **summarize(moved(b, pred, g))))
    emit(
        folder,
        group + "-loop-change",
        [dict(key=k, **summarize(v)) for k, v in level.items()],
        check,
    )
    if anchor:
        emit(folder, "pilot-backend-change", anchor, check)
    out = []
    store = defaultdict(list)
    for seed, obj, o, x, y in pairs:
        d = {k: level[x][k] - level[y][k] for k in level[x]}
        store[obj, o].append(d)
        out.append(dict(seed=seed, objective=obj, order=o, **summarize(d)))
    if group == "main":
        for (obj, o), samples in store.items():
            need(len(samples) == 3, "Missing seed")
            d = {k: np.mean([r[k] for r in samples], axis=0) for k in samples[0]}
            out.append(dict(seed="mean", objective=obj, order=o, **summarize(d)))
    emit(folder, group + "-loop-pairs", out, check)
    audit(folder, group)


def audit(folder, group):
    keys, pairs = prepare(group)

    def check(rows):
        for r in rows:
            need(int(r["n"]) == N_TEST, "Missing observations")
            check_row(r)

    raw = read_csv(folder, group + "-loop-change")
    levels = read_csv(folder, group + "-levels")
    need([r["key"] for r in raw] == keys, "Incomplete readouts")
    check(raw)
    refs = {(r["key"], r["loop"]): r for r in levels}
    for r in raw:
        for src, d in (("start", "3"), ("finish", "4")):
            need(
                abs(float(r[src]) - float(refs[r["key"], d]["hit"])) < 1e-6,
                "Other rotations",
            )
    p = read_csv(folder, group + "-loop-pairs")
    check(p)
    expected = [r for r in read_csv(folder, group + "-pairs") if r["loop"] == "4-3"]

    def uid(row):
        return row["seed"], row["objective"], row["order"]

    table = {uid(r): r for r in expected}
    need(len(p) == len(table) and set(map(uid, p)) == set(table), "Missing contrasts")
    for r in p:
        for s in ("", "_lo", "_hi"):
            need(
                abs(float(r["net" + s]) - float(table[uid(r)]["gap" + s])) < 2e-6,
                "Wrong gap interval",
            )
    if group == "pilot":
        bridge = read_csv(folder, "pilot-backend-change")
        rows = {
            r["key"]: r
            for r in read_csv(folder, "pilot-anchors")
            if r["view"] == "all shifts"
        }
        check(bridge)
        need([r["key"] for r in bridge] == keys, "Missing generation comparisons")
        for r in bridge:
            n = rows[r["key"]]
            need(
                abs(float(r["changed"]) * int(n["n"]) / 100 - int(n["changed"]))
                < 1.0e-3
                and abs(float(r["start"]) - float(refs[r["key"], "4"]["hit"])) < 1.0e-6,
                "Changed anchor",
            )
    print("verified", group, len(pairs), "loop comparisons")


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
