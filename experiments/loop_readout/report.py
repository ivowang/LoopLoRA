"""Aggregate paired item effects from authenticated private readouts."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np

from experiments.order_scale.design import SEEDS
from experiments.order_scale.inference import histogram, from_hist, percent, point_ci
from .design import N_CAL, N_TEST, N_CROSS, readout_names, choose
from .measure import measure, choice, selected, summarize_cross, comparisons, state
from .transitions import emit, FOLDER

RECORDED = (
    "gap",
    "offset",
    "rest",
    "zero",
    "warm",
    "unscaled",
    "canonical",
    "choose_a",
)
FRACTIONS = (
    "hit",
    "first",
    "first_error",
    "tie",
    "hit_tied",
    "canonical_hit",
    "first_tied",
    "canonical_tie",
    "canonical_tied",
)
LOOPS = (1, 2, 3, 4, "4-3")


def matched(x, y, warm, gold):
    results, counts = zip(
        *(comparisons(a, b, h, gold) for a, b, h in zip(x, y, warm, strict=True)),
        strict=True,
    )
    if len(results) != 4:
        raise ValueError("Need four native loops")
    return {k: np.stack([row[k] for row in results]) for k in results[0]}, list(counts)


def rounded(x):
    return float(np.round(x, 6))


def pair_rows(meta, items, counts):
    result = []
    freq = []
    for d in range(5):
        values = {k: x[d] if d < 4 else x[3] - x[2] for k, x in items.items()}
        row = dict(**meta, loop=LOOPS[d], questions=len(values["gap"]))
        for k, v in values.items():
            if k in RECORDED:
                h = histogram(v)
                m, lo, hi = percent(from_hist(h))
                row[k] = m
                row[k + "_lo"] = lo
                row[k + "_hi"] = hi
                freq.append(
                    dict(
                        **meta,
                        loop=LOOPS[d],
                        quantity=k,
                        hist=json.dumps(h[0], separators=(",", ":")),
                    )
                )
            else:
                row[k] = rounded(v.mean() * 100)
        for k in counts[0]:
            row[k] = counts[d][k] if d < 4 else ""
        result.append(row)
    return result, freq


def recover(freq):
    groups = {}
    for row in freq:
        k = row["quantity"]
        ident = tuple(
            (col, x) for col, x in row.items() if col not in ("quantity", "hist")
        )
        target = groups.setdefault(ident, dict(ident))
        if k in target or k not in RECORDED:
            raise ValueError("Unexpected distribution")
        items = tuple(tuple(z) for z in json.loads(row["hist"]))
        n = sum(z[1] for z in items)
        if target.setdefault("questions", n) != n:
            raise ValueError("Mismatched item population")
        target[k], target[k + "_lo"], target[k + "_hi"] = percent(from_hist((items,)))
    if not all(all(k in r for k in RECORDED) for r in groups.values()):
        raise ValueError("Missing distributions")
    return list(groups.values())


def distillation(z, pred):
    if (
        z.shape[:-1] != pred.shape
        or z.shape[-1] != 10
        or not np.isin(pred, np.arange(10)).all()
    ):
        raise ValueError("Wrong reference")
    maxval = z.max(-1)
    tie = (z == maxval[..., None]).sum(-1) > 1
    changed = choice(z) != pred
    return dict(
        n=int(changed.size),
        changed=int(changed.sum()),
        tie=int(tie.sum()),
        changed_ties=int((changed & tie).sum()),
        not_maximum=int((selected(z, pred) < maxval).sum()),
        mean_regret=rounded((maxval - selected(z, pred)).mean()),
    )


def cross_tables(key, cross, overlap, gold):
    result = []
    for i, (z, other) in enumerate(zip(cross, overlap, strict=True), 1):
        metric = summarize_cross(z, gold)
        metrics = {k: rounded(v.mean() * 100) for k, v in metric.items()}
        same = z[:, :, 0, :]
        lo = point_ci(metric["letter"] - metric["slot"])
        m, lower, upper = percent(lo)
        pairs = distillation(same, choice(other))
        result.append(
            dict(
                key=key,
                loop=i,
                n=len(gold),
                **metrics,
                label_effect=m,
                lo=lower,
                hi=upper,
                overlap_changed=pairs["changed"],
                overlap_n=pairs["n"],
                overlap_mae=rounded(np.abs(same - other).mean()),
                overlap_max=rounded(np.abs(same - other).max()),
            )
        )
    return result


def state_rows(key, states, gold):
    out = []
    for i, x in enumerate(states, 1):
        v = measure(x, gold)
        if not np.isclose(
            sum(v[k].mean() for k in ("content_ms", "position_ms", "residual_ms")),
            np.square(x.z).mean(),
        ):
            raise ValueError("Non-orthogonal score split")
        metrics = {
            k: rounded(val.mean() * (100 if k in FRACTIONS else 1))
            for k, val in v.items()
        }
        out.append(
            dict(
                key=key,
                loop=i,
                n=len(gold),
                **metrics,
                scale=rounded(x.s),
                **{f"b_{chr(65 + j)}": rounded(b) for j, b in enumerate(x.b)},
            )
        )
    return out


def anchors(key, z, sel, archive):
    if key in readout_names("pilot"):
        pred = archive["cyclic"][readout_names("pilot").index(key), sel, :]
        if not np.array_equal(
            archive["fixed"][readout_names("pilot").index(key), sel], pred[:, 0]
        ):
            raise ValueError("Pilot readout mismatch")
        return [
            dict(key=key, view="all shifts", **distillation(z, pred)),
            dict(key=key, view="original", **distillation(z[:, :1], pred[:, :1])),
        ]
    if "@" not in key:
        # The pilot's intermediate checkpoints have no external panel.
        return []
    from experiments.order_scale.evaluate import folder, verified_draw, home, version
    from experiments.posttraining.records import panel_scores, read
    from experiments.posttraining.common import digest, sha

    checked = read(home(key) / "checked.json")
    f = folder(key, "mmlu_pro")
    if (
        checked["version"] != version()
        or checked["draw"] != digest(verified_draw(key))
        or checked["panels"]["mmlu_pro"]["hash"] != sha(f / "complete.json")
    ):
        raise ValueError("Unverified main comparison")
    rows, _ = panel_scores(f)
    from experiments.posttraining.mmlu_check import source

    raw = source()
    if any(rows[i]["uid"] != "mmlu_pro/" + str(raw[i]["question_id"]) for i in sel):
        raise ValueError("Reference IDs")
    pred = np.array([rows[i]["choice"] for i in sel])
    return [dict(key=key, view="original", **distillation(z[:, :1], pred[:, None]))]


def prepare(group):
    if group == "pilot":
        return choose(["pilot"]), [
            ("101", obj, "MCI", f"seq-{obj}-192", f"mixed-{obj}-192")
            for obj in ("sft", "rl")
        ]
    if group == "window":
        pairs = [
            ("101", obj, f"MCI-{t}", f"seq-{obj}-{t}", f"mixed-{obj}-{t}")
            for obj in ("sft", "rl")
            for t in ("064", "128")
        ]
        return ["start", *choose(["window"])], pairs
    if group == "main":
        pairs = [
            (str(s), o, a, f"{s}-{o}-{a}@192", f"{s}-{o}-MIX@192")
            for s, o, a in product(SEEDS, ("sft", "rl"), ("MCI", "RR"))
        ]
        return ["start", *choose([k for p in pairs for k in p[3:]])], pairs
    raise ValueError(group)


def bundle(results, counts):
    keys = results[0].keys()
    m = {k: np.mean([r[k] for r in results], axis=0) for k in keys}
    c = [
        {k: sum(row[k] for row in group) for k in group[0]}
        for group in zip(*counts, strict=True)
    ]
    return m, c


def export(group, folder_, check):
    from .pilot import saved
    from .probe import verified
    from .inputs import get, selected as pool
    from experiments.posttraining.common import verified_corpus

    base = verified_corpus()["base_weights"]
    keys, pairs = prepare(group)
    raw, sel = pool()
    sel = sel[N_CAL : N_CAL + N_TEST]
    gold = np.array([raw[i]["answer_index"] for i in sel])
    get("shift")
    if group == "pilot":
        get("cross")
    archive = saved()
    states = {}
    tables = {k: [] for k in ["levels", "anchors", "pairs", "item-effects"]}
    if group == "pilot":
        tables["letter-slot"] = []
    for key in keys:
        z = verified("shift", key, base)[:, :, :, 0, :]
        states[key] = [state(x, N_CAL) for x in z]
        tables["levels"].extend(state_rows(key, states[key], gold))
        tables["anchors"].extend(anchors(key, z[3, N_CAL:], sel, archive))
        if group == "pilot":
            c = verified("cross", key, base)
            tables["letter-slot"].extend(
                cross_tables(key, c, z[:, N_CAL : N_CAL + N_CROSS], gold[:N_CROSS])
            )
    aggregates = {}
    for seed, obj, order, x, y in pairs:
        result, ct = matched(states[x], states[y], states["start"], gold)
        for half, part in enumerate([slice(0, N_CAL // 2), slice(N_CAL // 2, None)], 1):

            def split(k):
                return [
                    state(v, N_CAL, part)
                    for v in verified("shift", k, base)[:, :, :, 0, :]
                ]

            r, _ = matched(split(x), split(y), states["start"], gold)
            result[f"offset_half{half}"] = r["offset"]
        target = aggregates.setdefault((obj, order), [])
        target.append((seed, result, ct))
    for (obj, order), items in aggregates.items():
        if group == "main":
            if len(items) != 3:
                raise ValueError("Missing seed")
            _, results, counts = zip(*items, strict=True)
            items.append(("mean", *bundle(results, counts)))
        for seed, r, ct in items:
            estimates, hist = pair_rows(
                dict(objective=obj, order=order, seed=seed), r, ct
            )
            tables["pairs"].extend(estimates)
            tables["item-effects"].extend(hist)
    for name, rows in tables.items():
        emit(folder_ / f"{group}-{name}.csv", rows, check)
    audit(folder_, group)


def read(path):
    with Path(path).open("r", encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(folder_, group):
    rows = read(folder_ / f"{group}-pairs.csv")
    keys, pairs = prepare(group)
    expected = {(obj, o, seed, str(d)) for seed, obj, o, _, _ in pairs for d in LOOPS}
    if group == "main":
        expected.update([(obj, o, "mean", d) for obj, o, _, d in expected])
    seen = {(r["objective"], r["order"], r["seed"], r["loop"]) for r in rows}
    if seen != expected or len(seen) != len(rows):
        raise ValueError("Missing or repeated paired effects")
    levels = read(folder_ / f"{group}-levels.csv")
    if {(r["key"], int(r["loop"])) for r in levels} != set(
        product(keys, range(1, 5))
    ) or len(levels) != 4 * len(keys):
        raise ValueError("Incomplete loop levels")
    if any(int(r["n"]) != N_TEST for r in levels):
        raise ValueError("Wrong held-out population")
    from_histograms = recover(read(folder_ / f"{group}-item-effects.csv"))
    for raw, computed in zip(rows, from_histograms, strict=True):
        if int(raw["questions"]) != N_TEST:
            raise ValueError("Incorrect number of test items")
        if raw["loop"] != "4-3":
            n = int(raw["total"])
            diff = int(raw["disagree"])
            if (
                n != N_TEST * 10 * (len(SEEDS) if raw["seed"] == "mean" else 1)
                or not 0 <= diff <= n
            ):
                raise ValueError("Incorrect number of predictions")
            for arm in ("x_to_y", "y_to_x"):
                if not (
                    0 <= int(raw[arm + "_exact"]) <= diff
                    and 0 <= int(raw[arm + "_spoil"]) <= n - diff
                ):
                    raise ValueError("Inconsistent transfer counts")
        if any(str(value) != raw[k] for k, value in computed.items()):
            raise ValueError("Effect or interval mismatch")
        a, b, ab, ba, gap, offset, rest = (
            float(raw[k]) for k in ("x", "y", "xy", "yx", "gap", "offset", "rest")
        )
        if (
            max(
                abs(a - b - gap),
                abs(offset + rest - gap),
                abs(offset - (a - ab + ba - b) / 2),
            )
            > 3e-6
        ):
            raise ValueError("Decomposition failure")
    print(group, "paired endpoints verified", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["pilot", "main", "window"])
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.from_files:
        export(args.group, args.folder, args.check)
    else:
        audit(args.folder, args.group)
