"""Paired changes on the three new permutations. Each question has weight one."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import numpy as np

from experiments.order_scale.inference import matrix_ci, histogram, from_hist, percent
from experiments.order_scale.panels import read_csv, emit
from .report import prepare, LOOPS
from .design import N_CAL, N_TEST
from .measure import state
from .permutation import permutations, foreign, gold_slots, need
from .permutation_effects import fit, margins, exchange, AXES
from .transitions import FOLDER

MSE = ("global_mse", "local_mse", "mse_gain")
PRIMARY = (
    "raw",
    "global",
    "local",
    "aligned",
    "local_minus_global",
    "local_minus_raw",
    *AXES,
)
SCALES = ("", "_unscaled", "_tied")


def levels(x, g, ix):
    rows = [margins(i, g, ix) for i in x]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def differential(x, y, g, ix, a=None, b=None):
    if a is None:
        a = levels(x, g, ix)
    if b is None:
        b = levels(y, g, ix)
    out = {k: a[k] - b[k] for k in a}
    for suffix in SCALES:
        effect = np.stack(
            [
                exchange(i, j, g, suffix != "_unscaled", suffix == "_tied")
                for i, j in zip(x, y, strict=True)
            ]
        )
        for j, k in enumerate(AXES):
            out[k + suffix] = effect[:, :, j]
    return out


def bundle(samples):
    need(
        len(samples) == 3 and all(x.keys() == samples[0].keys() for x in samples),
        "Need 3 seed pairs",
    )
    return {k: np.mean([x[k] for x in samples], axis=0) for k in samples[0]}


def score_rows(meta, series):
    rows = []
    history = []
    n = series["raw"].shape[1]
    need(
        all(x.shape == (4, n) and np.isfinite(x).all() for x in series.values()),
        "Different panels",
    )
    for j, d in enumerate(LOOPS):
        values = {k: x[j] if j < 4 else x[3] - x[2] for k, x in series.items()}
        desc = dict(**meta, loop=d, n=n)
        row = desc.copy()
        continuous = {
            k: v
            for k, v in values.items()
            if k in MSE or k.endswith("_tied") or k.endswith("_unscaled")
        }
        no_interval = {
            "foreign",
            "foreign_tied",
            "local_minus_other",
            "local_minus_other_tied",
        }
        continuous = {k: v for k, v in continuous.items() if k not in no_interval}
        res = matrix_ci(np.column_stack(list(continuous.values())))
        ci = {
            k: tuple(round(float(q[i]) * (1.0 if k in MSE else 100.0), 8) for q in res)
            for i, k in enumerate(continuous)
        }
        for k, v in values.items():
            if k in no_interval:
                row[k] = round(float(v.mean()) * 100, 6)
            else:
                if k in ci:
                    triple = ci[k]
                else:
                    h = histogram(v)
                    triple = percent(from_hist(h))
                    if k in PRIMARY:
                        history.append(
                            dict(
                                **desc,
                                metric=k,
                                hist=json.dumps(h[0], separators=(",", ":")),
                            )
                        )
                for suffix, w in zip(("", "_lo", "_hi"), triple, strict=True):
                    row[k + suffix] = w
        rows.append(row)
    return rows, history


def audit_effects(rows, hist, n):
    has_pairs = "content" in rows[0]
    expected = set(PRIMARY if has_pairs else PRIMARY[:-4])
    need(
        len(rows) == len(LOOPS)
        and [str(r["loop"]) for r in rows] == list(map(str, LOOPS))
        and len(hist) == len(LOOPS) * len(expected),
        "Missing repeated measurements",
    )
    for r in rows:
        d = str(r["loop"])
        counts = {
            r["metric"]: json.loads(r["hist"]) for r in hist if str(r["loop"]) == d
        }
        need(set(counts) == expected and int(r["n"]) == n, "Missing histograms")
        for word, h in counts.items():
            encoded = tuple((float(k), int(m)) for k, m in h)
            need(
                sum(m for _, m in encoded) == n
                and all(m > 0 for _, m in encoded)
                and np.isfinite([k for k, _ in encoded]).all(),
                "Not one observation per question",
            )
            obs = tuple(float(r[word + suffix]) for suffix in ("", "_lo", "_hi"))
            need(obs == percent(from_hist((encoded,))), "Paired estimates changed")
        for s in ("", "_tied"):
            for v in ("global", "raw", "other"):
                target = "foreign" if v == "other" else v
                need(
                    abs(
                        float(r["local" + s])
                        - float(r[target + s])
                        - float(r["local_minus_" + v + s])
                    )
                    < 4e-6,
                    "Misaligned correction",
                )
        need(
            abs(float(r["global_mse"]) - float(r["local_mse"]) - float(r["mse_gain"]))
            < 1e-7,
            "Invalid score residuals",
        )
        if has_pairs:
            for s in SCALES:
                target = "raw_tied" if s == "_tied" else "raw"
                need(
                    abs(sum(float(r[k + s]) for k in AXES) - float(r[target])) < 5e-6,
                    "Non-telescoping split",
                )
    for k in expected:
        need(
            abs(float(rows[3][k]) - float(rows[2][k]) - float(rows[4][k])) < 4e-6,
            "Fourth minus third changed",
        )


def describe(group):
    keys, pairs = prepare(group)
    names = [(seed, obj, o) for seed, obj, o, _, _ in pairs]
    if group == "main":
        names += sorted({("mean", obj, o) for _, obj, o in names})
    return keys, names


def publish(group, folder, check):
    from . import inputs, probe, permute_probe
    from experiments.posttraining.common import digest, sha, verified_corpus
    from experiments.posttraining.records import read

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    keys, pairs = prepare(group)
    base = verified_corpus()["base_weights"]
    raw, sel = inputs.selected()
    sub = [raw[i] for i in sel[N_CAL : N_CAL + N_TEST]]
    p = np.stack([permutations(x["question_id"]) for x in sub])
    g = gold_slots(p, np.array([r["answer_index"] for r in sub], int))
    ix = foreign([r["category"] for r in sub])
    permute_probe.get()
    d = inputs.target() / permute_probe.PANEL
    stamp = read(d / "cache.json")
    need(
        stamp["order"] == digest(p.tolist()) and stamp["selection"] == digest(sel),
        "Bad held-out permutation mapping",
    )
    fields = ("perm-levels", "perm-pairs", "perm-hist", "perm-proofs")
    out = {k: [] for k in fields}
    cal = {}
    scores = {}

    def add(meta, blocks, kind):
        rows, hist = score_rows(meta, blocks)
        audit_effects(rows, hist, N_TEST)
        out[kind].extend(rows)
        out["perm-hist"].extend(hist)

    for k in keys:
        reference = probe.verified("shift", k, base)[:, :, :, 0, :]
        new = permute_probe.verified(k, base)
        cal[k] = [
            fit(state(z, N_CAL), x, p) for z, x in zip(reference, new, strict=True)
        ]
        scores[k] = levels(cal[k], g, ix)
        add(dict(key=k), scores[k], "perm-levels")
        out["perm-proofs"].append(
            dict(
                key=k,
                original=sha(inputs.target() / "shift" / (k + ".json")),
                heldout=sha(d / (k + ".json")),
                permutations=stamp["order"],
            )
        )
    samples = defaultdict(list)
    for seed, obj, o, a, b in pairs:
        diff = differential(cal[a], cal[b], g, ix, scores[a], scores[b])
        samples[obj, o].append(diff)
        add(dict(seed=seed, objective=obj, order=o), diff, "perm-pairs")
    if group == "main":
        for (obj, o), sub in samples.items():
            add(dict(seed="mean", objective=obj, order=o), bundle(sub), "perm-pairs")
    for name, rows in out.items():
        emit(folder, group + "-" + name, rows, check)
    audit(group, folder)


def audit(group, folder):
    keys, pairs = describe(group)

    def desc(r):
        return (
            r.get("key", ""),
            r.get("seed", ""),
            r.get("objective", ""),
            r.get("order", ""),
        )

    expected = {(k, "", "", "") for k in keys} | {("", *t) for t in pairs}
    rows = defaultdict(list)
    history = defaultdict(list)
    for name in ("perm-levels", "perm-pairs"):
        for row in read_csv(folder, group + "-" + name):
            rows[desc(row)].append(row)
    for r in read_csv(folder, group + "-perm-hist"):
        history[desc(r)].append(r)
    need(set(rows) == set(history) == expected, "Partial comparison set")
    for k in expected:
        audit_effects(rows[k], history[k], N_TEST)
    for seed, obj, o, x, y in prepare(group)[1]:
        for a, b, c in zip(
            rows[x, "", "", ""],
            rows[y, "", "", ""],
            rows["", seed, obj, o],
            strict=True,
        ):
            for word in set(PRIMARY[:-4]) | {"foreign", "local_minus_other", *MSE}:
                need(
                    abs(float(a[word]) - float(b[word]) - float(c[word])) < 4e-6,
                    "Changed matched difference",
                )
    if group == "main":
        for seed, obj, o in pairs:
            if seed != "mean":
                continue
            pool = [
                rows["", s, obj, o]
                for s, j, t in pairs
                if j == obj and t == o and s != "mean"
            ]
            for i, r in enumerate(rows["", seed, obj, o]):
                for word in PRIMARY:
                    need(
                        abs(np.mean([float(p[i][word]) for p in pool]) - float(r[word]))
                        < 4e-6,
                        "Changed pooled mean",
                    )
    proof = read_csv(folder, group + "-perm-proofs")
    need(
        len(proof) == len(keys)
        and {r["key"] for r in proof} == set(keys)
        and len({r["permutations"] for r in proof}) == 1,
        "Incomplete permutation provenance",
    )
    print(
        "verified",
        group,
        len(keys),
        "states",
        len(pairs),
        "contrasts",
        N_TEST,
        "questions",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "main"))
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files:
        publish(a.group, a.folder, a.check)
    else:
        audit(a.group, a.folder)
