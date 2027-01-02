"""Compare delivery length and failure types from anonymous paired trajectories."""

import argparse
from collections import Counter
from itertools import product

import numpy as np

from . import panels, transfer, inference
from .panels import SEEDS, INTERNAL, OBJECTIVES, emit, read_csv
from .compare import MAIN

LIMITS = (128, 256, 512, 768, 1024)
SUCCESS = "pqrst"
FAIL = {"invalid_answer": "i", "execution_failed": "e", "wrong": "w"}
CAUSES = ("cap", "invalid", "execution", "wrong")
SUITES = {
    **{k: panels.SIZES[k] for k in INTERNAL},
    **{k: n for k, n in transfer.SIZES.items() if k != transfer.ART},
}
FOLDER = panels.DOC / "answer-budget" / "tables"
KEYS = transfer.endpoint_keys()[1:]


def code(r):
    n = r["n_tokens"]
    cap = r["end"] == "length"
    status = r["status"]
    if (
        type(n) is not int
        or not 1 <= n <= 1024
        or r["end"] not in ("stop", "length")
        or (cap and n != 1024)
        or r["score"] != (status == "pass")
        or (status != "pass" and status not in FAIL)
    ):
        raise ValueError("Invalid answer event")
    c = (
        SUCCESS[next(i for i, b in enumerate(LIMITS) if n <= b)]
        if r["score"]
        else FAIL[status]
    )
    return c.upper() if cap else c


def valid(z):
    if z.ndim != 2 or not z.size or not np.isin(z, list(SUCCESS + "TiIeEwW")).all():
        raise ValueError("Unsupported state")
    return z


def right(z):
    return np.isin(z, list(SUCCESS + "T"))


def limit(z):
    return np.isin(z, list("TIEW"))


def encode(name, x):
    if len(valid(x)) != len(KEYS):
        raise ValueError("Missing trained endpoint")
    return [
        dict(suite=name, bits=b, n=n)
        for b, n in sorted(Counter("".join(r) for r in x.T).items())
    ]


def decode(rows, name, n):
    if (
        name not in SUITES
        or any(
            r["suite"] != name
            or len(r["bits"]) != len(KEYS)
            or not 0 < int(r["n"]) <= n
            for r in rows
        )
        or sum(int(r["n"]) for r in rows) != n
    ):
        raise ValueError("Unmatched frequency table")
    z = np.array([list(r["bits"]) for r in rows for _ in range(int(r["n"]))]).T
    if encode(name, z) != [dict(r, n=int(r["n"])) for r in rows]:
        raise ValueError("Non-canonical records")
    if (
        name not in ("code", "humanevalplus", "mbppplus", "livecodebench_v6")
        and np.isin(z, ["e", "E"]).any()
    ):
        raise ValueError("Wrong judge")
    return z


def delivered(z, b):
    if b == 1024:
        return right(z)
    return np.isin(z, list(SUCCESS[: LIMITS.index(b) + 1]))


def paired(a, b):
    if valid(a).shape != valid(b).shape:
        raise ValueError("Unpaired items")
    ra, rb = right(a), right(b)
    final = ra.astype(int) - rb
    out = {"final": final}
    for n in LIMITS:
        ha, hb = delivered(a, n), delivered(b, n)
        net = ha.astype(int) - hb
        won, lost = (ha & ~rb).astype(int), (hb & ~ra).astype(int)
        d = (ra & rb) * net
        if not np.array_equal(net, won - lost + d):
            raise ValueError("Delivery identity")
        out.update(
            {
                "net_" + str(n): net,
                "win_" + str(n): won,
                "loss_" + str(n): lost,
                "both_" + str(n): d,
                "both_left_" + str(n): d == 1,
                "both_right_" + str(n): d == -1,
            }
        )
    for name, symbols in zip(CAUSES, ("IEW", "i", "e", "w"), strict=True):
        out[name + "_win"] = ra & np.isin(b, list(symbols))
        out[name + "_loss"] = rb & np.isin(a, list(symbols))
    for k in ("win", "loss"):
        if not np.array_equal(out[k + "_1024"], sum(out[c + "_" + k] for c in CAUSES)):
            raise ValueError("Failure partition")
    out["short_minus_final"] = out["net_512"] - final
    return out


def summary(parts, intervals):
    z = np.asarray(parts, dtype=float)
    if (
        z.ndim != 3
        or z.shape[1] != len(SEEDS)
        or not z.size
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected matched domain x seed x question")
    ans = dict(
        n=z.size,
        count=int(z.sum()),
        change=round(100 * z.mean(), 6),
        **{
            f"s{s}": round(100 * v, 6)
            for s, v in zip(SEEDS, z.mean((0, 2)), strict=True)
        },
    )
    if intervals:
        mean, low, high = inference.percent(inference.point_ci(z.mean(axis=1)))
        if abs(ans["change"] - mean) > 1.0e-5:
            raise ValueError("Mean changed")
        ans.update(low=low, high=high)
    return ans


def select(x, obj, arm):
    return x[[KEYS.index(panels.ref(s, obj, arm, 192)) for s in SEEDS]]


def compute(data, intervals=True):
    if set(data) != set(SUITES):
        raise ValueError("Incomplete suite collection")
    rates = []
    cross = []
    contrasts = []
    for name in (*SUITES, "mean"):
        group = INTERNAL if name == "mean" else [name]
        for obj, arm in product(OBJECTIVES, MAIN):
            arrays = [select(data[s], obj, arm) for s in group]
            for level in LIMITS:
                rates.append(
                    dict(
                        suite=name,
                        objective=obj,
                        arm=arm,
                        budget=level,
                        **summary([delivered(g, level) for g in arrays], intervals),
                    )
                )
            for status, c in {
                "pass": "p",
                "wrong": "w",
                "invalid_answer": "i",
                "execution_failed": "e",
            }.items():
                for cap in (0, 1):
                    flags = [
                        (limit(x) == cap)
                        & (right(x) if c == "p" else np.isin(x, [c, c.upper()]))
                        for x in arrays
                    ]
                    cross.append(
                        dict(
                            suite=name,
                            objective=obj,
                            arm=arm,
                            status=status,
                            cap=cap,
                            **summary(flags, False),
                        )
                    )
        for obj, (a, b) in product(OBJECTIVES, transfer.CONTRASTS):
            pieces = [
                paired(select(data[s], obj, a), select(data[s], obj, b)) for s in group
            ]
            for k in pieces[0]:
                # Counts are exact. Intervals for differences, including the
                # budget interaction, are computed from the paired items directly.
                flag = k.startswith(("net_", "both_")) and not k.startswith(
                    ("both_left_", "both_right_")
                )
                flag = flag or k in ("final", "short_minus_final")
                contrasts.append(
                    dict(
                        suite=name,
                        objective=obj,
                        left=a,
                        right=b,
                        measure=k,
                        **summary([p[k] for p in pieces], intervals and flag),
                    )
                )
    return {"rates": rates, "verdicts": cross, "contrasts": contrasts}


def validate_proofs(data, proofs):
    keys = [(r["key"], r["suite"]) for r in proofs]
    if len(keys) != len(set(keys)) or set(keys) != set(product(KEYS, SUITES)):
        raise ValueError("Incomplete answer evidence")
    inputs = {}
    for r in proofs:
        k, n = r["key"], r["suite"]
        x = data[n][KEYS.index(k)]
        if (
            len(x) != int(r["n"])
            or int(right(x).sum()) != int(r["hit"])
            or inputs.setdefault(n, r["input"]) != r["input"]
            or any(
                len(r[h]) != 64 or set(r[h]) - set("0123456789abcdef")
                for h in ("input", "draw", "graded", "replay")
            )
        ):
            raise ValueError("Incorrect completion counts or identity")


def cross_check(data, proofs):
    main = panels.registry()
    dev = panels.recover(panels.PUBLIC, main)
    score, capped = transfer.verify(transfer.EXTERNAL)
    known = {
        (r["key"], r["suite"]): r
        for folder in (panels.PUBLIC, transfer.EXTERNAL)
        for r in read_csv(folder, "scores")
    }
    states = {
        (folder, r["key"]): r
        for folder in (panels.PUBLIC, transfer.EXTERNAL)
        for r in read_csv(folder, "states")
    }
    for r in proofs:
        k, n = r["key"], r["suite"]
        q = known[k, n]
        f = panels.PUBLIC if n in INTERNAL else transfer.EXTERNAL
        if (
            r["input"] != q["prompts"]
            or r["replay"] != states[f, k]["replay"]
            or r["draw"] != q["draw"]
            or r["graded"] != q["graded"]
        ):
            raise ValueError("Completion and primary proofs differ")
    for n, z in data.items():
        if n in INTERNAL:
            ix = [main.index(k) for k in KEYS]
            x, y = dev[n].success[ix], dev[n].aux[ix]
        else:
            x, y = score[n][1:], capped[n][1:]

        def patterns(y, a):
            return Counter(zip(map(tuple, y.T), map(tuple, a.T), strict=True))

        if patterns(right(z), limit(z)) != patterns(x, y):
            raise ValueError("Different joint scores " + n)


def rebuild(folder, check, compare):
    rows = read_csv(folder, "patterns")
    if set(r["suite"] for r in rows) != set(SUITES):
        raise ValueError("Unknown panel")
    data = {
        n: decode([r for r in rows if r["suite"] == n], n, size)
        for n, size in SUITES.items()
    }
    proofs = read_csv(folder, "proofs")
    validate_proofs(data, proofs)
    if compare:
        cross_check(data, proofs)
    for name, result in compute(data).items():
        emit(folder, name, result, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument(
        "--cross-check",
        action="store_true",
        help="also require full primary and external public reports",
    )
    args = cli.parse_args()
    rebuild(FOLDER, args.check, args.cross_check)
    print("Verified delivery curves for", len(SUITES), "suites")
