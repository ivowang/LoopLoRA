"""Attribute the matched order gap to disjoint warm-start outcomes.

Keep one anonymous frequency distribution per origin. Contributions refer
to the full set of questions, including zeroes for absent origins.
"""

from collections import Counter

import numpy as np

from .analytics import paired

ORIGINS = {"hit": "起点答对", "error_a": "起点错选 A", "error_other": "起点错选其他"}
VERSIONS = {
    "primary": "首评",
    "fixed": "固定设置",
    "unshifted": "本次原序",
    "cyclic": "循环均值",
}
KEYS = ("both", "seq_only", "mix_only", "neither", "mix_wrong_a", "seq_wrong_a")


def patterns(gold, sizes, start, seq, mixed):
    """All inputs ordered by question then cyclic shift, labels in displayed coordinates."""
    counts = Counter()
    for g, k, b, s, m in zip(gold, sizes, start, seq, mixed, strict=True):
        r = len(b)
        if not 3 <= k <= 10 or g not in range(k) or r not in (1, k):
            raise ValueError("Invalid key or rotation length")
        cells = {h: [0] * len(KEYS) for h in ORIGINS}
        for j, (initial, left, right) in enumerate(zip(b, s, m, strict=True)):
            if any(x not in range(k) for x in (initial, left, right)):
                raise ValueError("Illegal option")
            correct = (g + j) % k
            h = (
                "hit"
                if initial == correct
                else ("error_a" if initial == 0 else "error_other")
            )
            a, z = left == correct, right == correct
            cell = cells[h]
            cell[2 * int(not a) + int(not z)] += 1
            cell[4] += int(a and not z and right == 0)
            cell[5] += int(z and not a and left == 0)
        for h, cell in cells.items():
            counts[h, k, r, *cell] += 1
    names = ("start", "options", "views", *KEYS)
    return [
        dict(zip(names, key, strict=True), questions=freq)
        for key, freq in sorted(counts.items())
    ]


def records(version, gold, sizes, pred):
    if version not in VERSIONS:
        raise ValueError("Unknown evaluation")
    out = []
    for obj in ("sft", "rl"):
        keys = ("start", f"seq-{obj}-192", f"mixed-{obj}-192")
        series = [pred[k] for k in keys]
        if version != "cyclic":
            series = [[[y] for y in column] for column in series]
        for row in patterns(gold, sizes, *series):
            if version == "cyclic" and row["options"] != row["views"]:
                raise ValueError("Incomplete rotations")
            out.append(dict(version=version, objective=obj, **row))
    return out


def summarize(rows, n, cyclic):
    """Recover the empirical distribution for each paired, question-level contrast."""
    if n <= 0 or {x["start"] for x in rows} != ORIGINS.keys():
        raise ValueError("Missing starts")
    data = {}
    denominators = {h: Counter() for h in ORIGINS}
    partition = Counter()
    # The least common multiple for lengths 1 to 10 avoids spurious floating-point wins.
    scale = 2520
    for h in ORIGINS:
        blocks = []
        for row in rows:
            if row["start"] != h:
                continue
            k, r, count = (int(row[x]) for x in ("options", "views", "questions"))
            values = [int(row[x]) for x in KEYS]
            both, seq, mix, neither, m_a, s_a = values
            visits = sum(values[:4])
            if (
                not 3 <= k <= 10
                or r != (k if cyclic else 1)
                or not 1 <= count <= n
                or min(values) < 0
                or visits > r
                or m_a > seq
                or s_a > mix
                or (cyclic and h == "error_a" and visits == r)
            ):
                raise ValueError("Invalid warm-start cell")
            denominators[h][k] += count
            partition[k] += count * visits
            block = [visits, both + seq, both + mix, seq, mix, m_a - s_a]
            blocks.extend([np.asarray(block, dtype=np.int64) * (scale // r)] * count)
        if len(blocks) != n:
            raise ValueError("Every question must enter each contrast once")
        share, left, right, seq, mix, wrong = np.stack(blocks).T
        out = paired(left, right)
        for key in ("first", "second", "diff", "low", "high"):
            out[key] /= scale
        for key, value in (
            ("share", share),
            ("seq_only", seq),
            ("mix_only", mix),
            ("wrong_a", wrong),
        ):
            out[key] = float(100 * value.mean() / scale)
        data[h] = out
    counts = denominators["hit"]
    if any(b != counts for b in denominators.values()) or partition != {
        k: v * (k if cyclic else 1) for k, v in counts.items()
    }:
        raise ValueError("Disjoint origins must cover every version")
    return data


def verify(data, start, seq, mixed):
    for total, expected in (
        (data["hit"]["share"], start),
        (sum(x["share"] for x in data.values()), 100),
        (sum(x["first"] for x in data.values()), seq),
        (sum(x["second"] for x in data.values()), mixed),
        (sum(x["diff"] for x in data.values()), seq - mixed),
    ):
        if not np.isclose(total, expected, rtol=0, atol=1e-7):
            raise ValueError("Contributions do not reconstruct the overall result")


def check_primary(data, ref):
    for field in ("seq_only", "mix_only"):
        for label, groups in (("kept", ("hit",)), ("new", ("error_a", "error_other"))):
            count = sum(data[g]["n"] * data[g][field] / 100 for g in groups)
            if abs(count - int(ref[f"{field}_{label}"])) > 1e-7:
                raise ValueError("Primary discordances changed")
