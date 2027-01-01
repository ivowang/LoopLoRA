"""Within-question cyclic contrasts, keeping questions as sampling units."""

import numpy as np


def measurements(gold, predicted):
    if not len(gold) or len(predicted) != len(gold):
        raise ValueError("Unmatched choices")
    rows = []
    for g, p in zip(gold, predicted, strict=True):
        k = len(p)
        if not 3 <= k <= 10 or g not in range(k) or any(y not in range(k) for y in p):
            raise ValueError("Out-of-range option")
        mapped = [(y - j) % k for j, y in enumerate(p)]
        hit = [v == g for v in mapped]
        rows.append(
            [
                hit[0],
                sum(hit) / k,
                sum(y == 0 for y in p) / k,
                sum(y == 0 and not h for y, h in zip(p, hit, strict=True)) / (k - 1),
                len(set(mapped)) == 1,
                all(hit),
            ]
        )
    return dict(
        zip(
            (
                "original",
                "accuracy",
                "choose_A",
                "wrong_A",
                "invariant",
                "always_correct",
            ),
            np.array(rows, dtype=float).T,
            strict=True,
        )
    )


def split_on_a(gold, seq, mixed):
    g, s, m = map(np.asarray, (gold, seq, mixed))
    if not g.size or s.shape != g.shape or m.shape != g.shape or g.ndim != 1:
        raise ValueError("Unmatched groups")
    groups = dict(
        only_seq=(s == 0) & (m != 0),
        only_mixed=(m == 0) & (s != 0),
        both=(s == 0) & (m == 0),
        neither=(s != 0) & (m != 0),
        gold_A=g == 0,
        gold_nonA=g != 0,
    )
    out = []
    for k, v in groups.items():
        a, b = (s[v] == g[v]), (m[v] == g[v])
        out.append(
            dict(
                stratum=k,
                n=int(v.sum()),
                seq=int(a.sum()),
                mixed=int(b.sum()),
                win=int((a & ~b).sum()),
                loss=int((b & ~a).sum()),
                net=int(a.sum() - b.sum()),
            )
        )
    return out


def grouping(items, view):
    from .mmlu_check import screened_out

    if view not in ("all", "ten", "screened", "grouped"):
        raise ValueError("Unexpected subset")
    groups = {}
    for i, x in enumerate(items):
        if (view == "ten" and len(x["options"]) != 10) or (
            view == "screened" and screened_out(x)
        ):
            continue
        key = (
            (x["question"].strip(), tuple(sorted(x["options"])))
            if view == "grouped"
            else i
        )
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def average(fields, buckets):
    if not buckets:
        raise ValueError("No questions")
    sizes = np.array([len(g) for g in buckets])
    if not (sizes > 0).all():
        raise ValueError("Empty group")
    indices = np.concatenate(buckets)
    offsets = sizes.cumsum() - sizes
    return {
        k: np.add.reduceat(np.asarray(v, dtype=float)[indices], offsets) / sizes
        for k, v in fields.items()
    }


def contrasts(seq, mixed):
    from .analytics import paired

    if seq.keys() != mixed.keys():
        raise ValueError("Missing group")
    seq = dict(seq, gap_change=seq["accuracy"] - seq["original"])
    mixed = dict(mixed, gap_change=mixed["accuracy"] - mixed["original"])
    # Each fraction has denominator 1..10 before pooling at most two matching
    # questions. An integer grid avoids tiny false wins from distinct float sums.
    scale = 2 * 2520

    def as_counts(y):
        values = np.asarray(y) * scale
        rounded = np.rint(values)
        if not np.allclose(values, rounded, rtol=0, atol=1e-8):
            raise ValueError("Unexpected rotation or duplicate count")
        return rounded

    result = {}
    for k in seq:
        row = paired(as_counts(seq[k]), as_counts(mixed[k]))
        for key in ("first", "second", "diff", "low", "high"):
            row[key] /= scale
        result[k] = row
    return result


def positions(gold, predicted, k):
    if not len(gold) or any(len(p) != k for p in predicted):
        raise ValueError("Expected one fixed cardinality")
    hit = np.zeros(k, dtype=int)
    picked = np.zeros(k, dtype=int)
    for g, p in zip(gold, predicted, strict=True):
        if g not in range(k) or any(y not in range(k) for y in p):
            raise ValueError("Index outside menu")
        for j, y in enumerate(p):
            picked[y] += 1
            hit[y] += (g + j) % k == y
    return [
        dict(
            letter=chr(65 + i),
            n=len(gold),
            hit=int(hit[i]),
            select=int(picked[i]),
            wrong=int(picked[i] - hit[i]),
        )
        for i in range(k)
    ]
