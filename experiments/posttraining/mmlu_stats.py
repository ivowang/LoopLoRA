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
