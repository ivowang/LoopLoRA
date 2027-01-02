"""Exact four-repetition interventions. Columns are bits in physical execution order."""

import math
import numpy as np
from experiments.order_scale.inference import matrix_ci
from . import MASKS, CHOICE, MATRICES

HALF = [3, 5, 6, 9, 10, 12]
PAIR = [0, 12, 3, 15]


def checked(z):
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 16 or len(x) < 1 or not np.isfinite(x).all():
        raise ValueError("Incomplete factorial")
    return x


def attribution(z):
    x = checked(z)
    terms = []
    for j in range(4):
        bit = 1 << (3 - j)
        v = np.zeros(len(x))
        for m in range(16):
            if m & bit:
                continue
            v += (x[:, m + bit] - x[:, m]) / (4 * math.comb(3, m.bit_count()))
        terms.append(v)
    phi = np.column_stack(terms)
    if not np.allclose(phi.sum(1), x[:, 15] - x[:, 0], atol=1e-11):
        raise ValueError("Attribution does not telescope")
    return phi


def margins(z):
    x = checked(z)
    before, early, late, after = x[:, PAIR].T
    values = dict(
        change=after - before,
        early_late=early - late,
        interaction=after - early - late + before,
        first_half=early - before,
        second_half=late - before,
    )
    for j, v in enumerate(attribution(x).T):
        bit = 1 << (3 - j)
        values["shapley" + str(j + 1)] = v
        values["only" + str(j + 1)] = x[:, bit] - before
        values["last" + str(j + 1)] = after - x[:, 15 - bit]
    return values


def sensitivity(values):
    v = np.asarray(values, dtype=float)
    denom = np.square(v - v.mean()).sum()
    if denom == 0:
        return None
    total = 0.0
    for j in range(5):
        x = v[[k for k in range(16) if k.bit_count() == j]]
        total += np.square(x - x.mean()).sum()
    return min(100.0, 100.0 * total / denom)


def rounded(v):
    return round(float(v), 8)


def contrasts(z):
    x = checked(z)
    values = margins(x)
    m = x.mean(0)
    row = dict(
        n=len(x),
        before=rounded(m[0]),
        early=rounded(m[12]),
        late=rounded(m[3]),
        after=rounded(m[15]),
    )
    c = np.stack(list(values.values()), axis=1)
    avg, lo, hi = matrix_ci(c) if len(x) > 1 else [c[0]] * 3
    for j, name in enumerate(values):
        row[name] = rounded(avg[j])
        if len(x) > 1:
            row[name + "_lo"] = rounded(lo[j])
            row[name + "_hi"] = rounded(hi[j])
    for k, op in (("high", np.argmax), ("low", np.argmin)):
        i = HALF[op(m[HALF])]
        row[k] = rounded(m[i])
        row[k + "_mask"] = MASKS[i]
    row["two_mean"] = rounded(m[HALF].mean())
    fraction = sensitivity(m)
    row["position_pct"] = "" if fraction is None else rounded(fraction)
    return row


def old_groups(hit):
    y = np.asarray(hit, dtype=bool)
    rows = [{} for _ in MASKS]
    for p, q, name in (
        (1, 0, "old_hit_new_miss"),
        (0, 1, "old_miss_new_hit"),
        (1, 1, "both_hit"),
        (0, 0, "neither_hit"),
    ):
        keep = (y[:, 0] == p) & (y[:, -1] == q)
        for j, r in enumerate(rows):
            r[name + "_n"] = int(keep.sum())
            r[name] = int(y[keep, j].sum())
    return rows


def by_mask(task, d):
    answer = d["correct"]
    examples = old_groups(answer)
    for i, (bits, r) in enumerate(zip(MASKS, examples, strict=True)):
        hits = answer[:, i]
        r.update(
            mask=bits,
            dose=bits.count("1"),
            n=len(hits),
            success=int(hits.sum()),
            valid=int(d["format_valid"][:, i].sum()),
            stopped=int(d["stop"][:, i].sum()),
            tokens=int(d["generated_tokens"][:, i].sum()),
        )
        if task in MATRICES:
            v = d["element_fraction"][:, i]
            sel = np.isfinite(v)
            r.update(
                aligned=int(sel.sum()),
                cells=rounded(100 * v[sel].mean()) if sel.any() else "",
            )
        if task == CHOICE:
            p = d["gold"] == 1
            v = d["choice"][:, i]
            r.update(
                true_n=int(p.sum()),
                false_n=int((~p).sum()),
                true_hit=int(hits[p].sum()),
                false_hit=int(hits[~p].sum()),
                predict_true=int((v == 1).sum()),
                predict_false=int((v == 0).sum()),
            )
    return examples


def digit_comparison(data):
    # For paired cell comparisons never replace invalid matrices with zero.
    x = 100 * data["element_fraction"][:, PAIR].astype(float)
    common = x[np.isfinite(x).all(1)]
    vals = dict(n_aligned=len(common))
    if len(common):
        for name, column in zip(
            ("before", "early", "late", "after"), common.T, strict=True
        ):
            vals[name] = rounded(column.mean())
        v = np.column_stack([common[:, 3] - common[:, 0], common[:, 1] - common[:, 2]])
        if len(common) > 1:
            estimate, lo, hi = matrix_ci(v)
            for j, k in enumerate(("change", "early_late")):
                vals[k] = rounded(estimate[j])
                vals[k + "_lo"] = rounded(lo[j])
                vals[k + "_hi"] = rounded(hi[j])
    return vals
