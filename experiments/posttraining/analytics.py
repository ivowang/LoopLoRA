"""Question-level summaries. All percentages and differences are on a 0–100 scale."""

from statistics import mean, median

import numpy as np


def stage(domain):
    return ("math", "code", "if").index(domain) + 1


def ci(delta, seed=101, draws=10000):
    """Bootstrap paired differences via their empirical multinomial distribution."""
    unique, counts = np.unique(delta, return_counts=True)
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(delta), counts / len(delta), size=draws) @ unique
    return np.quantile(samples * (100.0 / len(delta)), [0.025, 0.975]).tolist()


def paired(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("Need matched question vectors")
    d = a - b
    lo, hi = ci(d)
    return dict(
        n=len(a),
        first=float(100 * a.mean()),
        second=float(100 * b.mean()),
        diff=float(100 * d.mean()),
        low=lo,
        high=hi,
        win=int((d > 0).sum()),
        loss=int((d < 0).sum()),
        tie=int((d == 0).sum()),
    )


def transfer(s, k):
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 2 or len(s) != 4 or k not in (1, 2, 3):
        raise ValueError("Invalid series")
    before, acquired, end = s[k - 1], s[k], s[-1]
    transitions = paired(end, acquired)
    return dict(
        start=float(s[0].mean() * 100),
        pre=float(before.mean() * 100),
        immediate=transitions["second"],
        final=transitions["first"],
        forward=float((before - s[0]).mean() * 100),
        gain=float((acquired - before).mean() * 100),
        remaining=transitions["diff"],
        forgotten=transitions["loss"],
        newly_correct=transitions["win"],
        retained=int(((end == 1) & (acquired == 1)).sum()),
        both_wrong=int(((end == 0) & (acquired == 0)).sum()),
        lo=transitions["low"],
        hi=transitions["high"],
    )


def decompose(seq, mix, k):
    a, b = (np.asarray(z, dtype=np.float64) for z in (seq, mix))
    if a.shape != b.shape or a.ndim != 2 or len(a) != 4 or not np.array_equal(a[0], b[0]):
        raise ValueError("Require shared start and same four stage panels")
    delta = a - b
    values = {
        "pre": delta[k - 1],
        "gain": delta[k] - delta[k - 1],
        "remaining": delta[-1] - delta[k],
        "final": delta[-1],
    }
    if not np.allclose(values["pre"] + values["gain"] + values["remaining"], values["final"]):
        raise ValueError("Nonadditive gap")
    out = {}
    for name, v in values.items():
        out[name + "_diff"] = float(100 * v.mean())
        out[name + "_lo"], out[name + "_hi"] = ci(v)
    return out


def product_terms(valid_before, correct_before, valid_after, correct_after, n):
    """Exact symmetric expansion of a product difference; no causal interpretation."""
    if not (
        0 < valid_before <= n
        and 0 < valid_after <= n
        and 0 <= correct_before <= valid_before
        and 0 <= correct_after <= valid_after
    ):
        raise ValueError("Need nonempty valid subsets with matching totals")
    q0, q1 = valid_before / n, valid_after / n
    p0, p1 = correct_before / valid_before, correct_after / valid_after
    return dict(
        frequency=100 * (q1 - q0) * (p1 + p0) / 2,
        conditional=100 * (p1 - p0) * (q1 + q0) / 2,
        net=100 * (correct_after - correct_before) / n,
        valid_before=valid_before,
        valid_after=valid_after,
        correct_before=correct_before,
        correct_after=correct_after,
        n=n,
    )


def aggregate(rows):
    n = len(rows)
    count = sum(r["score"] for r in rows)
    if not n:
        raise ValueError("Empty score panel")
    capped = sum(r["end"] == "length" and r["score"] for r in rows)
    result = dict(
        n=n,
        success=count,
        score=100 * count / n,
        length=mean(r["n_tokens"] for r in rows),
        median=median(r["n_tokens"] for r in rows),
        truncated=100 * mean(r["end"] == "length" for r in rows),
        truncated_passes=capped,
        without_truncated_passes=100 * (count - capped) / n,
        empty=100 * mean(r["empty"] for r in rows),
        invalid=100 * mean(r["status"] == "invalid_answer" for r in rows),
        execution_failed=100 * mean(r["status"] == "execution_failed" for r in rows),
    )
    if "fraction" in rows[0]:
        result["mean_constraints"] = 100 * mean(r["fraction"] for r in rows)
    if "loose" in rows[0]:
        result.update(
            loose=100 * mean(r["loose"] for r in rows),
            strict_constraints=100 * mean(z for r in rows for z in r["flags"]),
            loose_constraints=100 * mean(z for r in rows for z in r["loose_flags"]),
        )
    return result


def group_metrics(rows):
    if len(rows) % 8 or not rows:
        raise ValueError("Expected complete groups of eight")
    success = []
    for i in range(0, len(rows), 8):
        chunk = rows[i : i + 8]
        if len({r["uid"] for r in chunk}) != 1 or [r["sample"] for r in chunk] != list(range(8)):
            raise ValueError("Broken group")
        success.append(sum(r["score"] for r in chunk))
    totals = np.asarray(success)
    stats = aggregate(rows)
    return dict(
        groups=len(success),
        pass1=stats["score"],
        pass8=float(100 * np.mean(totals > 0)),
        variable=float(100 * np.mean((totals > 0) & (totals < 8))),
        all_zero=float(100 * np.mean(totals == 0)),
        all_one=float(100 * np.mean(totals == 8)),
        histogram=[success.count(j) for j in range(9)],
        **{k: v for k, v in stats.items() if k != "score"},
    )
