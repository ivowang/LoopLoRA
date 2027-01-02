"""Scores in percentage points, ordered (retained, acquired). No Torch needed."""

from collections import Counter
from itertools import combinations
import numpy as np

from . import MASKS, ROWS, BUDGETS

PAIR = ("binary_alternation", "binary_matrix")
ALL = MASKS + tuple(f"u{k}" for k in range(1, 8))
GRID = ("0000",) + ALL[16:] + ("1111",)
U = [ALL.index(k) for k in GRID]
SHAPE = (len(PAIR), len(BUDGETS), ROWS, len(ALL))


def panel(y):
    y = np.asarray(y)
    if y.shape != SHAPE or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected 2 x 3 x 256 x 23 pass flags")
    return y.astype(np.int8)


def encode(y):
    result = []
    for name, cube in zip(PAIR, panel(y), strict=True):
        count = Counter(
            "".join(map(str, v)) for v in cube.transpose(1, 0, 2).reshape(ROWS, -1)
        )
        result.extend(
            dict(task=name, bits=bits, n=n) for bits, n in sorted(count.items())
        )
    return result


def decode(rows):
    out = []
    for task in PAIR:
        group = [r for r in rows if r["task"] == task]
        if sum(int(r["n"]) for r in group) != ROWS or any(
            len(r["bits"]) != len(BUDGETS) * len(ALL)
            or set(r["bits"]) - set("01")
            or int(r["n"]) < 1
            for r in group
        ):
            raise ValueError("Wrong question coverage")
        x = np.array(
            [list(map(int, r["bits"])) for r in group for _ in range(int(r["n"]))]
        )
        out.append(x.reshape(ROWS, len(BUDGETS), len(ALL)).transpose(1, 0, 2))
    y = panel(out)
    if encode(y) != [dict(r, n=int(r["n"])) for r in rows]:
        raise ValueError("Non-canonical anonymous counts")
    return y


def gap(p, ref):
    """Maximum over w in [0,1] of the minimum affine advantage."""
    p = np.asarray(p, float)
    ref = np.asarray(ref, float)
    if (
        p.shape != (2,)
        or ref.ndim != 2
        or ref.shape[1] != 2
        or len(ref) == 0
        or not np.isfinite(p).all()
        or not np.isfinite(ref).all()
    ):
        raise ValueError("Expected finite pairs")
    origin = ref[:, 1]
    slopes = ref[:, 0] - ref[:, 1]
    w = {0.0, 1.0}
    for i, j in combinations(range(len(ref)), 2):
        if slopes[i] != slopes[j]:
            x = (origin[i] - origin[j]) / (slopes[j] - slopes[i])
            if 0 < x < 1:
                w.add(float(x))
    d = p - ref
    return max((float(np.min(a * d[:, 0] + (1 - a) * d[:, 1])), a) for a in sorted(w))


def certificate(p, ref):
    """Also solve the dual by checking mixtures of all pairs of reference points."""
    g, w = gap(p, ref)
    d = np.asarray(p, float) - ref
    candidates = [(float(max(r)), i, i, 1.0) for i, r in enumerate(d)]
    diff = d[:, 0] - d[:, 1]
    for i, j in combinations(range(len(ref)), 2):
        if diff[i] != diff[j]:
            a = float(diff[j] / (diff[j] - diff[i]))
            if 0 < a < 1:
                candidates.append((float(max(a * d[i] + (1 - a) * d[j])), i, j, a))
    dual, i, j, a = min(candidates)
    if abs(dual - g) > 1.0e-8:
        raise ValueError("Disagreement between primal and dual")
    return g, w, i, j, a


def bounds(p, ref, h, coincident=None):
    """Only a shared experimental condition has an identically zero contrast."""
    delta = np.full(np.asarray(ref).shape, h, dtype=float)
    if coincident is not None:
        if not np.array_equal(p, ref[coincident]):
            raise ValueError("Different scores for shared arm")
        delta[coincident] = 0.0
    return gap(p, ref)[0], gap(p, ref + delta)[0], gap(p, ref - delta)[0]


def width(y, reps=10000):
    """Simultaneous paired bootstrap over every schedule versus shared-grid pair."""
    rng = np.random.default_rng(20270102)
    maxerr = np.zeros(reps)
    for task in panel(y):
        # Shared task item draw for all budgets, administrations and references.
        weights = (
            rng.multinomial(ROWS, np.full(ROWS, 1.0 / ROWS), size=reps).astype(float)
            - 1
        )
        for r in task:
            err = weights @ r
            # max_ij |e_i - e_j| over all 16 x 9 comparisons
            a, b = err[:, :16], err[:, U]
            maxerr = np.maximum(
                maxerr, np.maximum(a.max(1) - b.min(1), b.max(1) - a.min(1))
            )
    return float(np.quantile(maxerr, 0.95, method="higher")) * 100.0 / ROWS
