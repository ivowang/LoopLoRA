"""Within-task paired prompt resampling. First row is always the observed point."""

from functools import lru_cache
from hashlib import sha256

import numpy as np

SIDES = ("old", "recent", "new")
QUANTILES = ("mean", "lo", "hi", "leave_min", "leave_max")

DRAWS = 2000
CORE = ("state", "paired", "shuffle", "diff")
FOILS = ("state", "shuffle", "diff", "all", "current")
SCOPES = ("pair", "core")


@lru_cache(maxsize=128)
def weights(bench, task, ids, draws):
    n = len(ids)
    s = sha256(f"paired-11/{bench}/{task}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(s, "big"))
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    order = np.argsort(ids)
    w = np.ones((1 + draws, n), dtype=np.float64)
    w[1:, order] = counts
    w /= n
    w.flags.writeable = False
    return w


class Design:
    """A question has the same bootstrap multiplicity at each exposure, in both models."""

    def __init__(self, bench, tasks, ids, task, draws=DRAWS):
        self.task = np.asarray(task)
        self.tasks = tasks
        self.new = len(tasks) - 1
        if (
            self.new < 1
            or len(ids) != len(task)
            or not np.array_equal(np.unique(task), np.arange(len(tasks)))
        ):
            raise ValueError("Incomplete task index.")
        self.weights = []
        self.idx = []
        for i, t in enumerate(tasks):
            w = np.flatnonzero(self.task == i)
            keep = tuple(ids[j] for j in w)
            if len(set(keep)) != len(keep):
                raise ValueError("Duplicate question in task.")
            self.weights.append(weights(bench, t, keep, draws))
            self.idx.append(w)
        self.sides = dict(old=range(self.new), recent=[self.new - 1], new=[self.new])

    def aggregate(self, x, side, mask=None, *, draws=True):
        """Old tasks are equal-weight units regardless of their panel sizes."""
        if len(x) != len(self.task):
            raise ValueError("Input is not aligned to the development panel.")
        ys = []
        for t in self.sides[side] if isinstance(side, str) else [side]:
            idx = self.idx[t]
            if mask is not None:
                idx = idx[mask[idx]]
                if not len(idx):
                    raise ValueError("Empty conditional subset.")
            view = np.asarray(x[idx], dtype=np.float64)
            if not np.isfinite(view).all():
                raise ValueError("Partial folds cannot be presented as complete.")
            if mask is not None or not draws:
                ys.append(view.mean(axis=0))
            else:
                shape = view.shape[1:]
                mat = self.weights[t] @ view.reshape(len(idx), -1)
                ys.append(mat.reshape(len(mat), *shape))
        return np.mean(ys, axis=0)

    def retention(self, residual, raw):
        def measure(side):
            ratio = divide(self.aggregate(residual, side), self.aggregate(raw, side))
            return np.nanmean(ratio.reshape(len(ratio), -1), 1)

        return measure("old"), measure("new")


def divide(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def effects(base, treated, kl, gain):
    arrays = [np.asarray(x, dtype=np.float64) for x in (base, treated, kl, gain)]
    base, treated, kl, gain = arrays
    ok = np.isfinite(treated)
    if (
        not np.array_equal(ok, np.isfinite(kl))
        or not np.array_equal(ok, np.isfinite(gain))
        or not np.isfinite(base).all()
        or np.any((base < 0) | (base > 1) | (treated < 0) | (treated > 1))
        or np.any(kl[ok] < -1.0e-11)
    ):
        raise ValueError("Different availability or invalid teacher-forced and greedy scores.")
    change = (treated - base) * 100
    return dict(
        kl=kl,
        nll_gain=gain,
        anchor=100 * base,
        score=100 * treated,
        change_pp=change,
        loss_pp=np.maximum(-change, 0.0),
        gain_pp=np.maximum(change, 0.0),
    )


def interpolate(kl, gain, task, fold, target, grid=None):
    """Use the first old-only crossing. No accuracy is estimated by interpolation."""
    from .evaluate import cost, crossing

    if grid is None:
        from .mechanism import GRID

        grid = GRID
    alpha = np.full(4, np.nan)
    x = np.full(len(task), np.nan)
    y = x.copy()
    for i in range(4):
        curve = [cost(row, task, fold, i) for row in kl]
        chosen = crossing(curve, target, grid)
        if chosen is None:
            continue
        j, a = chosen
        alpha[i] = a
        t = (a - grid[j]) / (grid[j + 1] - grid[j])
        keep = fold == i
        x[keep] = (1 - t) * kl[j, keep] + t * kl[j + 1, keep]
        y[keep] = (1 - t) * gain[j, keep] + t * gain[j + 1, keep]
    return dict(alpha=alpha, kl=x, gain=y)


def describe(data):
    """Rows are switches. Columns are point estimates then shared paired replicates."""
    if not len(data):
        return (None,) * 5
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Missing replicates or switches in an analysis set.")
    point = data[:, 0]
    lower, upper = np.quantile(data[:, 1:].mean(0), [0.025, 0.975])
    leave = (point.sum() - point) / (len(data) - 1) if len(data) > 1 else None
    return (
        point.mean(),
        lower,
        upper,
        leave.min() if leave is not None else None,
        leave.max() if leave is not None else None,
    )


def quantiles(values):
    return dict(zip(QUANTILES, describe(values), strict=True))


def conditional(index, values, half):
    """Observed estimates and paired prompt draws on the same set of questions."""
    mat = np.stack(list(values.values()), axis=1)
    result = {}
    for side in SIDES:
        agg = index.aggregate(mat, side)
        for i, name in enumerate(values):
            result[side + "_" + name] = agg[:, i]
    result["new_half_score"] = index.weights[-1] @ (100 * half)
    return result


def paired_indices(coverage, foil, scope):
    if scope not in SCOPES or foil not in FOILS:
        raise ValueError("Unknown comparison.")
    required = {"paired", foil} | (set(CORE) if scope == "core" else set())
    return sorted(i for i, s in coverage.items() if required.issubset(s))
