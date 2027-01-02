"""A revealed-choice lower bound on failures of question-independent label shifts."""

from functools import lru_cache
import numpy as np


def backwards(m, order):
    return int(sum(m[i, j] for k, i in enumerate(order) for j in order[:k]))


def reversal_bound(m, last_cost=None):
    # Put one choice last. Its outgoing edges to all preceding choices are inconsistent.
    m = np.asarray(m)
    n = len(m)
    if (
        not 3 <= n <= 10
        or m.shape != (n, n)
        or m.dtype.kind not in "ui"
        or np.min(m) < 0
    ):
        raise ValueError("Expected nonnegative transition counts over 3–10 letters")
    if last_cost is None:
        last_cost = np.zeros(n, dtype=np.int64)

    @lru_cache(None)
    def solve(mask):
        if not mask:
            return 0, ()
        opts = [i for i in range(n) if (mask >> i) & 1]
        possibilities = []
        for last in opts:
            cost, ordering = solve(mask ^ (1 << last))
            cost += sum(int(m[last, j]) for j in opts if j != last)
            if mask == (1 << n) - 1:
                cost += int(last_cost[last])
            possibilities.append((cost, (*ordering, last)))
        return min(possibilities)

    best, order = solve((1 << n) - 1)
    if backwards(m, order) + last_cost[order[-1]] != best:
        raise ValueError("Inconsistent count")
    return best, order


def binary_bound(a):
    # To gain the correct answer, we must choose exactly the new letter.
    # To lose it, any other letter suffices, but an old winner receiving
    # the largest shift cannot be displaced.
    return reversal_bound(a[:, :, 1], last_cost=a[:, :, 2].sum(axis=1))


def counts(n, x, y, gold):
    values = np.asarray([x, y, gold])
    if (
        values.ndim != 2
        or values.dtype.kind not in "ui"
        or np.any(values < 0)
        or np.any(values >= n)
    ):
        raise ValueError("Invalid answer")
    win = 2 * (x == gold).astype(int) + (y == gold).astype(int)
    # Last dimension: neither, only y, only x, both. Use x→y.
    return np.bincount(
        (x.astype(np.int64) * n + y) * 4 + win, minlength=n * n * 4
    ).reshape(n, n, 4)


def summarize(a):
    n = len(a)
    if a.shape != (n, n, 4) or np.min(a) < 0:
        raise ValueError("Malformed distribution")
    all_edges = a.sum(2)
    both = a[:, :, 3]
    flips = a[:, :, 1:3].sum(2)
    if np.trace(flips) != 0 or np.trace(both) != both.sum():
        raise ValueError("Wrong label or answer")
    total = int(all_edges.sum())
    changed = int(total - np.trace(all_edges))
    errors = int(flips.sum())
    minimum, order = reversal_bound(all_edges)
    flip_min, fo = reversal_bound(flips)
    binary_min, bo = binary_bound(a)
    if not 0 <= binary_min <= flip_min <= minimum:
        raise ValueError("Incorrect nesting of lower bounds")
    return dict(
        total=total,
        changed=changed,
        flips=errors,
        net=int(a[:, :, 1].sum() - a[:, :, 2].sum()),
        to_A=int(all_edges[1:, 0].sum()),
        from_A=int(all_edges[0, 1:].sum()),
        a_outside=int(changed - all_edges[1:, 0].sum()),
        a_outside_flips=int(errors - flips[1:, 0].sum()),
        outside=minimum,
        outside_flips=flip_min,
        outside_scores=binary_min,
        order="".join(chr(65 + i) for i in order),
        flip_order="".join(chr(65 + i) for i in fo),
        binary_order="".join(chr(65 + i) for i in bo),
    )
