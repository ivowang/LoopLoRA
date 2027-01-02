"""Conditional paired item uncertainty. Each value is already a within-item contrast."""

from functools import lru_cache
import numpy as np

REPS = 10000
SEED = 20270102


def histogram(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected strata × questions")
    # All callers use discrete hits or differences of averages. Canonicalize roundoff.
    result = []
    for stratum in np.atleast_2d(x):
        levels, freq = np.unique(np.round(stratum, 12), return_counts=True)
        result.append(tuple(zip(levels.tolist(), freq.tolist(), strict=True)))
    return tuple(result)


def limits(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0, method="linear")


@lru_cache(maxsize=8192)
def from_hist(hist):
    if not hist:
        raise ValueError("No data")
    rng = np.random.default_rng(SEED)
    sums = np.zeros(REPS)
    point = 0.0
    for rows in hist:
        levels, counts = map(np.asarray, zip(*rows, strict=True))
        n = int(counts.sum())
        if (
            (counts < 1).any()
            or counts.dtype.kind not in "ui"
            or not np.isfinite(levels).all()
        ):
            raise ValueError("Bad frequency")
        point += np.sum(levels * counts) / n
        if len(levels) > 1:
            draw = rng.multinomial(n, counts / n, size=REPS)
            sums += np.sum(draw * levels, axis=1) / n
        else:
            sums += levels[0]
    lo, hi = limits(sums / len(hist))
    return tuple(float(v) for v in (point / len(hist), lo, hi))


def point_ci(x):
    return from_hist(histogram(x))


def percent(triplet):
    return tuple(round(100 * x, 6) for x in triplet)


@lru_cache(maxsize=8)
def bootstrap_weights(n):
    if n < 2 or n > 2048:
        raise ValueError("Matrix resampling reserved for small panels")
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n, np.full(n, 1 / n), size=REPS).astype(np.float64) / n


def matrix_ci(items):
    a = np.asarray(items, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected paired questions × measures")
    samples = bootstrap_weights(a.shape[0]) @ a
    lo, hi = limits(samples)
    return a.mean(0), lo, hi


def clusters(values, group):
    """Equal weight per distinct text/option multiset. Average its original IDs first."""
    x = np.asarray(values, dtype=np.float64)
    g = np.asarray(group)
    if len(g) != x.shape[-1] or g.ndim != 1 or not len(g):
        raise ValueError("Bad item groups")
    _, indices, n = np.unique(g, return_inverse=True, return_counts=True)
    flat = x.reshape(-1, len(g))
    grouped = np.stack([np.bincount(indices, weights=v) / n for v in flat])
    return grouped.reshape(*x.shape[:-1], len(n))
