"""Population summaries, paired dev-panel resampling and matched-gain interpolation."""

from functools import lru_cache
from hashlib import sha256

import numpy as np

REPEATS = 2000
LEVELS = np.linspace(0, 1, 5)
GOALS = (.50, .80)


@lru_cache(maxsize=64)
def weights(task, n):
    """The same question occupies the same bootstrap slot in either role or backbone."""
    if not task or n < 1:
        raise ValueError("Empty resampling stratum.")
    seed = int(sha256(f"3417:loop-switch:{task}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    matrix = rng.multinomial(n, np.ones(n)/n, size=REPEATS)
    data = np.vstack([np.ones(n), matrix])/n
    data.flags.writeable = False
    return data


def replicate(task, values):
    x = np.asarray(values)
    if x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("Expected contiguous observations by question.")
    estimates = weights(task, x.shape[0]) @ x
    estimates[0] = x.mean(axis=0, dtype=np.float64)
    return estimates


def macro(items):
    return np.mean([replicate(task, x) for task, x in items], axis=0)


def describe(replicates):
    x = np.asarray(replicates)
    if x.shape != (REPEATS+1,) or not np.isfinite(x).all():
        raise ValueError("Expected one estimate and finite resamples.")
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(mean=float(x[0]), lo=float(lo), hi=float(hi))


def delete_one(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected transition means.")
    loo = (x.sum()-x)/(len(x)-1) if len(x) > 1 else None
    return dict(avg=float(x.mean()), n=len(x), negative=int((x < 0).sum()),
                min=None if loo is None else float(loo.min()), max=None if loo is None else float(loo.max()))


def first_hit(gain, kl, target):
    """First upward intersection on a piecewise linear path. Unsupported targets stay NaN."""
    g = np.atleast_2d(np.asarray(gain, dtype=np.float64))
    risk = np.atleast_2d(np.asarray(kl, dtype=np.float64))
    y = np.broadcast_to(np.asarray(target, dtype=np.float64), (len(g),))
    if (g.ndim != 2 or g.shape != risk.shape or g.shape[1] != len(LEVELS) or not np.isfinite(g).all()
            or not np.isfinite(risk).all() or (g[:, 0] != 0).any() or (risk[:, 0] != 0).any()):
        raise ValueError("Expected aligned five-point curves that start at zero.")
    delta = np.diff(g, axis=1)
    idx = (g[:, :-1] < y[:, None]) & (g[:, 1:] >= y[:, None]) & (y[:, None] > 0)
    support = np.flatnonzero(idx.any(1))
    step = idx[support].argmax(1)
    w = (y[support] - g[support, step])/delta[support, step]
    scores = np.full(len(g), np.nan)
    alpha = scores.copy()
    scores[support] = risk[support, step]*(1-w) + risk[support, step+1]*w
    alpha[support] = LEVELS[step]*(1-w) + LEVELS[step+1]*w
    return dict(kl=scores, alpha=alpha, reversals=(delta < 0).sum(axis=1))


def switch(old, new, binary):
    a = np.asarray(old, dtype=float)
    b = np.asarray(new, dtype=float)
    if (a.ndim != 1 or not len(a) or a.shape != b.shape or not np.isfinite([a, b]).all()
            or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1):
        raise ValueError("Expected paired generation scores.")
    if binary and (not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all()):
        raise ValueError("Continuous score treated as binary.")
    return dict(wrong=int((a > b).sum()) if binary else None, right=int((a < b).sum()) if binary else None,
                down=float(np.maximum(a-b, 0).mean()), up=float(np.maximum(b-a, 0).mean()))


def components(array):
    k = np.asarray(array, dtype=np.float64)
    if k.ndim != 3 or k.shape[1] != k.shape[2] or not np.isfinite(k).all():
        raise ValueError("Expected per-question covariance matrices.")
    pooled = k.mean(0)
    s, j = float(pooled.trace()), float(pooled.sum())
    return dict(S=s, J=j, X=j-s, rho=j/s if s > 1.e-12 else None)


def finite(all_calls, single, signs=None):
    total = float(np.sum(single))
    result = dict(together=float(all_calls), separate=total, excess=float(all_calls-total))
    if signs is not None:
        if len(signs) != 2**len(single):
            raise ValueError("Incomplete sign set.")
        avg = float(np.mean(signs))
        result.update(signed=avg, excess_signs=float(all_calls-avg))
    return result
