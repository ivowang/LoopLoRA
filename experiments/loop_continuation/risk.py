"""Empirical top-mass risk, exact directional moments and the sketch-only control."""
import numpy as np


def tail(x, weights, alpha=.1):
    x, weights = np.asarray(x, float), np.asarray(weights, float)
    if not (len(x) == len(weights) > 0 and (weights >= 0).all() and
            weights.sum() > 0 and 0 < alpha <= 1):
        raise ValueError("Invalid tail")
    order = np.argsort(-x)
    weight = weights[order] / weights.sum()
    mass = np.minimum(weight, np.maximum(0, alpha-(np.cumsum(weight)-weight)))
    return float(mass @ x[order] / alpha)


def upper(means, stds, alpha=.1):
    u, v = means
    a, b = stds
    return u+np.abs(v)+np.sqrt((1-alpha)/alpha)*a+b/np.sqrt(alpha)


def risks(x, y, weights=None, alpha=.1):
    x, y = np.array(x, float), np.array(y, float)
    if weights is None:
        weights = np.ones_like(x)
    w = np.array(weights, float)/np.sum(weights)
    vals = np.stack([(x+y)*.5, (x-y)*.5])
    mu = vals@w
    sigma = np.sqrt((vals-mu[:,None])**2@w)
    worst = np.maximum(x, y)
    estimate = upper(mu, sigma, alpha)
    union = mu[0]+abs(mu[1])+np.sqrt((2-alpha)/alpha*(sigma@sigma))
    actual = tail(worst, w, alpha)
    if not (actual <= estimate+1e-8 and estimate <= union+1e-8):
        raise ArithmeticError("Broken directional bound")
    return dict(tail=actual, upper=float(estimate), marginal=float(union),
                unsafe=float(w@(worst >= 1)), all_unsafe=float(w@(x >= 1)), last_unsafe=float(w@(y >= 1)))


def hash_rows(i, q, buckets):
    """Each (task, question, statistic) has one signed bucket independent of order and batch shape."""
    out = np.zeros((2, buckets+1, len(q)))
    out[:,0] = 1
    for j, index in enumerate(q):
        rng = np.random.default_rng([101, i, 0, int(index)])
        out[np.arange(2), 1+rng.integers(buckets, size=2), j] = rng.choice([-1,1],size=2)
    return out


def centered(rows, values):
    """A direct small reference on the realized directions, no rank truncation."""
    u = values.mean(axis=1, keepdims=True)
    z = rows[:,1:] @ (values-u) / np.sqrt(values.shape[1])
    return np.concatenate((u,z),axis=1)


def between(i, buckets):
    rng = np.random.default_rng([101,i,1])
    e = np.zeros((2,buckets))
    e[np.arange(2),rng.integers(buckets, size=2)] = rng.choice([-1.,1.],size=2)
    return e


def merge(old, new, i, total):
    """Merge directional rows for equally weighted tasks with at least one selected event."""
    if old is None:
        if total != 1:
            raise ValueError("Missing previous rows")
        return new.copy()
    if total < 2:
        raise ValueError("Missing task count")
    p = 1./total
    out = np.empty_like(old)
    out[:,0] = (1-p)*old[:,0]+p*new[:,0]
    e = between(i, new.shape[1]-1)
    out[:,1:] = np.sqrt(1-p)*old[:,1:] + np.sqrt(p)*new[:,1:]
    out[:,1:] += np.sqrt(p*(1-p))*e[:,:,None]*(new[:,0]-old[:,0])[:,None]
    return out


def row_upper(a):
    return upper(a[:,0],np.linalg.norm(a[:,1:],axis=1))
