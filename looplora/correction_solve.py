"""Small active-set solves for a linear objective with old-task halfspaces and a ball."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Step:
    # x = scale * s + A.T @ coef. Nothing here scales with LoRA parameter count.
    scale: float
    coef: np.ndarray
    gain: float
    change: np.ndarray
    iterations: int


@dataclass
class Pair:
    shared: Step
    joint: Step
    z: np.ndarray
    span: int


def ball(gram, dot, sqnorm, allowance, radius):
    """Maximize s'x subject to A x >= -allowance, ||x|| <= radius.

    Use the feasible point 0. On a fixed set of active faces, move from the
    minimum-norm point on those faces along the projected objective. Walk to
    the first blocking face, or drop a face with a wrong-sign multiplier.
    All calculations are in normalized, double precision row space.
    """
    d = np.asarray(allowance, dtype=np.float64)
    m = len(d)
    mat = np.asarray(gram, dtype=np.float64)
    dot = np.asarray(dot, dtype=np.float64)
    if (mat.shape != (m, m) or dot.shape != (m,) or d.shape != (m,) or
            min(radius, sqnorm) < 0 or (d < 0).any() or not np.isfinite(radius + sqnorm)
            or not all(np.isfinite(v).all() for v in (mat, dot, d))):
        raise ValueError("Invalid ball data")
    if not radius or not sqnorm:
        return Step(0., np.zeros(m), 0., np.zeros(m), 0)
    sn = np.sqrt(sqnorm)
    norms = np.sqrt(mat.diagonal())
    norms = np.where(norms > 0, norms, 1.)
    k = mat / norms[:, None] / norms[None, :]
    p = dot / (norms * sn)
    d = d / (norms * radius)
    current = np.zeros(m)
    active = []
    tol = 2e-9
    for it in range(1, 24 * (m+1)):
        if active:
            w = np.array(active)
            columns = k[:, w]
            a, q = np.linalg.solve(columns[w], np.stack((d[w], p[w]), axis=1)).T
            room, slope = 1. - d[w] @ a, 1. - p[w] @ q
            if room < -1e-7 or slope < -1e-7:
                raise ArithmeticError("Inconsistent face in the history Gram")
            tau = np.sqrt(max(0., room)/slope) if slope > 1e-12 else 0.
            weight = -a - tau*q
            candidate = tau*p + columns @ weight
        else:
            tau, candidate = 1., p
        bad = candidate + d < -tol
        bad[active] = False
        if bad.any():
            ids = np.flatnonzero(bad)
            slack = np.maximum(0., current[ids] + d[ids])
            fraction = slack / (slack - (candidate[ids] + d[ids]))
            hit = fraction.argmin()
            current += fraction[hit] * (candidate - current)
            active.append(int(ids[hit]))
            continue
        # Multipliers in the projected objective. For a flat face the secondary
        # objective is minimum norm, so drop redundant zero-multiplier faces.
        if active:
            mult = -q if tau == 0 else weight / tau
            if mult.min() < -tol:
                active.pop(int(mult.argmin()))
                current = candidate
                continue
            if tau == 0:
                excess = np.where(np.abs(mult) <= tol, a, 0.)
                if excess.max() > tol:
                    active.pop(int(excess.argmax()))
                    current = candidate
                    continue
        coef = np.zeros(m)
        if active:
            coef[w] = weight * radius / norms[w]
        scale = float(tau * radius / sn)
        change = candidate * radius * norms
        if (not np.isfinite(change).all() or (candidate + d < -1e-7).any() or
                not np.isfinite(scale)):
            raise ArithmeticError("Infeasible or non-finite history solve")
        gain = float(scale*sqnorm + coef @ dot)
        return Step(scale, coef, gain, change, it)
    raise ArithmeticError("History active set did not converge")


def constrained_pair(gram, dot, sqnorm, h, t, conflicts, b, radius, rho):
    """Solve the shared problem, then allow corrections in the conflict span.

    dot=G@s, s=-g_theta, t=-g_c, with depth means removed from h and t.
    Both solves enforce *every* old row. The second uses the first solution's
    negative changes only, also when a row had positive slack on entry.
    """
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive")
    shared = ball(gram, dot, sqnorm, np.maximum(0., b), radius)
    h = np.asarray(h, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    conflicts = np.asarray(conflicts, dtype=bool)
    if h.shape != (len(b), len(t)) or conflicts.shape != (len(b),):
        raise ValueError("Invalid correction dimensions")
    sub = h[conflicts]
    if not sub.any() or not radius:
        return Pair(shared, shared, np.zeros_like(t), 0)
    scale = np.linalg.norm(sub, axis=1)
    sub = sub[scale > 0] / scale[scale > 0, None]
    _, sigma, vt = np.linalg.svd(sub, full_matrices=False)
    basis = vt[sigma > 1e-10 * sigma[0]] / np.sqrt(rho)
    # Only the z part is projected. Its reduced coordinates use sqrt(rho)*z.
    hz = h @ basis.T
    tz = basis @ t
    joint = ball(gram + hz @ hz.T, dot + hz @ tz, sqnorm + tz @ tz,
                 np.maximum(-shared.change, 0.), radius)
    if joint.gain < shared.gain - 2e-8*radius*np.sqrt(sqnorm):
        raise ArithmeticError("Lost the feasible shared solution")
    if joint.gain <= shared.gain + 1e-12*radius*np.sqrt(sqnorm):
        return Pair(shared, shared, np.zeros_like(t), len(basis))
    z = (joint.scale*tz + joint.coef @ hz) @ basis
    if joint.scale == 0.:
        # The primary optimum lies on a flat face. Increasing the penalty
        # on y=sqrt(rho) z selects the smallest y among the maximizers.
        # The enlarged ball contains the original one for each weight w.
        # On the optimal face, the original norm grows monotonically with w.
        def tie(w):
            alt = ball(gram + hz@hz.T/w, dot + hz@tz/w, sqnorm + (tz@tz)/w,
                       np.maximum(-shared.change, 0.), radius*np.sqrt(w))
            y = (alt.scale*tz + alt.coef @ hz) / w
            norm2 = (alt.scale**2*sqnorm + 2*alt.scale*(alt.coef @ dot)
                     + alt.coef @ gram @ alt.coef + y @ y)
            return alt, y @ basis, norm2

        lo, hi = 1., 2.
        while hi <= 2.**26:
            trial, z0, size = tie(hi)
            if size > radius**2:
                break
            joint, z, lo, hi = trial, z0, hi, 2.*hi
        if hi <= 2.**26:
            for _ in range(48):
                w = (lo + hi)/2
                trial, z0, size = tie(w)
                if size <= radius**2:
                    joint, z, lo = trial, z0, w
                else:
                    hi = w
    return Pair(shared, joint, z, len(basis))
