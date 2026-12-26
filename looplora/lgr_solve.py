"""Signed loop recomposition in the span of a few real parameter updates."""

import clarabel
import numpy as np
from scipy import sparse
from scipy.optimize import nnls


def _correlation(matrix):
    """Factor a batch of PSD matrices after removing column units."""
    diag = matrix.diagonal(axis1=-2, axis2=-1)
    norms = np.sqrt(np.where(diag > 0, diag, 1.))
    corr = matrix / norms[..., None, :] / norms[..., :, None]
    values, vectors = np.linalg.eigh((corr + corr.swapaxes(-2, -1)) * .5)
    bad = (values[..., 0] < -1e-10) | (diag < 0).any(axis=-1)
    if bad.any():
        # A collapsed column may be a near cancellation. Test for roundoff
        # in the original units before deciding its curvature is indefinite.
        raw = matrix[bad]
        size = np.max(np.abs(raw), axis=(1, 2))
        raw = raw / size[:, None, None]
        vals, vecs = np.linalg.eigh((raw + raw.transpose(0, 2, 1)) * .5)
        if (vals < -1e-13).any():
            raise ValueError("Indefinite Gram matrix")
        norms[bad], values[bad], vectors[bad] = np.sqrt(size[:, None]), vals, vecs
    return norms, values, vectors


def _project(matrix, basis):
    """Do not turn a cancelled dot product into a constraint by rescaling it."""
    value = matrix @ basis
    error = 1e-13 * (np.abs(matrix) @ np.abs(basis))
    return np.where(np.abs(value) <= error, 0., value)


def _reduce(basis, linear, roots, allowance):
    # A row with no linear credit or budget is an equality R @ x = 0.
    # Restricting the span can remove another row's linear term, so repeat.
    while True:
        rows, factors = _project(linear, basis), _project(roots, basis)
        hard = (allowance == 0) & ~rows.any(axis=1)
        indices = np.flatnonzero(allowance == 0)
        if not hard.any() and len(indices) > 1:
            # If a convex combination of slopes vanishes, every row in its
            # support must have zero slope and zero curvature along a step.
            unit = rows[indices] / np.hypot.reduce(rows[indices], axis=1, keepdims=True)
            system = np.vstack((unit.T, np.ones(len(unit))))
            weights, residual = nnls(system, np.r_[np.zeros(basis.shape[1]), 1.])
            if residual < 1e-12:
                hard[indices] = weights > 1e-12
        if not hard.any() or not basis.shape[1]:
            return basis, rows, factors, allowance
        equations = np.vstack((rows[hard], factors[hard].reshape(-1, basis.shape[1])))
        lengths = np.hypot.reduce(equations, axis=1)
        active = lengths > 0
        if active.any():
            _, s, vt = np.linalg.svd(equations[active] / lengths[active, None])
            basis = _project(basis, vt[np.count_nonzero(s > 1e-12 * s[0]):].T)
        linear, roots, allowance = linear[~hard], roots[~hard], allowance[~hard]


def _cone(gain, linear, roots, allowance):
    """Maximize a unit objective in a unit ball intersected with old-task cones."""
    n = len(gain)
    transform = np.eye(n)
    # Each ||R x||² is bounded by d + ||l|| in the unit ball. Scale the
    # constrained axes, preserving motion in their common nullspace.
    bound = allowance + np.hypot.reduce(linear, axis=1)
    if (np.sum(roots**2, axis=(1, 2)) > 1e4 * bound).any():
        scaled = roots / np.sqrt(bound[:, None, None])
        stacked = np.vstack((transform, scaled.reshape(-1, n)))
        _, singular, vt = np.linalg.svd(stacked, full_matrices=False)
        transform = vt.T / singular
        linear, roots = linear @ transform, roots @ transform
        gain = gain @ transform
        gain /= np.hypot.reduce(gain)
    blocks = [np.vstack((np.zeros(n), -transform))]
    rhs = [np.r_[1., np.zeros(n)]]
    cones = [clarabel.SecondOrderConeT(n + 1)]
    for slope, r, d in zip(linear, roots, allowance):
        scale = max(np.max(np.abs(slope)), d)
        if not slope.any():
            if not r.any():
                continue
            # A pure norm bound avoids subtracting nearly equal SOC components.
            block = np.vstack((slope, -r))
            b = np.r_[np.sqrt(d), np.zeros(len(r))]
        elif not r.any():
            blocks.append(slope[None, :] / scale)
            rhs.append(np.array([d / scale]))
            cones.append(clarabel.NonnegativeConeT(1))
            continue
        else:
            # With t = d - l @ x, ||r @ x||² <= t iff
            # ||(2 sqrt(scale) r @ x, t - scale)|| <= t + scale.
            block = np.vstack((slope, -2 * np.sqrt(scale) * r, slope))
            b = np.r_[d + scale, np.zeros(len(r)), d - scale]
        size = max(np.max(np.abs(block)), b[0])
        blocks.append(block / size)
        rhs.append(b / size)
        cones.append(clarabel.SecondOrderConeT(len(b)))
    if len(cones) == 1:
        return gain
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    data = (sparse.csc_matrix((n, n)), -gain, sparse.csc_matrix(np.vstack(blocks)),
            np.concatenate(rhs), cones)
    # A fixed diagonal perturbation can stall the KKT solve for low-rank rows.
    for regularize in (True, False):
        settings.static_regularization_enable = regularize
        result = clarabel.DefaultSolver(*data, settings).solve()
        if result.status in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            if gain @ result.x <= settings.tol_gap_abs:
                return np.zeros(n)
            return transform @ result.x
    raise ArithmeticError(f"Recomposition solve failed ({result.status})")


def _ray_limit(linear, curvature, allowance, tolerance=0.):
    """Largest t in [0, 1] satisfying every scalar q t² + l t <= d."""
    over = linear + curvature > allowance + tolerance
    if not over.any():
        return 1.
    slope, q, d = linear[over], curvature[over], allowance[over]
    disc = np.hypot(slope, 2 * np.sqrt(q) * np.sqrt(d))
    # Use the conjugate root for positive l to avoid cancellation.
    pos = slope > 0
    steps = np.empty_like(slope)
    steps[pos] = 2 * d[pos] / (disc[pos] + slope[pos])
    steps[~pos] = (disc[~pos] - slope[~pos]) / (2 * q[~pos])
    return steps.min()


def _width(rows, roots, limits):
    """Bound ||x|| using sums of inequalities, even for rank-one curvature."""
    power = np.sum(roots**2, axis=(1, 2))
    slope = np.hypot.reduce(rows, axis=1)
    strong = np.flatnonzero(power > slope + limits)
    if not len(strong):
        return 1.
    # Add tight rows first. If the summed curvature has minimum eigenvalue
    # mu, every feasible step satisfies mu ||x||² - ||l|| ||x|| <= d.
    order = strong[np.argsort((slope[strong] + limits[strong]) / power[strong])]
    units = power[order]
    normalized = roots[order] / np.sqrt(units[:, None, None])
    quad = np.cumsum(normalized.transpose(0, 2, 1) @ normalized, axis=0)
    minimum = np.maximum(0., np.linalg.eigvalsh(quad)[:, 0] - 1e-13)
    return _ray_limit(-np.cumsum(slope[order] / units), minimum, np.cumsum(limits[order] / units))


def _trim(x, gain, rows, roots, limits):
    """Recover the intersection of nearly tangent faces before radial clipping."""
    lengths = np.hypot.reduce(rows, axis=1)

    def clip(step):
        curvature = np.sum((roots @ step)**2, axis=1)
        tol = 1e-12 * lengths * np.linalg.norm(step)
        return _ray_limit(rows @ step, curvature, limits, tol)

    alpha = clip(x)
    if alpha >= 1. - 1e-6:
        return alpha * x
    best = alpha * x
    # Nearly parallel faces need not both bind. Project onto the tangent
    # plane of each violated row before considering a joint correction.
    quad = roots.transpose(0, 2, 1) @ roots
    step = x.copy()
    # At a binding row, shortening the step changes its cost at rate
    # d + x' Q x. Project the most sensitive (nearly linear) rows last.
    rate = limits + np.sum((roots @ x)**2, axis=1)
    sensitivity = np.divide(lengths, rate, out=np.full_like(rate, np.inf), where=rate > 0)
    for i in np.argsort(sensitivity, kind="stable"):
        row, matrix, limit = rows[i], quad[i], limits[i]
        product = matrix @ step
        excess = (row + product) @ step - limit
        if excess > 0:
            normal = row + 2 * product
            length = np.hypot.reduce(normal)
            if length > 0:
                step -= (excess / length) * (normal / length)
    projected = step * clip(step)
    if gain @ projected > gain @ best:
        best = projected
    # An arbitrarily small error on a zero-budget face can make the ray
    # infeasible. Apply bounded Newton corrections to the active equations.
    radius = np.linalg.norm(x)
    scales = np.r_[1., limits + lengths * radius + np.sum(roots**2, axis=(1, 2)) * radius**2]
    step = x
    for _ in range(16):
        value = np.r_[step @ step - 1., rows @ step + (quad @ step) @ step - limits] / scales
        jac = np.vstack((2 * step, rows + 2 * (quad @ step))) / scales[:, None]
        active = value > -1e-4
        delta = np.linalg.lstsq(jac[active], -value[active], rcond=1e-14)[0]
        if np.linalg.norm(step + delta - x) > .01 * radius:
            break
        step = step + delta
        if np.linalg.norm(delta) < 1e-14 * radius:
            break
    corrected = step * min(clip(step), 1. / max(1., np.linalg.norm(step)))
    return corrected if gain @ corrected > gain @ best else best


def solve(gram, gain, linear, quad, allowance, radius):
    """Maximize gain @ a subject to a physical update radius and old-task limits.

    The radius bounds a @ gram @ a by radius**2. Each old row bounds
    linear[i] @ a + a @ quad[i] @ a by allowance[i]. Coefficients can be signed.
    """
    gram, gain, linear, quad, allowance = (
        np.asarray(v, dtype=np.float64) for v in (gram, gain, linear, quad, allowance)
    )
    p, m = gain.size, allowance.size
    if (not p or gain.shape != (p,) or gram.shape != (p, p) or linear.shape != (m, p)
            or quad.shape != (m, p, p) or allowance.shape != (m,) or (allowance < 0).any()
            or not np.isfinite(radius) or radius < 0
            or not all(np.isfinite(v).all() for v in (gram, gain, linear, quad, allowance))):
        raise ValueError("Invalid recomposition data")
    zero = np.zeros(p)
    norms, values, vectors = _correlation(gram)
    # a = basis @ x turns the update ellipsoid into ||x|| <= 1. Truncate
    # near duplicates before whitening can magnify their subtraction error.
    keep = values > 1e-9 * values[-1]
    basis = (vectors[:, keep] / norms[:, None]) * (radius / np.sqrt(values[keep]))
    if not radius or not keep.any() or not gain.any():
        return zero

    scales, eig, vec = _correlation(quad)
    roots = (np.sqrt(np.where(eig > 1e-13, eig, 0.))[:, :, None]
             * vec.transpose(0, 2, 1) * scales[:, None, :])
    basis, rows, factors, limits = _reduce(basis, linear, roots, allowance)
    objective = _project(gain, basis)
    size = np.hypot.reduce(objective)
    if not size:
        return zero
    direction = objective / size
    if len(direction) == 1:
        x = direction * _ray_limit(rows @ direction, np.sum((factors @ direction)**2, axis=1), limits)
    else:
        width = _width(rows, factors, limits)
        x = _cone(direction, rows * width, factors * width, limits) * width
        x = _trim(x, direction, rows, factors, limits)
    a = basis @ x
    if not np.isfinite(a).all():
        raise ArithmeticError("Non-finite recomposition")
    if gain @ a <= 0:
        return zero
    norm2 = a @ gram @ a
    change = linear @ a + (quad @ a) @ a
    bound = np.abs(basis).sum(axis=1)
    scale = np.abs(linear) @ bound + (np.abs(quad) @ bound) @ bound
    if (not np.isfinite(norm2) or not np.isfinite(change).all()
            or norm2 > radius**2 * (1 + 1e-7) or (change > allowance + 1e-8 * scale).any()):
        raise ArithmeticError("Infeasible recomposition")
    return a / np.sqrt(max(1., norm2 / radius**2))
