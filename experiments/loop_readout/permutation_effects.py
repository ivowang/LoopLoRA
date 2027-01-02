"""Unlabeled score transfer to new option orders and symmetric substitutions."""

from dataclasses import dataclass
import math
import numpy as np
from .permutation import K, COUNT, DONORS, pack_content, need

AXES = ("content", "offset", "conditional", "remainder")
EPS = 1.0e-10


@dataclass(frozen=True)
class Fit:
    z: np.ndarray
    content: np.ndarray
    offset: np.ndarray
    conditional: np.ndarray
    remainder: np.ndarray
    scale: float

    def terms(self, scaled):
        return tuple(getattr(self, k) / (self.scale if scaled else 1.0) for k in AXES)


def fit(shift, held, order):
    """The first three terms are independent of both labels and held-out logits."""
    x = np.asarray(held, dtype=np.float64)
    n = len(x)
    need(
        x.shape == order.shape == (n, COUNT, K)
        and np.isfinite(x).all()
        and shift.z.shape == (n, K, K)
        and shift.b.shape == (K,)
        and shift.s > 0
        and np.isfinite(shift.s),
        "Changed held-out data",
    )
    z = x - x.mean(-1, keepdims=True)
    content = pack_content(order, shift.c)
    position = shift.z.mean(1, keepdims=True)
    global_bias = shift.b[None, None, :]
    delta = position - global_bias
    rest = z - content - position
    calibrated = Fit(z, content, global_bias, delta, rest, shift.s)
    need(
        np.allclose(sum(calibrated.terms(False)), z, rtol=0, atol=1e-11),
        "Incomplete score split",
    )
    return calibrated


def tied(z):
    need(
        z.ndim == 3 and z.shape[1:] == (COUNT, K) and np.isfinite(z).all(),
        "Invalid letter scores",
    )
    return z.max(-1, keepdims=True) - z <= EPS


def decision(z):
    return np.argmax(tied(z), axis=-1)


def score(z, g, fractional=False):
    need(
        z.shape[:-1] == g.shape and g.dtype.kind in "iu" and np.isin(g, range(K)).all(),
        "Invalid answer coordinates",
    )
    winners = tied(z)
    if fractional:
        hit = np.take_along_axis(winners, g[..., None], axis=2)[..., 0] / winners.sum(
            -1
        )
    else:
        hit = winners.argmax(-1) == g
    return hit.mean(1)


def margins(h, g, donors):
    n = len(h.z)
    need(
        donors.shape == (n, DONORS)
        and donors.dtype.kind in "iu"
        and donors.min() >= 0
        and donors.max() < n
        and (donors != np.arange(n)[:, None]).all()
        and (np.diff(np.sort(donors, axis=1), axis=1) > 0).all(),
        "Invalid donor indices",
    )
    p = h.offset + h.conditional
    local = h.z - p
    global_only = h.z - h.offset

    def ms(x):
        return np.mean(x**2, axis=(1, 2))

    z1 = ms(global_only - h.content)
    z2 = ms(local - h.content)
    out = dict(
        global_mse=z1,
        local_mse=z2,
        mse_gain=z1 - z2,
        a_share=(decision(h.z) == 0).mean(1),
        tie=(tied(h.z).sum(-1) > 1).mean(1),
    )
    for suffix in ("", "_tied"):
        use = bool(suffix)
        raw = score(h.z, g, use)
        fixed = score(global_only, g, use)
        corrected = score(local, g, use)
        donor = np.mean([score(h.z - p[ix], g, use) for ix in donors.T], axis=0)
        aligned = score(h.content, g, use)
        out["global" + suffix] = fixed
        out.update(
            {
                k + suffix: v
                for k, v in dict(
                    raw=raw,
                    local=corrected,
                    foreign=donor,
                    aligned=aligned,
                    local_minus_raw=corrected - raw,
                    local_minus_global=corrected - fixed,
                    local_minus_other=corrected - donor,
                ).items()
            }
        )
    return out


def exchange(left, right, g, scaled=True, fractional=False):
    """Intervene one aligned score term at a time. Return [item, four signed contributions]."""
    terms = list(zip(right.terms(scaled), left.terms(scaled), strict=True))
    all_scores = []
    for m in range(16):
        total = sum(pair[(m >> j) & 1] for j, pair in enumerate(terms))
        all_scores.append(score(total, g, fractional))
    out = np.zeros((len(g), 4))
    for j in range(4):
        for mask in range(16):
            if not (mask & (1 << j)):
                out[:, j] += (all_scores[mask + (1 << j)] - all_scores[mask]) / (
                    4 * math.comb(3, mask.bit_count())
                )
    need(
        np.allclose(
            out.sum(1),
            score(left.z, g, fractional) - score(right.z, g, fractional),
            atol=1e-10,
            rtol=0,
        ),
        "Components failed to reconstruct per-question accuracy",
    )
    return out
