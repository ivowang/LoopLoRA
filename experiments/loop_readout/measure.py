"""Score exchanges on a disjoint calibration panel. The last axis denotes a letter."""

from dataclasses import dataclass
import numpy as np
from .design import K


def center(z):
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 3 or z.shape[1:] != (K, K) or not np.isfinite(z).all():
        raise ValueError("Expected question × shift × letter")
    return z - z.mean(-1, keepdims=True)


def canonical(z):
    # At shift r, canonical content j occurs at letter (j+r) mod K.
    return np.stack([np.roll(z[:, r, :], -r, axis=-1) for r in range(K)]).mean(0)


def coordinate(gold):
    g = np.asarray(gold)
    if g.ndim != 1 or not np.isin(g, np.arange(K)).all():
        raise ValueError("Invalid answer index")
    return (g[:, None] + np.arange(K)) % K


def choice(z):
    return np.argmax(z, -1)


@dataclass(frozen=True)
class State:
    z: np.ndarray
    c: np.ndarray
    b: np.ndarray
    s: float


def state(scores, ncal, subset=None):
    z = center(scores)
    if not 0 < ncal < len(z):
        raise ValueError("Disjoint calibration partition required")
    raw = np.asarray(scores, dtype=np.float64)
    # Sum aligned BF16 values in double precision before dividing. Centering
    # anew at each rotation can break exact ties with roundoff at the last bit.
    v = np.stack([np.roll(raw[:, r, :], -r, axis=-1) for r in range(K)]).sum(0)
    content = (K * v - v.sum(-1, keepdims=True)) / (K * K)
    use = slice(None) if subset is None else subset
    cal = raw[:ncal][use]
    bias = cal.sum(axis=(0, 1))
    bias = (K * bias - bias.sum()) / (len(cal) * K * K)
    scale = np.sqrt(np.square(content[:ncal][use]).mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Empty or degenerate calibration")
    return State(z[ncal:], content[ncal:], bias, float(scale))


def swap(receiver, donor, scale=True):
    s = receiver.s if scale else 1.0
    base = receiver.z / s
    src = receiver.b / s
    dest = 0.0 if donor is None else donor.b / (donor.s if scale else 1.0)
    return base + (dest - src)


def selected(z, gold):
    return np.take_along_axis(z, gold[..., None], axis=-1)[..., 0]


def hit(z, g):
    if z.shape[:-1] != g.shape:
        raise ValueError("Unmatched items")
    return (choice(z) == g).mean(-1)


def measure(x, gold):
    g = coordinate(gold)
    z = x.z
    if z.shape[:-1] != g.shape or not np.array_equal(choice(z), choice(swap(x, x))):
        raise ValueError("Invalid self-swap")
    winners = choice(z)
    ties = (z == z.max(-1, keepdims=True)).sum(-1)
    unbiased = (selected(z, g) == z.max(-1)) / ties
    answers = selected(x.c, gold)
    top = x.c.max(-1)
    content_ties = (x.c == top[:, None]).sum(-1)
    rank = (x.c > answers[:, None]).sum(1) + 0.5 * (
        (x.c == answers[:, None]).sum(1) + 1
    )
    residual = (
        z
        - z.mean(axis=1, keepdims=True)
        - np.stack([np.roll(x.c, r, axis=-1) for r in range(K)], 1)
    )
    return dict(
        hit=hit(z, g),
        first=(winners == 0).mean(1),
        first_error=((winners == 0) & (g != 0)).sum(1) / (K - 1),
        tie=(ties > 1).mean(1),
        hit_tied=unbiased.mean(1),
        first_tied=((z[..., 0] == z.max(-1)) / ties).mean(1),
        canonical_tie=(content_ties > 1).astype(float),
        canonical_tied=(answers == top) / content_ties,
        canonical_hit=(choice(x.c) == gold).astype(float),
        canonical_rank=rank,
        gold_contrast=answers * K / (K - 1),
        gold_contrast_scaled=answers * K / (K - 1) / x.s,
        content_ms=(x.c**2).mean(1),
        position_ms=(z.mean(1) ** 2).mean(1),
        residual_ms=(residual**2).mean((1, 2)),
    )


def comparisons(x, y, start, gold):
    g = coordinate(gold)
    a, b = x.z, y.z
    xy, yx = swap(x, y), swap(y, x)
    aa, bb, ab, ba = (hit(z, g) for z in (a, b, xy, yx))
    bias = ((aa - ab) + (ba - bb)) * 0.5
    rest = ((aa - ba) + (ab - bb)) * 0.5
    if not np.allclose(aa - bb, bias + rest, atol=1e-13):
        raise ValueError("Invalid decomposition")
    metrics = dict(
        x=aa,
        y=bb,
        xy=ab,
        yx=ba,
        gap=aa - bb,
        offset=bias,
        rest=rest,
        unscaled=0.5
        * (aa - hit(swap(x, y, False), g) + hit(swap(y, x, False), g) - bb),
        zero=hit(swap(x, None), g) - hit(swap(y, None), g),
        warm=hit(swap(x, start), g) - hit(swap(y, start), g),
        canonical=(choice(x.c) == gold).astype(float)
        - (choice(y.c) == gold).astype(float),
        choose_a=(choice(a) == 0).mean(1) - (choice(b) == 0).mean(1),
    )
    ix, iy, ixy, iyx = map(choice, (a, b, xy, yx))
    conflict = ix != iy

    def count(v):
        return int(v.sum())

    matches = dict(
        total=int(g.size),
        disagree=count(conflict),
        x_to_y_exact=count(conflict & (ixy == iy)),
        x_to_y_spoil=count(~conflict & (ixy != iy)),
        y_to_x_exact=count(conflict & (iyx == ix)),
        y_to_x_spoil=count(~conflict & (iyx != ix)),
    )
    return metrics, matches


def panel_shift(x, y, start, gold):
    rows = [comparisons(a, b, s, gold)[0] for a, b, s in zip(x, y, start, strict=True)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def summarize_cross(z, gold):
    if z.shape != (len(gold), K, K, K):
        raise ValueError("Expected question × shift × marker offset × letter")
    t = np.arange(K)[None, None, :]
    g = (coordinate(gold)[:, :, None] + t) % K
    pred = choice(z)
    tied = z == z.max(-1, keepdims=True)
    tied_n = tied.sum(-1)
    metrics = dict(
        hit=pred == g,
        letter=pred == 0,
        slot=pred == t,
        tie=tied_n > 1,
        tied_hit=(selected(z, g) == z.max(-1)) / tied_n,
        tied_letter=tied[..., 0] / tied_n,
        tied_slot=np.take_along_axis(tied, t[..., None], axis=-1)[..., 0] / tied_n,
    )
    return {
        prefix + k: v[:, :, col].mean((1, 2))
        for k, v in metrics.items()
        for prefix, col in (
            ("", slice(None)),
            ("usual_", slice(0, 1)),
            ("odd_", slice(1, None)),
        )
    }
