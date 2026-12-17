"""Full-vocabulary KL, in nats, from old to new at matched causal positions."""

import math

import numpy as np
import torch


def divergences(old, new):
    """Logits [positions, readouts, vocabulary]. Compute both chain rules explicitly."""
    if old.ndim != 3 or old.size(1) not in (2, 3) or old.shape != new.shape:
        raise ValueError("Expected matched 2- or 3-readout tables.")
    count = old.size(1)
    a = torch.log_softmax(old, -1, dtype=torch.float64)
    b = torch.log_softmax(new, -1, dtype=torch.float64)
    pa, pb = a.exp(), b.exp()
    sa, sb = torch.logsumexp(a, 1), torch.logsumexp(b, 1)
    qa, qb = a - sa[:, None], b - sb[:, None]
    per_depth = (pa * (a - b)).sum(-1)
    result = {f"L{d + 2}": per_depth[:, d] for d in range(count)}
    result["J"] = per_depth.mean(1)
    result["M"] = (sa.exp() * (sa - sb)).sum(-1) / count
    result["R"] = (pa * (qa - qb)).sum((1, 2)) / count
    result["I_old"] = (pa * (qa + math.log(count))).sum((1, 2)) / count
    result["I_new"] = (pb * (qb + math.log(count))).sum((1, 2)) / count
    if count == 3:
        ea = torch.logaddexp(a[:, 0], a[:, 2])
        eb = torch.logaddexp(b[:, 0], b[:, 2])
        result["R24"] = (pa[:, ::2] * ((a[:, ::2] - ea[:, None])
                                        - (b[:, ::2] - eb[:, None]))).sum((1, 2)) / 2
        group = ea.exp() * ((ea - sa) - (eb - sb))
        result["R3"] = (group + pa[:, 1] * (qa[:, 1] - qb[:, 1])).sum(-1) / 3
    return result


def validate(values, *, tolerance=1e-10):
    """Check every prefix before averaging. Preserve tiny signed round-off."""
    minimum = min(float(np.min(v)) for v in values.values())
    errors = {"joint": float(np.max(np.abs(values["J"] - values["M"] - values["R"])))}
    if "R3" in values:
        errors["groups"] = float(np.max(np.abs(values["R"] - values["R3"] - (2 / 3) * values["R24"])))
    if (not all(np.isfinite(v).all() for v in values.values()) or minimum < -tolerance
            or max(errors.values()) > tolerance):
        raise ValueError(f"Invalid KL decomposition. Minimum {minimum}, chain errors {errors}.")
    return {"minimum": minimum, **errors}


def by_question(values, lengths, eos):
    """Per-row means, aligned with the caller's example order. Extra EOS is kept apart."""
    lengths = np.asarray(lengths, dtype=np.int64)
    eos = np.asarray(eos, dtype=bool)
    if lengths.ndim != 1 or lengths.shape != eos.shape or not len(lengths) or (lengths < 1).any():
        raise ValueError("Each question needs at least one reference position.")
    ends = np.cumsum(lengths + eos)
    first = ends - (lengths + eos)
    result = {name: {} for name in ("all", "first", "rest", "eos")}
    for key, array in values.items():
        array = np.asarray(array, dtype=np.float64)
        if array.shape != (ends[-1],):
            raise ValueError("Inconsistent number of reference positions.")
        extra = array[ends - 1]
        total = np.add.reduceat(array, first) - np.where(eos, extra, 0.)
        result["all"][key] = total / lengths
        result["first"][key] = array[first]
        result["rest"][key] = np.divide(total - array[first], lengths - 1,
                                        out=np.full(len(first), np.nan), where=lengths > 1)
        result["eos"][key] = np.where(eos, extra, np.nan)
    return result
