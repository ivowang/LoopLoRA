"""Linear contrasts of per-question scores under different additive references."""

import numpy as np
from experiments.order_scale.inference import matrix_ci
from .effects import PAIR, rounded

PARTS = ("link", "projection", "normalization", "path")
NAMES = ("before", "early", "late", "after", "add_logits", "add_normed", "add_raw")
COLUMNS = NAMES + (
    "m_before",
    "m_early",
    "m_late",
    "m_after",
    "early_rms",
    "late_rms",
    "full_rms",
    "residual_rms",
)
MASKS = tuple(f"{k:04b}" for k in PAIR)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def summarize(values):
    x = np.asarray(values, dtype=np.float64)
    check(
        x.ndim == 2
        and x.shape[1] == len(COLUMNS)
        and len(x) > 0
        and np.isfinite(x).all(),
        "Invalid readouts",
    )
    check(
        (x[:, :7] <= 0).all() and (x[:, -4:] >= 0).all(), "Wrong log score or state RMS"
    )
    b, e, later, f, z, u, h = x[:, :7].T
    mb, me, ml, mf = x[:, 7:11].T
    d = dict(zip(COLUMNS, x.T, strict=True))
    d.update(
        early_change=e - b,
        late_change=later - b,
        change=f - b,
        interaction=f - e - later + b,
        link=z - e - later + b,
        projection=u - z,
        normalization=h - u,
        path=f - h,
        beyond_link=f - z,
        fixed_margin=mf - me - ml + mb,
    )
    check(
        np.allclose(d["interaction"], sum(d[k] for k in PARTS), rtol=0, atol=1e-10),
        "A per-item decomposition did not close",
    )
    return d


def validate_pair(data, original):
    summarize(data)
    check(
        original.shape == (len(data), 16)
        and np.array_equal(data[:, :4], original[:, PAIR]),
        "Failed to replicate the registered real scores",
    )


def summary(data):
    values = summarize(data)
    res = matrix_ci(np.column_stack(list(values.values())))
    r = dict(n=len(data))
    for j, k in enumerate(values):
        for suffix, q in zip(("", "_lo", "_hi"), res, strict=True):
            r[k + suffix] = rounded(q[j])
    return r


def verify_summary(r):
    x = np.array([float(r[k]) for k in COLUMNS])
    d = summarize(x[None, :])
    for k, v in d.items():
        check(
            abs(v[0] - float(r[k])) <= 5e-8
            and np.isfinite(float(r[k + "_lo"]))
            and np.isfinite(float(r[k + "_hi"]))
            and float(r[k + "_lo"]) <= float(r[k + "_hi"]),
            "Changed decomposition " + k,
        )
