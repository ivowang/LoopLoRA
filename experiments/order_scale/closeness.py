"""Margins needed to cover a random order in expectation or every order in turn."""

import argparse
from pathlib import Path
import numpy as np
from .inference import REPS, SEED
from .panels import PUBLIC, registry, recover, emit
from .compare import ORDERS, MACRO, GROUP, ARC, MMLU, SEEDS, Study, pct, CORE

ARMS = (*ORDERS, "RR", "blocked")
SETS = {"MCI": [ARMS.index("MCI")], "RR": [6], "mean_order": [7], "six": list(range(6))}


def need(b, msg):
    if not b:
        raise ValueError(msg)


def draw(x, rng, reps):
    """Compress identical vectors, preserving all eight schedule dependencies."""
    need(
        x.ndim == 2
        and x.shape[0] == len(ARMS)
        and x.shape[1] > 1
        and np.isfinite(x).all(),
        "Expected schedules by items",
    )
    level, counts = np.unique(x.T, axis=0, return_counts=True)
    n = x.shape[1]
    out = np.empty((reps, len(ARMS)))
    for i in range(0, reps, 200):
        h = rng.multinomial(n, counts / n, size=min(200, reps - i))
        out[i : i + len(h)] = (h @ level) / n
    return out


def bands(x, reps=REPS):
    rng = np.random.default_rng(SEED)
    need(x.ndim == 3 and x.shape[1] in (1, 3), "Expected 1 or 3 strata")
    delta = np.stack(
        [draw(v, rng, reps) - v.mean(1) for v in x.transpose(1, 0, 2)], axis=1
    )

    def width(z):
        return float(np.quantile(np.max(np.abs(z), axis=tuple(range(1, z.ndim))), 0.95))

    return dict(domains=width(delta), mean=width(delta.mean(1)))


def envelope(z, width):
    need(
        z.shape[:2] == (3, 8)
        and z.ndim == 3
        and np.isfinite(z).all()
        and (np.abs(z) <= 1 + 1e-10).all()
        and width >= 0
        and np.allclose(z[:, -1], z[:, :6].mean(1)),
        "Wrong seed/order matrix",
    )
    rows = {}
    for group, index in SETS.items():
        values = z[:, index, :]
        pooled = values.mean(0)
        deficit = max(0.0, -pooled.min())
        absolute = np.abs(pooled).max()
        per_seed = np.maximum(0, -values.min((1, 2)))
        need(
            per_seed.mean() + 1e-10 >= deficit,
            "Worst order was averaged inconsistently",
        )
        j, k = np.unravel_index(pooled.argmin(), pooled.shape)
        rows[group] = dict(
            deficit=pct(deficit),
            absolute=pct(absolute),
            lower=pct(max(0.0, deficit - width)),
            upper=pct(min(1.0, deficit + width)),
            abs_lower=pct(max(0.0, absolute - width)),
            abs_upper=pct(min(1.0, absolute + width)),
            worst_seed_mean=pct(per_seed.mean()),
            **{str(s): pct(m) for s, m in zip(SEEDS, per_seed, strict=True)},
            boundary_order=ARMS[index[j]],
            boundary_task=CORE[k] if pooled.shape[1] == 3 else "overall",
        )
    return rows


def calculate(study):
    rows = []
    for obj in study.targets:
        for name in (MACRO, ARC, MMLU, GROUP):
            y = np.stack(
                [study.compare(obj, k, "MIX", 192, name) for k in ARMS], axis=1
            )
            if name != MACRO:
                y = y[:, :, None, :]
            need(
                y.shape[:3] == (3, 8, 3 if name == MACRO else 1)
                and np.allclose(y[:, -1], y[:, :6].mean(1)),
                "Item pairing lost",
            )
            lim = bands(y.mean(0))
            for panel in ("domains", "mean") if name == MACRO else (name,):
                v = y.mean(-1)
                if panel == "mean":
                    v = v.mean(-1, keepdims=True)
                w = lim["domains" if panel == "domains" else "mean"]
                for setname, result in envelope(v, w).items():
                    rows.append(
                        dict(
                            objective=obj,
                            panel=panel,
                            orders=setname,
                            items_per_stratum=y.shape[-1],
                            simultaneous_width=pct(w),
                            **result,
                        )
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=PUBLIC)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    keys = registry()
    s = Study(keys, recover(a.folder, keys))
    rows = calculate(s)
    emit(a.folder, "closeness", rows, a.check)
    print("verified", len(rows), "order and task envelopes")
