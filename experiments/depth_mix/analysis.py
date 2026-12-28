"""A paired panel with stage-macro old-task weighting and task-stratified resampling."""
from itertools import product

import numpy as np

from experiments.long_training_retention.catalog import require
from . import policy as p


def divide(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def events(old, new, mix, exit_ok):
    """E refers to the original unmodified trajectory at the exit of the tested task."""
    raw = [np.asarray(v) for v in (old, new, mix, exit_ok)]
    require(all(v.shape == raw[0].shape and np.isin(v, (0, 1)).all() for v in raw), "Unpaired binary panel")
    o, n, x, e = (v.astype(np.int64, copy=False) for v in raw)
    h = np.bincount((4*o + 2*n + x).ravel(), minlength=8).tolist()
    recent, past, intact = e*o*(1-n), e*(1-o)*(1-n), e*n
    result = dict(total=o.size, **{f"n{i:03b}": value for i, value in enumerate(h)},
                  lost_recent=int(recent.sum()), recovered_recent=int((recent*x).sum()),
                  lost_past=int(past.sum()), recovered_past=int((past*x).sum()),
                  exit_intact=int(intact.sum()), exit_broken=int((intact*(1-x)).sum()),
                  net=h[5]+h[1]-h[2]-h[6])
    require(result["net"] == int((x-n).sum()), "Net score and three-way table disagree")
    return result


def weights(m):
    require(m >= 3, "Need earlier tasks")
    i, j = np.indices((m, m))
    previous = (i == j+1)
    final = (i == m-1)
    return dict(A=((i == j) & (i > 0))/(m-1), R=(j < i)/np.maximum(1, i)/(m-1),
                previous=previous/(m-1), earlier=(j < i-1)/np.maximum(1, i-1)/(m-2),
                final=final/m, final_old=(final & (j < i))/(m-1), immediate=(i == j)/m)


def means(percent):
    y = np.asarray(percent)
    require(y.ndim == 2 and y.shape[0] == y.shape[1], "Need a square score matrix")
    return {k: round(float((w*y).sum()), 10) for k, w in weights(len(y)).items()}


def prompt_contributions(values):
    """Collapse stage only. One question can be observed at many checkpoints."""
    v = np.asarray(values, dtype=float)
    require(v.ndim == 4 and v.shape[1] == v.shape[2], "Need policy × stage × task × question")
    return {k: 100 * np.einsum("skit,ki->sit", v, w) for k, w in weights(v.shape[1]).items()}


def resample(contributions, draws=10000, seed=101):
    """Within each task, use one set of bootstrap multiplicities across all comparisons."""
    keys = list(contributions)
    policies, tasks, count = contributions["R"].shape
    features = np.concatenate([contributions[k] for k in keys], axis=0).reshape(-1, tasks*count)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, features.shape[0]))
    for start in range(0, draws, 128):
        size = min(128, draws - start)
        multiplicity = rng.multinomial(count, np.full(count, 1/count), size=(size, tasks))
        out[start:start+size] = multiplicity.reshape(size, -1) @ features.T / count
    return {k: out[:, j*policies:(j+1)*policies] for j, k in enumerate(keys)}


def values(lookup, field="pass"):
    """Materialize 19 views. Only the first row is shared across policies."""
    rows = np.array([[[x[field] for x in lookup[k, s if k > 1 else p.CURRENT]["cells"]]
                      for k in range(1, 11)] for s in p.POLICIES])
    require(rows.shape == (19, 10, 10, 256), "Incorrect dense shape")
    return rows


def factors(depth):
    """Paired N minus O in every context made of the other three calls."""
    require(depth in range(1, 5), "Use one-based call index")
    for rest in product("NO", repeat=3):
        before, after = "".join(rest[:depth-1]), "".join(rest[depth-1:])
        yield before+"N"+after, before+"O"+after


def contrasts():
    for label in p.POLICIES:
        if label != p.CURRENT:
            yield "current", label, p.CURRENT
        if label in p.BINARY[1:-1]:
            yield "uniform", label, p.uniform(label)
    for left, right in (("NNNO", "ONNN"), ("NNOO", "OONN"), ("NOOO", "OOON")):
        yield "location", left, right


def interval(draw):
    lo, hi = np.quantile(draw, (0.025, 0.975))
    return float(lo), float(hi)


def paired(y, draws=10000, seed=101):
    scores = y.mean(-1) * 100
    summary = {s: means(m) for s, m in zip(p.POLICIES, scores, strict=True)}
    unit = prompt_contributions(y)
    for metric, c in unit.items():
        expected = [r[metric] for r in summary.values()]
        require(np.allclose(c.mean(-1).sum(-1), expected, atol=1e-10, rtol=0), "Weight inconsistency")
    sample = resample({m: unit[m] for m in ("A", "R", "previous", "earlier", "final", "final_old")}, draws, seed)
    indices = {s: i for i, s in enumerate(p.POLICIES)}
    rows = []
    for kind, left, right in contrasts():
        row = dict(kind=kind, label=left, against=right)
        for metric, dist in sample.items():
            row[metric] = summary[left][metric] - summary[right][metric]
            row[metric+"_lo"], row[metric+"_hi"] = interval(dist[:, indices[left]] - dist[:, indices[right]])
        rows.append(row)
    effects = []
    for depth in range(1, 5):
        ctx = list(factors(depth))
        row = dict(depth=depth)
        for metric, dist in sample.items():
            row[metric] = float(np.mean([summary[l][metric] - summary[r][metric] for l, r in ctx]))
            dv = np.mean([dist[:, indices[l]] - dist[:, indices[r]] for l, r in ctx], axis=0)
            row[metric+"_lo"], row[metric+"_hi"] = interval(dv)
        effects.append(row)
    return summary, rows, effects
