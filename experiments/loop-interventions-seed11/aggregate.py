"""Evaluate paired stability, gain, actual generation scores and cross-call responses."""

from itertools import product

import numpy as np

from . import statistics as s

from .schema import BASE as BASE, ARMS as ARMS, DIRECTIONS, HEAD as HEAD

CONTRASTS = [(label, label+".r") for label in DIRECTIONS] + [(label, "raw") for label in DIRECTIONS] + [
    ("joint", "activation"), ("joint", "prediction"), ("joint", "tied"), ("joint", "multi-local"),
    ("tied", "diag"), ("tied", "local"), ("diag", "local"), ("tied", "activation"),
    ("activation", "own"), ("joint", "own")]
NEW = {"G", "new_nll", "new_nll_difference", "new_score", "new_score_difference", "new_score_change"}
CONTINUOUS = {"MeetingBank", "Py150", "20Minuten"}


def members(label):
    if label.endswith((".r", ".c")):
        return tuple(label + str(i) for i in range(1, 5))
    return (label,)


def metrics(cell, label, *, generated=False, prefix=""):
    """One array per estimand. Treat repeated rotations as alternative models on the same prompts."""
    old = cell.old[prefix+"zero"]
    new = cell.new[prefix+"zero"]
    end = cell.new[prefix+"raw"]

    def point(tag):
        name = prefix+tag
        out = dict(L=cell.kl[name], G=new-cell.new[name], old_nll_change=cell.old[name]-old,
                   new_nll=cell.new[name], new_nll_difference=cell.new[name]-end)
        if name in cell.first:
            out["first"] = cell.first[name]
        if generated:
            a = cell.before[name].astype(float)*100.
            b = cell.after[name].astype(float)*100.
            diff = a - cell.before["zero"]*100.
            out.update(old_score=a, old_score_change=diff, new_score=b,
                       new_score_change=b-100.*cell.after["zero"],
                       new_score_difference=b-100.*cell.after["raw"],
                       loss=np.maximum(-diff, 0.), recovery=np.maximum(diff, 0.))
        return out

    points = [point(tag) for tag in members(label)]
    if len(points) == 1:
        return points[0]
    return {key: np.mean([row[key] for row in points], axis=0) for key in points[0]}


def means(values):
    return {key: float(np.mean(x)) for key, x in values.items()}


def paired(cells, arrays, side):
    draws = s.macro([(c.bench+"/"+c.tasks[side], x) for c, x in zip(cells, arrays, strict=True)])
    return s.describe(draws) | s.delete_one([x.mean() for x in arrays])


def contrast(cells, left, right, **options):
    values = []
    for cell in cells:
        a, b = [metrics(cell, label, **options) for label in (left, right)]
        values.append({k: a[k]-b[k] for k in a.keys() & b.keys()})
    return {k: paired(cells, [v[k] for v in values], int(k in NEW)) for k in sorted(values[0])}


def gain_curve(cell, label):
    risk, gain = [], []
    for tag in members(label):
        names = ["zero", *(f"{tag}@{a}" for a in (25,50,75)), tag]
        risk.append(np.column_stack([cell.kl[k] for k in names]))
        gain.append(np.column_stack([cell.new["zero"]-cell.new[k] for k in names]))
    return dict(L=np.mean(risk, axis=0), G=np.mean(gain, axis=0))


def at_alpha(path, alpha):
    if not 0 <= alpha <= 1 or path.shape[1] != len(s.LEVELS):
        raise ValueError("No extrapolation.")
    p = min(int(alpha*4), 3)
    w = alpha*4-p
    return path[:, p]*(1-w) + path[:, p+1]*w


def match(cell, label, fraction):
    path = gain_curve(cell, label)
    gain = path["G"].mean(0)
    raw = cell.new["zero"]-cell.new["raw"]
    target = fraction*float(raw.mean())
    result = s.first_hit(gain, path["L"].mean(0), target)
    alpha = result["alpha"][0]
    stats = dict(target=target, maximum=float(gain.max()), reversals=int(result["reversals"][0]))
    if np.isfinite(alpha):
        old = at_alpha(path["L"], alpha)
        observed = at_alpha(path["G"], alpha)
        if not np.isclose(old.mean(), result["kl"][0]) or not np.isclose(observed.mean(), target):
            raise ValueError("Bad within-support interpolation.")
        return stats | dict(alpha=float(alpha), L=old, gap=observed-fraction*raw)
    return stats | dict(alpha=None, L=None, gap=None)


def matched_pair(cells, a, b):
    indices = [i for i, (x,y) in enumerate(zip(a, b, strict=True)) if x["L"] is not None and y["L"] is not None]
    stats = dict(n=len(indices), switches=" ".join(str(cells[z].i) for z in indices))
    if not indices:
        return stats
    subset = [cells[i] for i in indices]
    values = paired(subset, [a[i]["L"]-b[i]["L"] for i in indices], 0)
    gap = paired(subset, [a[i]["gap"]-b[i]["gap"] for i in indices], 1)
    for key, hits in (("left",a), ("right",b)):
        stats[f"L_{key}"] = float(np.mean([hits[i]["L"].mean() for i in indices]))
        stats[f"alpha_{key}"] = float(np.mean([hits[i]["alpha"] for i in indices]))
    return stats | values | dict(gap_lo=gap["lo"], gap_hi=gap["hi"])


def sign_patterns(d):
    labels = []
    for sx in product(("p", "m"), repeat=d):
        labels.append("raw" if len(set(sx)) == 1 and sx[0] == "p" else "sign."+"".join(sx))
    return labels


def sign_split(kl, depth):
    """Exact identity separating symmetric and odd parts of the full-step sign contrast."""
    positive, opposite = kl["raw"], kl["sign."+"m"*depth]
    average = np.mean([kl[key] for key in sign_patterns(depth)], axis=0)
    symmetric = .5*(positive + opposite) - average
    odd = .5*(positive - opposite)
    if not np.allclose(symmetric + odd, positive - average, rtol=1.e-11, atol=1.e-12):
        raise ValueError("Inconsistent complete sign panel.")
    return dict(opposite=opposite, symmetric_excess=symmetric, asymmetry=odd)


def interference(cell, label):
    k = cell.K[label]
    calls = [float(cell.kl[label+f".t{t}"].mean()) for t in range(1, cell.depth+1)]
    together = float(cell.kl[label].mean())
    signed = [float(cell.kl[tag].mean()) for tag in sign_patterns(cell.depth)] if label == "raw" else None
    stats = s.components(k) | s.finite(together, calls, signed)
    if label == "raw":
        stats.update(means(sign_split(cell.kl,cell.depth)))
    matrix = k.mean(0)
    stats.update({f"k_{u+1}{v+1}": float(matrix[u,v]) for u in range(cell.depth) for v in range(u,cell.depth)})
    stats.update({f"s_{t+1}": v for t, v in enumerate(calls)})
    stats.update(means(metrics(cell, label)))
    return stats


def cross_summary(cells, label):
    rows = [interference(c, label) for c in cells]
    macro = {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != "rho"}
    ratios = [x["rho"] for x in rows if x["rho"] is not None]
    x, noise, separate = [], [], []
    for c in cells:
        k = c.K[label]
        diag = np.trace(k, axis1=1, axis2=2)
        x.append(k.sum((1,2))-diag)
        separate.append(c.kl[label]-sum(c.kl[f"{label}.t{t+1}"] for t in range(c.depth)))
        if label == "raw":
            average = np.mean([c.kl[t] for t in sign_patterns(c.depth)], axis=0)
            noise.append(c.kl[label]-average)
    pooled = paired(cells, x, 0)
    raw = paired(cells, separate, 0)
    macro.update(n=len(rows), amplifying=sum(r["X"] > 0 for r in rows),
                 excess_positive=sum(r["excess"] > 0 for r in rows), excess_lo=raw["lo"], excess_hi=raw["hi"],
                 median_rho=float(np.median(ratios)) if ratios else None,
                 rho=macro["J"]/macro["S"] if macro["S"] > 1.e-12 else None,
                 X_lo=pooled["lo"], X_hi=pooled["hi"], X_delete_min=pooled["min"], X_delete_max=pooled["max"])
    if noise:
        delta = paired(cells, noise, 0)
        split = [sign_split(c.kl,c.depth) for c in cells]
        for field in ("symmetric_excess", "asymmetry"):
            check = paired(cells,[v[field] for v in split],0)
            for k in ("lo","hi","min","max"):
                macro[field+"_"+k] = check[k]
        macro.update(excess_signs_positive=sum(r["excess_signs"] > 0 for r in rows),
                     excess_signs_lo=delta["lo"], excess_signs_hi=delta["hi"])
    return macro
