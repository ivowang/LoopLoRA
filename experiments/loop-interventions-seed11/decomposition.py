"""Algebraic decomposition of measured KL and links to archived adjacent-task scores."""

from itertools import combinations

import numpy as np

from . import aggregate as a

FACTORS = ("U", "per_energy", "rho", "residual")


def split(energy, s, j, loss):
    """L = 0.5 U (S/U) (J/S) (2L/J). No attribution of causal mechanisms."""
    if min(energy,s,j,loss) < -1.e-11 or not np.isfinite([energy,s,j,loss]).all():
        raise ValueError("Impossible energy, quadratic term or KL.")
    if min(energy,s,j,loss) <= 1.e-12:
        return None
    return dict(U=energy, per_energy=s/energy, rho=j/s, residual=2*loss/j, L=loss)


def paired(rows, baseline):
    retained = [(u,v) for u,v in zip(rows,baseline,strict=True) if u is not None and v is not None]
    result = dict(n=len(retained), omitted=len(rows)-len(retained))
    if not retained:
        return result
    for key in (*FACTORS, "L"):
        differences = np.array([np.log(u[key])-np.log(v[key]) for u,v in retained])
        result[key] = float(np.exp(differences.mean()))
        result[f"log2_{key}"] = float(differences.mean()/np.log(2.))
    if not np.isclose(np.prod([result[k] for k in FACTORS]), result["L"], rtol=1.e-10, atol=0.):
        raise ValueError("Multiplicative identity failed.")
    return result


def archived(order, matrix):
    panels = {}
    for stage in range(1,len(order)+1):
        row = matrix[str(stage)]
        if set(row) != set(order):
            raise ValueError("Missing archived task.")
        for task, obs in row.items():
            key = obs["count"], obs["ids_sha256"]
            if not (0 <= obs["score"] <= 1 and key[0] > 0 and key[1] and panels.setdefault(task,key) == key):
                raise ValueError("Inconsistent evaluation manifest.")
    out = []
    for i, (old,new) in enumerate(zip(order,order[1:]),1):
        x,y,z = matrix[str(i)], matrix[str(i+1)], matrix[str(len(order))]
        start = x[old]["score"]
        out.append(dict(i=i, acquisition=100*start, old_delta=100*(y[old]["score"]-start),
                        new_delta=100*(y[new]["score"]-x[new]["score"]),
                        final_delta=100*(z[old]["score"]-start)))
    return out


def rho(x, y):
    """Spearman correlation within a switch with average ranks on ties."""
    def ranks(values):
        p = np.asarray(values)
        if p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("Invalid rank input.")
        return (p[:,None] > p).sum(1) + (p[:,None] == p).sum(1)*.5
    x,y = ranks(x), ranks(y)
    if len(x) != len(y):
        raise ValueError("Different method sets.")
    if not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.corrcoef(x,y)[0,1])


def archive_inputs(model, bench):
    from . import inputs as inp
    result = {}
    order = inp.order(model,bench)
    panels = {}
    for arm in a.ARMS:
        rec = inp.record(model,bench,arm)
        mat, metrics = rec["matrix"], rec["metrics"]
        rows = archived(order,mat)
        ids = {t: (mat["1"][t]["count"],mat["1"][t]["ids_sha256"]) for t in order}
        if not panels:
            panels = ids
        if (panels != ids or not np.isclose(np.mean([x["final_delta"] for x in rows]),
                                            100*metrics["bwt"], atol=1.e-9, rtol=0.)):
            raise ValueError("Archived panels or BWT do not match.")
        result[arm] = dict(switches=rows, matrix=inp.digest(mat), average=100*metrics["average"],
                           bwt=100*metrics["bwt"], immediate=100*metrics["immediate"])
    return result


def collect(records, study, cells):
    effects, ratios, outcomes, association = [], [], [], []
    archive = study["archived"]
    energy = {(x["i"], x["arm"]):x["energy"] for x in records["updates"]}
    exposure = {(x["i"],x["arm"],x["label"]):x for x in records["exposures"] if x["subset"] == "all"}
    families = {}
    for row in records["call_effects"]:
        arm, label, i = row["arm"], row["label"], row["i"]
        key = (arm,label)
        u = energy[i,arm] if label == "raw" else cells[i,i+1,arm].precision[label]["energy"]
        factors = split(u,row["S"],row["J"],row["L"])
        families.setdefault(key,[]).append(factors)
        identity = {k:row[k] for k in ("i","k","old","new","arm","label")}
        effects.append(identity | dict(available=factors is not None) | (factors or {}))
        if label == "raw":
            fields = {k: row[k] for k in ("G","L","S","X","J","rho","old_nll_change")}
            angles = {f"{name}_{f}":exposure[i,arm,name][f] for name in ("own","activation","joint")
                      for f in ("enrichment","exposure","fraction")}
            test = archive[arm]["switches"][i-1]
            if test["i"] != i:
                raise ValueError("Mismatched test switch.")
            outcomes.append(identity | dict(U=u) | fields | angles | test)
    pairs = [((x,"raw"),(y,"raw")) for y,x in combinations(a.ARMS,2)]
    pairs += [((a.BASE,x),(a.BASE,y)) for x,y in a.CONTRASTS if not y.endswith(".r")]
    for left,right in pairs:
        info = paired(families[left],families[right])
        ratios.append(dict(arm=left[0],label=left[1],reference_arm=right[0],reference=right[1]) | info)
    for i in range(1,len(study["audit"]["order"])):
        subset = [x for x in outcomes if x["i"]==i]
        if len(subset)!=len(a.ARMS) or {x["arm"] for x in subset}!=set(a.ARMS):
            raise ValueError("Mismatched method set.")
        for u,v in [("U","L"), ("S","L"), ("J","L"), ("rho","L"), ("L","old_delta"),
                    ("L","acquisition"), ("G","new_delta"), ("old_nll_change","old_delta"),
                    ("own_exposure","L"), ("activation_exposure","L"), ("joint_exposure","L"),
                    ("activation_enrichment","L"), ("joint_enrichment","L")]:
            x,y = [row[u] for row in subset],[row[v] for row in subset]
            value = None if None in x or None in y else rho(x,y)
            association.append(dict(i=i, left=u, right=v, rank_correlation=value))
    records.update(factors=effects, factor_ratios=ratios, adjacent_test=outcomes, ranks=association)
