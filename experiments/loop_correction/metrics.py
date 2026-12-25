"""Descriptive paired estimates. Resampling is within tasks, never across training runs."""
from math import isfinite
from statistics import fmean

import numpy as np

from experiments.long_training_retention.catalog import require
from looplora.crg_scoring import CRG_TASKS
from looplora.scoring import task_metric


def margin_signs(rows, size):
    """Compare each retained constraint to the same group's actual margin."""
    expected = {(i,k,j) for i in range(1,size) for k in {i+1,size} for j in range(1,5)}
    data = {(r["origin"],r["after"],r["group"]):r for r in rows}
    require(size >= 2 and len(data) == len(rows) and data.keys() == expected,
            "Incomplete or duplicate margin measurements")
    valid = []
    for (i,k,j), r in data.items():
        require(r["covered"] == data[i,size,j]["covered"], "Coverage changed between horizons")
        values = [r[key] for key in ("predicted","fixed_delta","actual_delta")]
        if not r["covered"]:
            require(all(v is None for v in values), "Inactive constraint has a margin")
            continue
        require(all(v is not None and isfinite(v) for v in values)
                and r["actual_delta"] <= r["fixed_delta"], "Invalid margin change")
        valid.append(r)
    out = []
    for horizon in ("next","final"):
        group = [r for r in valid if r["after"] == (r["origin"]+1 if horizon=="next" else size)]
        protected = [r for r in group if r["predicted"] >= 0]
        missed = [r for r in protected if r["actual_delta"] < 0]
        out.append(dict(horizon=horizon, rows=len(group), nonnegative=len(protected),
                        missed=len(missed), fixed_decline=sum(r["fixed_delta"] < 0 for r in missed),
                        new_rival_only=sum(r["fixed_delta"] >= 0 for r in missed)))
    return out


def operation(rows, initial=None):
    """Condition on the reference transformation, never on the model's output."""
    def mask(items,key):
        return np.asarray([x[key] for x in items],dtype=bool)
    same = mask(rows,"identity_target")
    copies = mask(rows,"identity_output")
    valid = mask(rows,"valid")
    solved = mask(rows,"value")
    require(np.all(~copies | (valid & (same==solved))) and np.all(~solved | (same==copies)),
            "Wrong distinction between transformation and identity")
    out = dict(count=len(rows),identity=int(same.sum()),require_change=int((~same).sum()),
               solved_identity=int((solved & same).sum()),solved_change=int((solved & ~same).sum()),
               copies_wrong=int((~same & copies).sum()),invalid_change=int((~same & ~valid).sum()))
    if initial is None:
        return out
    require([(x["cluster"],x["identity_target"]) for x in initial]==
            [(x["cluster"],x["identity_target"]) for x in rows], "Different matrix examples")
    acquired = ~same & mask(initial,"value")
    dropped = acquired & ~solved
    out.update(acquired_change=int(acquired.sum()),dropped_invalid=int((dropped & ~valid).sum()),
               dropped_copy=int((dropped & copies).sum()),dropped_other=int((dropped & valid & ~copies).sum()),
               new_change=int((~acquired & ~same & solved).sum()))
    require(out["acquired_change"]+out["new_change"]-sum(out["dropped_"+k] for k in
            ("invalid","copy","other"))==out["solved_change"],"Non-identity flip mismatch")
    return out


def changes(task, before, after):
    """Separate the two directions of score changes for aligned generation frames."""
    require(before and [r["cluster"] for r in before] == [r["cluster"] for r in after],
            "Incompatible paired observations")
    a,b = (np.asarray([x["value"] for x in rows],dtype=float) for rows in (before,after))
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite generated score")
    result = dict(count=len(before), before=float(a.mean()), after=float(b.mean()),
                  F=float((a-b).mean()), loss=float(np.maximum(a-b,0).mean()),
                  gain=float(np.maximum(b-a,0).mean()), lost=None, new=None, lost_length=None,
                  lost_invalid=None, lost_valid=None, valid_before=None, valid_after=None)
    if task_metric(task) == "accuracy":
        require(np.isin(a,[0.,100.]).all() and np.isin(b,[0.,100.]).all(), "Expected binary scores")
        lost = a > b
        result.update(lost=int(lost.sum()),new=int((b>a).sum()),
                      lost_length=sum(int(r["length"]) for r,hit in zip(after,lost) if hit))
        if task in CRG_TASKS:
            require(all(r["valid"] in (0,1) and r["value"]<=100*r["valid"]
                        for frame in (before,after) for r in frame), "Invalid correct CRG answer")
            valid = np.asarray([x["valid"] for x in after],dtype=bool)
            result.update(lost_invalid=int((lost & ~valid).sum()),lost_valid=int((lost & valid).sum()),
                          valid_before=sum(r["valid"] for r in before),valid_after=int(valid.sum()))
    return result


def influence(panel,names,methods):
    """Consecutive changes sum to endpoint loss, counting recoveries with the opposite sign."""
    transitions, endpoints = [], []
    size = len(names)
    for j,name in enumerate(names[:-1],1):
        for method in methods:
            delta = changes(name,panel[method,j,j],panel[method,size,j])
            endpoints.append(dict(method=method,position=j,task=name,**delta))
        jump = 0.
        for k in range(j+1,size+1):
            delta = changes(name,panel["ours",k-1,j],panel["ours",k,j])
            jump += delta["F"]
            transitions.append(dict(position=j,task=name,stage=k,trained=names[k-1],**delta))
        first = panel["ours",j,j]
        last = panel["ours",size,j]
        require(abs(jump-changes(name,first,last)["F"])<1e-8, "Transition changes do not close")
    return transitions,endpoints


def observations(data, key, clusters):
    require(key in data, f"Missing evaluation {key}")
    rows = data[key]
    require(rows and [r["cluster"] for r in rows] == clusters, f"Changed prompt support at {key}")
    out = np.array([r["value"] for r in rows], dtype=np.float64)
    require(np.all((0 <= out) & (out <= 100)), "Out-of-range score")
    return out


def columns(data, method, j, size, clusters):
    a = observations(data, (method, j, j), clusters)
    p = observations(data, (method, size, j), clusters)
    u = observations(data, ("base" if j == 1 else method, j-1, j), clusters)
    return dict(U=u, learning=a-u, A=a, P=p, F=a-p, loss=np.maximum(a-p, 0), gain=np.maximum(p-a, 0))


def support(data, j, size):
    require(("mixed", size, j) in data, "Missing mixed control")
    return [r["cluster"] for r in data["mixed", size, j]]


def summarize(data, names, methods):
    """Equal task weights, including the last task unless the field ends in '_old'."""
    size = len(names)
    require(size > 1, "Incomplete stream")
    summary = {}
    tasks = {m: [] for m in [*methods, "mixed"]}
    for j, name in enumerate(names, 1):
        binary = task_metric(name) == "accuracy"
        clusters = support(data, j, size)
        common = dict(position=j, task=name, count=len(clusters), clusters=len(set(clusters)))
        mixed = observations(data, ("mixed", size, j), clusters)
        tasks["mixed"].append(dict(common, P=float(mixed.mean())))
        for method in methods:
            cols = columns(data, method, j, size, clusters)
            a, p = cols["A"], cols["P"]
            if binary:
                require(np.isin(a, [0,100]).all() and np.isin(p, [0,100]).all(), "Nonbinary task")
            immediate, final = data[method,j,j], data[method,size,j]
            stats = {k:float(v.mean()) for k,v in cols.items()}
            stats.update(mixed=float(mixed.mean()), P_minus_M=float((p-mixed).mean()),
                         lost=int((a > p).sum()) if binary else None,
                         new=int((p > a).sum()) if binary else None,
                         trim_A=fmean(x["trim"] for x in immediate), trim_P=fmean(x["trim"] for x in final),
                         cap_A=fmean(x["length"]*100 for x in immediate),
                         cap_P=fmean(x["length"]*100 for x in final),
                         unique_A=cluster_mean(a, clusters), unique_P=cluster_mean(p, clusters))
            require(abs(stats["loss"]-stats["gain"]-stats["F"]) < 1e-8, "Loss/gain mismatch")
            tasks[method].append(dict(common, **stats))
    summary["mixed"] = dict(P=fmean(r["P"] for r in tasks["mixed"]))
    for method in methods:
        table = tasks[method]
        keys = ("U","learning","A","P","F","loss","gain","P_minus_M",
                "trim_A","trim_P","cap_A","cap_P","unique_A","unique_P")
        total = {k:fmean(r[k] for r in table) for k in keys}
        for k in ("A","P","F","loss","gain"):
            total[k+"_old"] = fmean(r[k] for r in table[:-1])
        require(abs(total["A"]-total["P"]-total["F"]) < 1e-8 and
                abs(total["U"]+total["learning"]-total["A"]) < 1e-8 and
                abs(total["P"]-total["P_minus_M"]-summary["mixed"]["P"]) < 1e-8,
                "Score decomposition does not close")
        summary[method] = total
    return summary, tasks


def cluster_mean(v, groups):
    _, inv = np.unique(groups, return_inverse=True)
    return float((np.bincount(inv, weights=v)/np.bincount(inv)).mean())


def replicate(values, groups, draws, seed):
    """Sample prompt clusters, preserving the original number of copies within each cluster."""
    _, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = np.bincount(idx)
    weights = rng.multinomial(len(n), np.full(len(n), 1/len(n)), size=draws).astype(np.float64)
    sums = np.stack([np.bincount(idx, weights=col) for col in values.values()], axis=1)
    sample = (weights @ sums)/(weights @ n)[:, None]
    return {k:sample[:,i] for i,k in enumerate(values)}


def pairs(data, names, ref, draws=4000):
    """Ours minus comparator. Positive F indicates *more* forgetting by the candidate."""
    tasks, samples = [], []
    size = len(names)
    for j, name in enumerate(names, 1):
        clusters = support(data, j, size)
        mine = columns(data, "ours", j, size, clusters)
        base = columns(data, ref, j, size, clusters)
        diff = {k:mine[k]-base[k] for k in mine}
        samples.append(replicate(diff, clusters, draws, seed=101000+j))
        row = dict(position=j, task=name, **{k:float(v.mean()) for k,v in diff.items()})
        if j < size and task_metric(name) == "accuracy":
            both = (mine["A"] == 100) & (base["A"] == 100)
            row.update(common=int(both.sum()), ours_lost=int((mine["P"][both] == 0).sum()),
                       ref_lost=int((base["P"][both] == 0).sum()))
        else:
            row.update(common=None, ours_lost=None, ref_lost=None)
        tasks.append(row)
    total = {}
    for key in [*samples[0], "F_old", "loss_old", "gain_old"]:
        column = key.removesuffix("_old")
        end = size - int(key.endswith("_old"))
        total[key] = fmean(r[column] for r in tasks[:end])
        draws = np.mean([s[column] for s in samples[:end]], axis=0)
        total[key+"_lo"], total[key+"_hi"] = map(float, np.quantile(draws, [.025,.975]))
        if end > 1:
            omit = [(total[key]*end-t[column])/(end-1) for t in tasks[:end]]
            total[key+"_loo_low"], total[key+"_loo_high"] = min(omit), max(omit)
    for key in ("common", "ours_lost", "ref_lost"):
        total[key] = sum(r[key] for r in tasks if r[key] is not None)
    return total, tasks


def diagnostic(data, method, j, last):
    """Track binary hits at all stage ends. No oracle score is substituted for a measured endpoint."""
    clusters = [r["cluster"] for r in data[method,j,j]]
    v = np.array([observations(data,(method,k,j),clusters) for k in range(j,last+1)])
    require(np.isin(v, [0.,100.]).all(), "Path counts require binary grading")
    ok = v == 100
    first, final = ok[0], ok[-1]
    late = (~first) & ok.any(axis=0)
    always = ok.all(axis=0)
    return dict(initial=int(first.sum()), final=int(final.sum()),
                initial_lost=int((first & ~final).sum()), initial_retained_always=int(always.sum()),
                initial_recovered=int((first & ~always & final).sum()),
                late=int(late.sum()), late_lost=int((late & ~final).sum()),
                late_retained=int((late & final).sum()), never=int((~ok.any(axis=0)).sum()))
