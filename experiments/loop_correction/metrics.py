"""Descriptive paired estimates. Resampling is within tasks, never across training runs."""
from math import fsum, isfinite
from statistics import fmean

import numpy as np

from experiments.long_training_retention.catalog import require, digest
from looplora.crg_scoring import CRG_TASKS
from looplora.scoring import task_metric


def scale_differences(tasks, cells, anchor=64000):
    """Separate the change in the diagonal and the change after leaving a task."""
    runs, fingerprints = {}, {}
    for r in tasks:
        if r["method"]=="mixed":
            continue
        group = runs.setdefault((r["tag"],r["method"]),{})
        stream = group.setdefault(r["budget"],{})
        require(r["position"] not in stream, "Duplicate task in scale comparison")
        stream[r["position"]] = r
    comparisons = {key for key,group in runs.items() if anchor in group and len(group)>1}
    for cell in cells:
        if (cell["tag"],cell["method"]) not in comparisons:
            continue
        key = cell["tag"],cell["method"],cell["budget"],cell["j"]
        fingerprint = tuple(cell[k] for k in ("task","rows","ids","prompts","cap","decoder","hardware"))
        require(fingerprints.setdefault(key,fingerprint)==fingerprint, "Changed within-budget inputs")
    overall, detail = [], []
    for (tag,method),group in runs.items():
        if (tag,method) not in comparisons:
            continue
        base = group[anchor]
        size = len(base)
        require(size>1 and set(base)==set(range(1,size+1)), "Missing reference task")
        for n in sorted(group):
            if n<=anchor:
                continue
            require(group[n].keys()==base.keys(), "Missing task in scale comparison")
            meta = dict(tag=tag,method=method,anchor=anchor,budget=n)
            rows = []
            for j in range(1,size+1):
                a,b = base[j],group[n][j]
                src = fingerprints.get((tag,method,anchor,j))
                require(src and src==fingerprints.get((tag,method,n,j))
                        and all((x["task"],x["count"])==src[:2] for x in (a,b))
                        and a["clusters"]==b["clusters"], "Unmatched scale inputs")
                require(all(abs(x["U"]+x["learning"]-x["A"])<1e-8 and
                            abs(x["A"]-x["P"]-x["F"])<1e-8 and
                            (j<size or abs(x["F"])<1e-8) for x in (a,b)),
                        "Invalid task decomposition")
                delta = {"delta_"+k:b[k]-a[k] for k in ("U","learning","A","P","F")}
                delta["delta_M"] = b["mixed"]-a["mixed"]
                rows.append(dict(meta,position=j,task=a["task"],**delta,
                                 delta_gap=delta["delta_P"]-delta["delta_M"],
                                 acquisition_contribution=delta["delta_A"]/size,
                                 retention_contribution=-delta["delta_F"]/size))
            change = {k:fmean(r[k] for r in rows) for k in
                      ("delta_U","delta_learning","delta_A","delta_P","delta_M","delta_gap")}
            change["delta_F_old"] = fmean(r["delta_F"] for r in rows[:-1])
            change["retention_contribution"] = fsum(r["retention_contribution"] for r in rows)
            require(abs(change["delta_A"]+change["retention_contribution"]-change["delta_P"])<1e-8,
                    "Inconsistent change in terminal score")
            overall.append(dict(meta,**change))
            detail.extend(rows)
    return overall,detail


def step_usage(training):
    """Path length in the training metric, without the initial task that has no history."""
    trajectory, steps = training["trajectory"], training["steps"]
    require(len(trajectory)>=2 and trajectory[0]["stage"]==1, "Missing first stage")
    start, rho = trajectory[0]["g"], trajectory[1]["rho"]
    require(0 < start < len(steps) and isfinite(rho) and rho>0., "Invalid step metric")
    keys = ("length","active","repeat","repeat_inactive","squared","depth_squared")

    def ratios(row):
        def pct(a,b):
            return 100*a/b if b else None
        return dict(row, active_pct=pct(row["active"],row["length"]),
                    repeat_pct=pct(row["repeat"],row["length"]),
                    repeat_inactive_pct=pct(row["repeat_inactive"],row["length"]),
                    active_within_repeat_pct=pct(row["repeat"]-row["repeat_inactive"],row["repeat"]),
                    depth_squared_pct=pct(row["depth_squared"],row["squared"]))

    rows = []
    for index, segment in enumerate(trajectory[1:],2):
        end = segment["g"]
        require(segment["stage"]==index and segment["rho"]==rho and start<end<=len(steps),
                "Changed historical step metric or stage")
        row = dict.fromkeys(keys,0.)
        for s,new in zip(steps[start:end],segment["first_seen"],strict=True):
            require(s["stage"]==index and 0<=new<=s["rows"] and s["conflicts"]>=0
                    and all(isfinite(s[k]) and s[k]>=0 for k in ("radius","budget_used","z_norm")),
                    "Malformed optimizer step")
            length = s["radius"]*s["budget_used"]
            depth = rho*s["z_norm"]**2
            hit = s["conflicts"]>0
            require(isfinite(length) and depth<=length**2*(1+1e-8) and (hit or not depth),
                    "Coefficient displacement incompatible with written step")
            row["length"] += length
            row["active"] += length if hit else 0.
            row["repeat"] += length if not new else 0.
            row["repeat_inactive"] += length if not new and not hit else 0.
            row["squared"] += length**2
            row["depth_squared"] += depth
        rows.append(dict(stage=index,task=segment["task"],**ratios(row)))
        start = end
    require(start==len(steps),"Uncommitted optimizer steps")
    return ratios({k:fsum(r[k] for r in rows) for k in keys}), rows


def choice_counts(rows, before=None):
    """Classify exact-match losses without assuming that the chosen label was lost."""
    require(rows and all(x["choice"] in (0,1,2,3) and x["value"] in (0,100)
                         and x["first_right"] in (0,1) and x["stopped"] in (0,1)
                         and (x["choice"] or not (x["first_right"] or x["stopped"]))
                         and (not x["stopped"] or x["value"]==100*x["first_right"])
                         for x in rows), "Inconsistent label or stopping record")
    out = dict(count=len(rows),valid=sum(x["choice"]!=0 for x in rows),
               exact=sum(x["value"]==100 for x in rows),
               first_right=sum(x["first_right"] for x in rows),
               stopped=sum(x["stopped"] for x in rows),
               lost=None,lost_right=None,lost_wrong=None,lost_other=None)
    if before is not None:
        require([x["cluster"] for x in rows]==[x["cluster"] for x in before],
                "Unmatched label rows")
        missed = [y for x,y in zip(before,rows,strict=True) if x["value"]==100 and y["value"]==0]
        out.update(lost=len(missed),lost_right=sum(y["first_right"] for y in missed),
                   lost_wrong=sum(bool(y["choice"]) and not y["first_right"] for y in missed),
                   lost_other=sum(not y["choice"] for y in missed))
        require(out["lost"]==out["lost_right"]+out["lost_wrong"]+out["lost_other"],
                "Unaccounted label loss")
    return out


def choice_sensitivity(official,size,final,acquired=None):
    """Replace only two per-task means. Pooled question counts are not task weights."""
    def change(cells):
        require(size>2 and len(cells)==2 and all(r["count"]>0 for r in cells),"Expected two old tasks")
        return sum((r["first_right"]-r["exact"])*100/r["count"] for r in cells)
    d_p = change(final)
    result = dict(first_A=None,first_P=official["P"]+d_p/size,first_F_old=None)
    if acquired is not None:
        d_a = change(acquired)
        result.update(first_A=official["A"]+d_a/size,first_F_old=official["F_old"]+(d_a-d_p)/(size-1))
        require(abs(result["first_A"]-result["first_P"]-result["first_F_old"]*(size-1)/size)<1e-7,
                "Choice sensitivity does not close")
    return result


def format_values(name, rows):
    if name in ("C-STANCE","FOMC"):
        return [100*r["first_right"] for r in rows]
    key = "trim" if name in ("NumGLUE-cm","NumGLUE-ds") else "value"
    return [r[key] for r in rows]


def format_sensitivity(data,names,method):
    """Two label decisions and two whitespace checks. Keep the four other metrics unchanged."""
    def scores(last):
        return [fmean(format_values(name,data[method,len(names) if last else j,j]))
                for j,name in enumerate(names,1)]
    final = scores(True)
    out = dict(adjusted_A=None,adjusted_P=fmean(final),adjusted_F_old=None)
    if method!="mixed":
        start = scores(False)
        out.update(adjusted_A=fmean(start),adjusted_F_old=fmean(start[:-1])-fmean(final[:-1]))
    return out


def regrade_readout(readout,probe):
    require(probe["readout"]==digest(readout) and readout["stage"]==len(readout["rows"])==8
            and all(probe[k]==readout[k] for k in ("tag","n"))
            and [r["task"] for r in probe["rows"]]==["C-STANCE","FOMC","NumGLUE-cm","NumGLUE-ds"],
            "Different TRACE readout")
    arms = ("repeat","zero")
    scores = {key:[r[key] for r in readout["rows"]] for key in arms}
    total = {key:fmean(s) for key,s in scores.items()}
    rows = []
    for f in probe["rows"]:
        i = f["position"]-1
        require(0<=i<8 and f["task"]==readout["rows"][i]["task"],"Wrong readout task")
        n = readout["rows"][i]["count"]
        row = dict(task=f["task"],count=n)
        for key in arms:
            raw,adj = f[key]["scores"],f[key]["adjusted"]
            require(len(raw)==len(adj)==n and set(raw+adj)<={0,100}
                    and abs(fmean(raw)-scores[key][i])<1e-8, "Changed readout scores")
            row[key],row["adjusted_"+key] = int(sum(raw)/100),int(sum(adj)/100)
            scores[key][i] = fmean(adj)
        row["changed_adjusted"] = sum(a!=b for a,b in zip(f["repeat"]["adjusted"],
                                                           f["zero"]["adjusted"],strict=True))
        rows.append(row)
    total.update({"adjusted_"+key:fmean(s) for key,s in scores.items()})
    total["delta"] = total["repeat"]-total["zero"]
    total["adjusted_delta"] = total["adjusted_repeat"]-total["adjusted_zero"]
    return rows,total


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
