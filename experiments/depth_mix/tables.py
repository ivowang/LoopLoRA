"""Generate all descriptive tables from the paired, verified pass bits."""
import numpy as np

from experiments.long_training_retention.catalog import require
from . import analysis as a, policy as p, records as rec, frontier, switches


def aggregate(rows, scope):
    keys = [f"n{j:03b}" for j in range(8)] + [
        "total", "lost_recent", "lost_past", "recovered_recent", "recovered_past",
        "exit_intact", "exit_broken", "net"]
    return dict(scope=scope, **{name: sum(r[name] for r in rows) for name in keys})


def detailed(names, y):
    """One three-way table per seen task. All raw counts refer to events."""
    event_rows, groups, stages, gaps = [], [], [], []
    old, new = (y[p.POLICIES.index(label)] for label in (p.OLD, p.CURRENT))
    exits = new[range(10), range(10)]
    for label, x in zip(p.POLICIES, y, strict=True):
        before = len(event_rows)
        for k in range(1, 10):
            known = []
            for i in range(k+1):
                e = a.events(old[k, i], new[k, i], x[k, i], exits[i])
                known.append(dict(label=label, k=k+1, i=i+1, task=names[i], gap=k-i, **e))
            event_rows.extend(known)
            now = known[-1]
            acquired = now["n010"] + now["n011"]
            score = x[k].mean(-1) * 100
            change = score - new[k].mean(-1) * 100
            old_events = aggregate(known[:-1], "old")
            stages.append(dict(label=label, k=k+1, task=names[k], active=int(acquired > 0), A=score[k],
                               R=score[:k].mean(), previous=score[k-1], earlier=score[:k-1].mean() if k>1 else None,
                               seen=score[:k+1].mean(), dA=change[k], dR=change[:k].mean(),
                               d_previous=change[k-1], d_earlier=change[:k-1].mean() if k>1 else None,
                               acquired=acquired, kept=now["n011"], kept_pct=a.divide(now["n011"], acquired),
                               old_lost=old_events["n100"] + old_events["n101"], rescued=old_events["n101"],
                               old_added=old_events["n001"], old_broken=old_events["n110"]+old_events["n010"]))
        all_events = event_rows[before:]
        selections = dict(new=lambda r: r["gap"] == 0, old=lambda r: r["gap"] > 0,
                          previous=lambda r: r["gap"] == 1, earlier=lambda r: r["gap"] > 1,
                          terminal=lambda r: r["gap"] > 0 and r["k"] == 10)
        for scope, include in selections.items():
            groups.append(dict(label=label, **aggregate([r for r in all_events if include(r)], scope)))
        for gap in range(1, 10):
            indices = np.arange(gap, 10)
            score = x[indices, indices-gap].mean() * 100
            base = new[indices, indices-gap].mean() * 100
            gaps.append(dict(label=label, gap=gap, cells=len(indices), score=score, delta=score-base))
    return event_rows, groups, stages, gaps


def decompose(label, scope, events):
    """Contributions in percentage points using the same denominator as A or R."""
    values = {}
    w = a.weights(10)[scope]
    for part, key in (("rescue", "n101"), ("extra", "n001"), ("displaced", "n010"), ("damaged", "n110")):
        values[part] = sum(w[e["k"]-1, e["i"]-1] * 100 * e[key] / e["total"]
                           for e in events if e["label"] == label)
    return values


def total_scores(means, events, stages):
    current, old = means[p.CURRENT], means[p.OLD]
    result = []
    for s, mean in means.items():
        piece = decompose(s, "R", events)
        delta = {"d"+m: v - current[m] for m, v in mean.items()}
        require(abs(delta["dR"] - (piece["rescue"]+piece["extra"]-piece["displaced"]-piece["damaged"])) < 1e-9,
                "Old change must match stage-macro three-way counts")
        active = [r for r in stages if r["label"] == s and r["active"]]
        inactive = [r for r in stages if r["label"] == s and not r["active"]]
        require(len(active) + len(inactive) == 9, "Bad transition subsets")
        def avg(rows, key):
            return sum(row[key] for row in rows)/len(rows) if rows else None
        line = None
        if old["A"] <= mean["A"] <= current["A"] and current["A"] > old["A"]:
            ratio = (mean["A"] - old["A"]) / (current["A"] - old["A"])
            line = old["R"] + (current["R"] - old["R"]) * ratio
        rows = active + inactive
        wins = sum(r["dA"] > 0 and r["dR"] > 0 for r in rows)
        nondecreasing = sum(r["dA"] >= 0 and r["dR"] > 0 for r in rows)
        contribution = sum(r["dR"] for r in inactive)/9
        result.append(dict(label=s, fraction=sum(p.fractions(s))/4, **mean, **delta,
                           dR_vs_previous_model=mean["R"]-old["R"], wins=wins, not_lower=nondecreasing,
                           inactive_dR=contribution,
                           active_A=avg(active, "A"), active_R=avg(active, "R"),
                           inactive_A=avg(inactive, "A"), inactive_R=avg(inactive, "R"),
                           random_R=line, d_line=mean["R"]-line if line is not None else None,
                           **piece))
    return result


def receipts(lookup):
    cells, anchors = [], []
    orig = {(c["k"], c["position"]): c for c in p.reference()["cells"]}
    for k, label in sorted(lookup):
        rd = lookup[k, label]
        for i, x in enumerate(rd["cells"], 1):
            cells.append(dict(label=label, k=k, i=i, task=x["task"], correct=sum(x["pass"]),
                              score=x["score"]*100, valid=sum(x["valid"]), length=sum(x["length"]),
                              tokens=sum(x["tokens"]), cap=x["cap"], calls=x["calls"],
                              seconds=x["elapsed"], peak=x["peak"], QV=rd["projection_sha256"],
                              output=x["sha256"]))
            if label in (p.OLD, p.CURRENT):
                j = k - int(label == p.OLD)
                anchors.append(dict(label=label, k=k, i=i, task=x["task"], compared="archive", source=j,
                                    **rec.compare(x, orig[j, i])))
                if label == p.OLD:
                    prev = lookup[k-1, p.CURRENT]["cells"][i-1]
                    anchors.append(dict(label=label, k=k, i=i, task=x["task"], compared="previous", source=j,
                                        **rec.compare(x, prev)))
    return cells, anchors


def failed(mask, valid, length):
    hit, ok, cap = (x.astype(bool) for x in (mask, valid, length))
    return dict(n=int(hit.sum()), invalid=int((hit & ~ok).sum()), cap=int((hit & cap).sum()),
                invalid_cap=int((hit & ~ok & cap).sum()), valid_not_capped=int((hit & ok & ~cap).sum()))


def format_checks(lookup, y):
    """Score failure flags on the actual failing side, not on the successful output."""
    valid = a.values(lookup, "valid")
    length = a.values(lookup, "length")
    k, i = np.indices((10,10))
    new = ((i == k) & (k > 0))[:,:,None]
    old = (i < k)[:,:,None]
    n = p.POLICIES.index(p.CURRENT)
    o = p.POLICIES.index(p.OLD)
    rows = []
    for j, s in enumerate(p.POLICIES):
        lost = new & (y[o] == 0) & (y[n] == 1) & (y[j] == 0)
        saved = old & (y[o] == 1) & (y[n] == 0) & (y[j] == 1)
        rows.append(dict(label=s, scope="new", **failed(lost,valid[j],length[j])))
        rows.append(dict(label=s, scope="old", **failed(saved,valid[n],length[n])))
    return rows


def final_answers(names, terminal, exit_bits):
    require(terminal.shape == (19,10,256) and exit_bits.shape == (9,256) and len(set(names)) == len(names) == 10,
            "Need all terminal answers and historical exits")
    rows = []
    for label, result in zip(p.POLICIES, terminal.astype(np.int64), strict=True):
        diff = result-terminal[p.POLICIES.index(p.CURRENT)]
        hist = diff[:9]*exit_bits
        rows.append(dict(label=label, total=int(result.sum()), old_won=int((diff[:9]>0).sum()),
                         old_lost=int((diff[:9]<0).sum()), old_net=int(diff[:9].sum()), new_net=int(diff[9].sum()),
                         exit_won=int((hist>0).sum()),exit_lost=int((hist<0).sum()),
                         **dict(zip(names, result.sum(-1).tolist(), strict=True))))
    return rows


def terminal_support(names, terminal, exit_bits):
    """Count distinct end-of-stream losses touched by any measured non-endpoint."""
    require(len(names) == 10 and terminal.shape == (19,10,256) and exit_bits.shape == (9,256)
            and np.isin(terminal, [0,1]).all() and np.isin(exit_bits, [0,1]).all(),
            "Need all 19 interventions and the exits of the first nine tasks")
    by = dict(zip(p.POLICIES, terminal[:, :9].astype(bool), strict=True))
    losses = exit_bits.astype(bool) & ~by[p.CURRENT]
    hard = np.logical_or.reduce([by[s] for s in p.BINARY[1:-1]])
    uniform = np.logical_or.reduce([by[s] for s in p.CONTROLS])
    out = []
    for previous in (1,0):
        subset = losses & (by[p.OLD] == previous)
        for i, task in enumerate(["all", *names[:9]]):
            take = slice(None) if i == 0 else i-1
            masks = dict(losses=subset, hard=subset & hard, uniform=subset & uniform,
                         either=subset & (hard | uniform), neither=subset & ~(hard | uniform))
            out.append(dict(previous=previous, i=i, task=task,
                            **{k: int(v[take].sum()) for k,v in masks.items()}))
    return out


def compute(names, lookup, draws=10000):
    y = a.values(lookup)
    means, paired, depths = a.paired(y, draws=draws)
    event_rows, strata, stages, gaps = detailed(names, y)
    summary = total_scores(means, event_rows, stages)
    cells, endpoints = receipts(lookup)
    exits = y[p.POLICIES.index(p.CURRENT),range(9),range(9)]
    return dict(summary=summary, paired=paired, depths=depths, stages=stages, gaps=gaps, events=event_rows,
                strata=strata, cells=cells, endpoints=endpoints, boundary=frontier.analyze(summary),
                switches=switches.metrics(y), formats=format_checks(lookup, y),
                terminal=final_answers(names, y[:,-1], exits),
                support=terminal_support(names, y[:,-1], exits))
