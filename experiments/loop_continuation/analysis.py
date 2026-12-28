"""Separate exact task grades from teacher-forced token diagnostics."""
import numpy as np
from . import positions


def risk_set(scores, i):
    """Rows run contiguously from stage i to 10 inclusive; k runs from i+1 to 9."""
    if scores.ndim != 2 or len(scores) != 11-i or not np.isin(scores, (0, 1)).all():
        raise ValueError("Need the complete binary panel including exit and stage 10")
    risk = np.logical_and.accumulate(scores, axis=0)[1:-1]
    return risk, risk & (scores[2:] == 0)


def compact(i, data):
    """Retain enough to reconstruct the analyses without committing any token sequences."""
    out = {key: data[key] for key in ("group","length","passed","first","repair","stable",
                                      "pick","tie3","tie4","tie_rival","gap","third_gap")}
    length = out["length"]
    if not np.array_equal(data["q"], np.repeat(np.arange(len(length)), length)):
        raise ValueError("Inconsistent question ordering")
    q = data["q"]
    repair, stable = positions.eligible(q, data)
    if not (np.array_equal(repair, data["repair"]) and np.array_equal(stable, data["stable"])
            and np.array_equal(positions.sample_positions(q, repair, [s.decode() for s in data["group"]]),
                               data["pick"])):
        raise ValueError("Selection does not follow the predeclared rule")
    pick = data["pick"]
    out["oo"] = data["oo"][pick]
    for field in ("on","no","nn","now_gap","now_third","on_gap","no_gap","current_c"):
        out[field] = data[field][:,pick]
    out["distinct"] = data["rival"] != data["c"]
    offsets = np.cumsum(length) - length
    first = data["first"]
    valid = (first < length) & (data["emitted"] >= 0)
    index = offsets + np.minimum(length-1, first)
    out["word"] = valid
    out["hit_c"] = valid & (data["emitted"] == data["c"][index])
    out["hit_rival"] = valid & (data["emitted"] == data["rival"][index])
    out["strict_native"] = np.empty_like(first, dtype=bool)
    out["same_native"] = np.empty_like(first, dtype=bool)
    # Compare the first token discrepancy including EOS. Draw no conclusion from native ties.
    for t in range(11-i):
        top = data["new_fourth"][t-1] if t else data["fourth"]
        tied = data["now_tie4"][t-1] if t else data["tie4"]
        before = data["pos"] <= first[t, q]
        out["strict_native"][t] = ~np.logical_or.reduceat(before & tied, offsets)
        prior = data["pos"] < first[t,q]
        equal = ~np.logical_or.reduceat(prior & (top != data["target"]), offsets)
        equal &= (first[t] == length) | (valid[t] & (top[index[t]] == data["emitted"][t]))
        out["same_native"][t] = equal
    risk_set(out["passed"], i)
    return out


def ids(d):
    return np.repeat(np.arange(len(d["length"])), d["length"])


def pick_index(d):
    q = ids(d)
    idx = np.flatnonzero(d["pick"])
    which = q[idx]
    pos = idx - (np.cumsum(d["length"])-d["length"])[which]
    return idx, which, pos


def build_forecasts(arm, split, i, d):
    """Score next-stage failure while the question has never failed on this trajectory."""
    risk, event = risk_set(d["passed"], i)
    idx, which, pos = pick_index(d)
    records = []
    for t, (r, e) in enumerate(zip(risk, event, strict=True)):
        for j in np.flatnonzero(r[which]):
            q = int(which[j])
            # t=0 always uses the first later measurement (k=i+1). No future variable enters x.
            assert d["passed"][:t+2,q].all() and e[q] == (d["passed"][t+2,q] == 0)
            records.append(dict(arm=arm, split=split, i=i, k=i+t+1, q=q, group=d["group"][q].decode(),
                                y=int(e[q]), pos=int(pos[j]), length=int(d["length"][q]),
                                eos=int(pos[j]+1 == d["length"][q]),
                                reachable=int(d["first"][t+1,q] >= pos[j]),
                                oo=float(d["oo"][j]), old_gap=float(d["gap"][idx[j]]),
                                old_third=float(d["third_gap"][idx[j]]),
                                third_gap=float(d["now_third"][t,j]),
                                **{key:float(d[key][t,j]) for key in ("on","no","nn","now_gap","current_c")}))
    return records


def losses(i, d, when):
    scores = d["passed"]
    risk_set(scores, i)
    if when == "first":
        mask = (scores[0] == 1) & (scores[1:] == 0).any(0)
        where = (scores[1:] == 0).argmax(0)+1
    elif when == "final":
        mask = (scores[0] == 1) & (scores[-1] == 0)
        where = np.full(scores.shape[1], 10-i)
    else:
        raise ValueError("Choose first or final")
    q = np.flatnonzero(mask)
    t = where[q]
    pos = d["first"][t,q]
    ok = pos < d["length"][q]
    index = (np.cumsum(d["length"])-d["length"])[q] + np.minimum(pos, d["length"][q]-1)
    return q, t, pos, ok, index


def coverage(i, d, when):
    q, t, pos, ok, index = losses(i, d, when)
    at = ok & d["repair"][index]
    old_ok = d["first"][0,q] >= pos
    unique = at & ~d["tie_rival"][index] & d["word"][t,q]
    diff = unique & d["distinct"][index]
    hc = d["hit_c"][t,q]
    hr = d["hit_rival"][t,q]
    any_repair = np.logical_or.reduceat(d["repair"], np.cumsum(d["length"])-d["length"])
    return dict(learned=int(d["passed"][0].sum()), lost=len(q), covered=int(any_repair[q].sum()),
                old_differs=int((d["first"][0,q] < d["length"][q]).sum()),
                observed_error=int(d["word"][t,q].sum()), at_repair=int(at.sum()),
                at_pick=int((ok & d["pick"][index]).sum()), before_eos=int((at & (pos+1<d["length"][q])).sum()),
                at_stable=int((ok & d["stable"][index]).sum()), at_old_reachable=int((at & old_ok).sum()),
                return_c=int((at & hc).sum()), rival_unique_n=int(unique.sum()),
                return_rival=int((unique & hr).sum()), rivals_differ=int(diff.sum()),
                distinct_c=int((diff & hc).sum()), distinct_rival=int((diff & hr).sum()),
                other=int((diff & ~hc & ~hr).sum()), native_unambiguous=int(d["strict_native"][t,q].sum()),
                native_disagrees=int((d["strict_native"][t,q] & ~d["same_native"][t,q]).sum()))


def match(i, d, when):
    """Exact task, output length, EOS, position and binned old advantage. No new data in matching."""
    who, _, _, ok, index = losses(i, d, when)
    hit = np.zeros(len(d["gap"]), bool)
    hit[index[ok]] = True
    q = ids(d)
    length = d["length"]
    pos = np.arange(len(q)) - (np.cumsum(length)-length)[q]
    pool = (d["passed"][0,q] == 1) & (d["first"][0,q] >= pos) & (d["repair"] | d["stable"])
    margin_bin = np.searchsorted([.5,1,2,4,8,16,32,64], d["gap"], side="right")
    # Position and length determine EOS. Estimate the overlap-weighted rate for each side.
    keys = np.stack((length[q], pos, margin_bin), axis=1)[pool]
    _, label = np.unique(keys, axis=0, return_inverse=True)
    label = label.ravel()
    n = []
    rate = []
    for key in ("repair","stable"):
        group = d[key][pool]
        count = np.bincount(label, weights=group)
        events = np.bincount(label, weights=group & hit[pool])
        n.append(count)
        rate.append(events / np.maximum(count, 1))
    mass = np.minimum(*n)
    return dict(questions=len(length), lost=len(who), repair_opportunities=int(n[0].sum()),
                stable_opportunities=int(n[1].sum()), strata=int((mass>0).sum()), mass=int(mass.sum()),
                repair_hits=float(rate[0]@mass), stable_hits=float(rate[1]@mass))
