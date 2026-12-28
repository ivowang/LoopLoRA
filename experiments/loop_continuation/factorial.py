"""Equal-call comparisons on adjudicated dev failures, with frozen positions and interventions."""
from itertools import permutations
from collections import defaultdict

import numpy as np

from . import analysis,evidence,generate
from .evidence import check
from .measure import REPORT,save

CONTROLS=(0,7,8,15)
SINGLES=(1,2,4,8)


def cases(d,i):
    """One entry per distinct question/stage, union of first and terminal loss panels."""
    out={}
    offsets=np.cumsum(d["length"])-d["length"]
    for when in ("first","final"):
        for q in range(len(offsets)):
            y=d["passed"][:,q]
            if not y[0] or y.all() or (when=="final" and y[-1]):
                continue
            t=int(np.flatnonzero(y==0)[0]) if when=="first" else 10-i
            pos=int(d["first"][t,q])
            if (pos>=d["first"][0,q] or not d["word"][t,q] or
                not d["strict_native"][t,q] or not d["same_native"][t,q]):
                continue
            start=offsets[q]
            idx=start+pos
            if not (d["gap"][start:idx+1]>0).all():
                continue
            check(idx<start+d["length"][q],"Outside the target")
            values=[d["deviation_"+key][t-1,q] for key in ("now_gap","on_gap","no_gap")]
            check(values[0]<0,"Missing current word error")
            key=(i+t,q)
            if key not in out:
                out[key]=dict(pos=pos,first=False,final=False,group=d["group"][q].decode(),
                              checks=np.array([*values,d["gap"][idx]]),
                              **{k:bool(d[k][idx]) for k in ("repair","stable","pick")})
            out[key][when]=True
        for subset in ("all","repair","stable","pick"):
            target=analysis.restorations(i,d,when,subset)
            found=sum(bool(v[when] and (subset=="all" or v[subset])) for v in out.values())
            check(target["comparable"]==found,"Incorrect first-error denominator")
    return out


def shapley(v):
    """Per-question average marginal change over all 24 ways to restore four calls."""
    result=np.zeros((len(v),4))
    for order in permutations(range(4)):
        before=0
        for j in order:
            after=before|(1<<j)
            result[:,j]+=v[:,after]-v[:,before]
            before=after
    x=result/24.
    np.testing.assert_allclose(x.sum(1),1.)
    return x


def intervals(group,a,b):
    _,idx=np.unique(group,return_inverse=True)
    den=np.bincount(idx)
    num=np.column_stack([np.bincount(idx,weights=x) for x in (a,b)])
    rng=np.random.default_rng(101)
    series=[]
    for _ in range(20):
        draw=rng.integers(0,len(den),size=(100,len(den)))
        series.append(num[draw].sum(1)/den[draw].sum(1)[:,None])
    return np.quantile(np.vstack(series),[.025,.975],axis=0)


def describe(scores,groups,bootstrap):
    x=np.asarray(scores,float)
    n=len(x)
    check(x.shape==(len(groups),16) and np.isfinite(x).all() and (x[:,0]<0).all() and
          (x[:,15]>0).all(),"Expected 16 complete switch scores and strict endpoints")
    info=dict(n=n,groups=len(set(groups)))
    v=(x>0).astype(float)
    for k in range(16):
        info[f"restored_{k}"]=int(v[:,k].sum())
        info[f"gap_{k}"]=float(x[:,k].mean()) if n else None
        info[f"tie_{k}"]=int((x[:,k]==0).sum())
    size=np.array([m.bit_count() for m in range(16)])
    shortest=np.where(v,size,5).min(axis=1)
    nonmono=np.zeros(n,bool)
    for k in range(16):
        for bit in SINGLES:
            nonmono|=v[:,k]>v[:,k|bit]
    info.update(nonmonotone=int(nonmono.sum()),**{f"min{j}":int((shortest==j).sum()) for j in range(1,5)})
    phi=shapley(v)
    for j in range(4):
        info[f"phi_{j+1}"]=float(phi[:,j].mean()) if n else None
    a=v[:,8]-v[:,[1,2,4]].mean(1)
    b=phi[:,3]-phi[:,:3].mean(1)
    bounds=intervals(groups,a,b) if n and bootstrap else [[None]*2]*2
    info.update(single_delta=float(a.mean()) if n else None,phi_delta=float(b.mean()) if n else None,
                single_lo=bounds[0][0],single_hi=bounds[1][0],phi_lo=bounds[0][1],phi_hi=bounds[1][1])
    return info


def analyze(arm,folder,meta):
    panels,_=evidence.load(arm,"dev",False,folder)
    doc=evidence.read(folder/f"{arm}-probe.json")
    path=folder/f"{arm}-calls.npz"
    check(meta["arm"]==arm and meta["dev"]==doc["files"]["dev"] and meta["driver"]==doc["driver"],
          "Wrong sources for call comparisons")
    results=evidence.unpack(path,meta["file"])
    pooled=defaultdict(list)
    for i,d in panels.items():
        items=cases(d,i)
        z=results[i]
        check(set(z)=={"k","q","pos","gap"} and z["gap"].shape==(len(items),16) and
              list(zip(z["k"],z["q"],strict=True))==sorted(items),"Unexpected set of comparisons")
        for j,key in enumerate(sorted(items)):
            case=items[key]
            check(z["pos"][j]==case["pos"] and np.array_equal(z["gap"][j,list(CONTROLS)],case["checks"]),
                  "Mismatched counterfactual or anchor")
            for when in ("first","final"):
                if case[when]:
                    for subset in ("all","repair","pick","stable"):
                        if subset=="all" or case[subset]:
                            for task in (0,i):
                                pooled[when,subset,task].append((case["group"],z["gap"][j]))
    rows=[]
    for when in ("first","final"):
        for subset in ("all","repair","pick","stable"):
            for i in range(10):
                chosen=pooled[when,subset,i]
                x=np.array([v for _,v in chosen]).reshape(-1,16)
                stats=describe(x,[g for g,_ in chosen],i==0 and subset=="all")
                rows.append(dict(arm=arm,split="dev",when=when,subset=subset,i=i or None,**stats))
    return rows


def run(out=REPORT,folder=evidence.RECORDS):
    data=[]
    for arm in generate.ARMS:
        data.extend(analyze(arm,folder,evidence.read(folder/f"{arm}-calls.json")))
    save(out/"summary"/"calls.csv",data)


if __name__=="__main__":
    run()
