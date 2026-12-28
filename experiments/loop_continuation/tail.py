"""Explain a measured 10% tail using all old tasks, with fractional attribution of ties."""
import numpy as np

from . import evidence,risk


def contributions(blocks):
    """Give each task equal prior mass. Split any boundary tie in proportion to prior mass."""
    if not blocks or any(x.ndim!=1 or not len(x) or not np.isfinite(x).all() for x in blocks.values()):
        raise ValueError("Nonempty finite vectors required")
    alpha=.1
    tasks=np.concatenate([np.repeat(i,len(x)) for i,x in blocks.items()])
    scores=np.concatenate(list(blocks.values()))
    weights=np.concatenate([np.full(len(x),1./len(x)/len(blocks)) for x in blocks.values()])
    order=np.argsort(-scores)
    threshold=scores[order[np.searchsorted(np.cumsum(weights[order]),alpha)]]
    top=scores>threshold
    at=scores==threshold
    fraction=np.clip((alpha-weights[top].sum())/weights[at].sum(),0,1)
    mass=weights*(top+fraction*at)/alpha
    value=risk.tail(scores,weights)
    out={}
    for j,items in blocks.items():
        include=tasks==j
        exclude=~include
        leave=risk.tail(scores[exclude],weights[exclude]) if exclude.any() else None
        out[j]=dict(n=len(items),mass=float(mass[include].sum()),
                    contribution=float(mass[include]@items),tail=value,cut=float(threshold),
                    individual=risk.tail(items,np.ones(len(items))),leave_out=leave)
    np.testing.assert_allclose([mass.sum(),sum(r["contribution"] for r in out.values())],
                               [1.,value],atol=1.e-10,rtol=1.e-10)
    return out


def explain(arm,split,panels,histories):
    """Use only original forward margins. Match every row against the independent risk table."""
    answer=[]
    for r in histories:
        if r["arm"]!=arm or r["split"]!=split or r["scope"]!="history":
            continue
        i,k=int(r["i"]),int(r["k"])
        blocks={"full":{},"joint":{}}
        for j in range(1,i+1):
            d=panels[j]
            old=d["oo"].astype(float)
            if not old.size:
                continue
            f=1.-d["nn"][k-j-1].astype(float)/old
            s=1.-d["on"][k-j-1].astype(float)/old
            blocks["full"][j]=f
            blocks["joint"][j]=np.maximum(f,s)
        for name,entries in blocks.items():
            evidence.check(len(entries)==int(r["tasks"]) and sum(map(len,entries.values()))==int(r["n"]),
                           "Unaligned history decomposition")
            expected=float(r["actual_tail" if name=="joint" else "actual_full_tail"])
            for j,v in contributions(entries).items():
                np.testing.assert_allclose(v["tail"],expected,atol=1.e-9,rtol=1.e-10)
                answer.append(dict(arm=arm,split=split,path=name,i=i,k=k,j=j,**v))
    return answer
