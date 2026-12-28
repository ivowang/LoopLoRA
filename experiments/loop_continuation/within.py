"""Same old task, transition and fitted model. An exploratory check of frozen forecasts."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Pairs:
    info: dict
    positive: np.ndarray        # prompt ID for each matched event
    edge: np.ndarray            # event ID for each pair
    negative: np.ndarray        # prompt ID of the comparison row
    metrics: np.ndarray         # each row gives base/on concordance and base/on loss

    def score(self, counts=None):
        """Weight matched events equally, then controls within each event equally."""
        if counts is None:
            counts=np.ones(self.info["groups"])
        w=np.asarray(counts,dtype=float)
        if w.shape!=(self.info["groups"],) or (w<0).any() or not np.isfinite(w).all():
            raise ValueError("Invalid prompt counts")
        control=w[self.negative]
        mass=np.bincount(self.edge,weights=control,minlength=len(self.positive))
        freq=w[self.positive]*(mass>0)
        if not freq.sum():
            return None
        share=freq/np.where(mass>0,mass,1.)
        weights=share[self.edge]*control
        return (self.metrics@weights)/freq.sum()

    def summary(self,n_boot=2000):
        keys="rank_base rank_on loss_base loss_on drank dll drank_lo drank_hi dll_lo dll_hi".split()
        result=dict(self.info,status="sparse",draws=0,**dict.fromkeys(keys))
        if min(result["positive_groups"],result["negative_groups"])<5:
            return result
        rank0,rank1,ll0,ll1=self.score()
        result.update(status="ok",rank_base=rank0,rank_on=rank1,loss_base=ll0,loss_on=ll1,
                      drank=rank1-rank0,dll=ll0-ll1)
        rng=np.random.default_rng(101)
        g=self.info["groups"]
        draws=[]
        for _ in range(n_boot):
            weights=np.bincount(rng.integers(0,g,size=g),minlength=g)
            scores=self.score(weights)
            if scores is not None:
                x,y,u,v=scores
                draws.append((y-x,u-v))
        if draws:
            lo,hi=np.quantile(draws,[.025,.975],axis=0)
            result.update(draws=len(draws),drank_lo=lo[0],drank_hi=hi[0],dll_lo=lo[1],dll_hi=hi[1])
        return result


def pairs(data,model="on"):
    table=[r for r in data if r["status"]=="ok"]
    if len({(r["arm"],r["split"]) for r in table})>1:
        raise ValueError("Forecast trajectories must be separate")
    groups={v:k for k,v in enumerate(sorted({r["group"] for r in table}))}
    cells=defaultdict(lambda:([],[]))
    for r in table:
        p=np.asarray([r["p_base"],r["p_"+model]],float)
        if not ((0<p)&(p<1)).all() or int(r["y"]) not in (0,1):
            raise ValueError("Expected strictly interior predictions and binary outcomes")
        cells[r["i"],r["k"],r["fold"]][int(r["y"])].append((groups[r["group"]],p))
    pos,edge,neg,m=[],[],[],[]
    tasks=set()
    n_events=0
    for (i,k,fold),(keep,lost) in cells.items():
        n_events+=len(lost)
        for key,x in lost:
            refs=[(g,p) for g,p in keep if g!=key]
            if not refs:
                continue
            tasks.add(i)
            edge.extend([len(pos)]*len(refs))
            pos.append(key)
            neg.extend(g for g,_ in refs)
            y=np.array([p for _,p in refs])
            # For independent Bernoulli predictions, conditional on exactly one loss.
            log_odds=np.log(y)-np.log1p(-y)-np.log(x)+np.log1p(-x)
            m.append(np.column_stack(((x>y)+.5*(x==y),np.logaddexp(0,log_odds))))
    info=dict(scored=len(table),events=n_events,groups=len(groups),tasks=len(tasks),
              matched=len(pos),unmatched=n_events-len(pos),pairs=len(edge),
              positive_groups=len(set(pos)),negative_groups=len(set(neg)))
    return Pairs(info,np.asarray(pos,int),np.asarray(edge,int),np.asarray(neg,int),
                 np.vstack(m).T.copy() if m else np.empty((4,0)))


def compare(data,model="on"):
    parts=defaultdict(list)
    for r in data:
        parts[r["arm"],r["split"]].append(r)
    out=[]
    for (arm,split),rows in sorted(parts.items()):
        result=pairs(rows,model).summary()
        if model!="on":
            for k in ("rank","loss"):
                result[k+"_"+model]=result.pop(k+"_on")
        out.append(dict(arm=arm,split=split,**result))
    return out
