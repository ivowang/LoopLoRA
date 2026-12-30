"""Independent-switch paired statistics. The same old prompt is reused across k."""
from statistics import fmean
import math
import numpy as np

from experiments.long_training_retention.catalog import require
from experiments.depth_reuse.analysis import cluster_means, SEED, DRAWS
from .metrics import effects
from .cells import first_stop

FIELDS=('new','old','seen')
PAIRS=(('trajectory','final'),('final','fisher'),('trajectory','fisher'),
       ('fisher','entry'),('final','entry'),('trajectory','entry'))


def cuts(groups,exclude):
    for group in groups:
        k=group['stage']
        if k in exclude:
            continue
        selected=[j for j in range(1,k+1) if j not in exclude]
        require(len(selected)>1,'No old panel')
        yield group,k,selected


def detail(groups,arm,exclude=frozenset()):
    out=[]
    for group,k,selected in cuts(groups,exclude):
        cells=group['cells']
        target={c['position']:c for c in cells[arm]}
        def scores(mode):
            return {c['position']:c['values'] for c in cells[mode]}
        d=effects(scores(arm),scores('entry'),k,exclude)
        require(math.isclose(d['old'],d['regained']-d['lost'],abs_tol=1.e-9), 'Net score mismatch')
        old=[target[j] for j in selected[:-1]]
        new=target[k]
        def fmt(r):
            return 100*fmean(r['valid'])
        out.append(dict(stage=k,task=new['task'],arm=arm,n_new=len(new['values']),n_old=len(old),
                        score=fmean(new['values']),old_score=fmean(fmean(t['values']) for t in old),
                        first_new=100*first_stop(new),first_old=100*fmean(map(first_stop,old)),
                        cap_new=100*fmean(new['length']),cap_old=100*fmean(fmean(t['length']) for t in old),
                        valid_new=fmt(new) if new['valid'][0]!=-1 else None,
                        valid_old=fmean(map(fmt,old)) if new['valid'][0]!=-1 else None,**d))
    return out


def contrast(groups,left,right,exclude=frozenset(),draws=DRAWS):
    """Fixed-task, paired row-weighted bootstrap, grouped by normalized prompt.

    For each task, collapse the switch weights first. Its same resample then
    contributes to all switch means and all three reported outcomes together.
    """
    panel=list(cuts(groups,exclude))
    n=len(panel)
    require(n>1 and draws>0,'Need more than one switch')
    contributions={}
    locked={}
    by_stage=np.zeros((n,3))
    for i,(group,k,selected) in enumerate(panel):
        width=len(selected)
        for j in selected:
            a,b=(group['cells'][m][j-1] for m in (left,right))
            def key(row):
                return tuple(row[v] for v in ('position','task','ids','prompts','cluster'))
            require(j==a['position'] and locked.setdefault(j,key(a))==key(a)==key(b)
                    and len(a['values'])==len(b['values'])==len(a['cluster']), 'Unpaired prompts')
            delta=np.subtract(a['values'],b['values'],dtype=np.float64)
            coeff=np.array([1.,0.,1/width] if j==k else [0.,1/(width-1),1/width])
            by_stage[i]+=delta.mean()*coeff
            values=contributions.setdefault(j,np.zeros((len(delta),3)))
            values+=delta[:,None]*coeff/n
    bootstrap=np.zeros((draws,3))
    for j,v in contributions.items():
        rng=np.random.default_rng(1009*SEED+j)
        bootstrap+=cluster_means(v,locked[j][-1],rng,draws)
    mean=by_stage.mean(axis=0)
    require(np.allclose(mean,sum(v.mean(0) for v in contributions.values()),atol=1e-10),
            'Prompt weights do not reproduce transition mean')
    omitted=(by_stage.sum(0)-by_stage)/(n-1)
    intervals=np.quantile(bootstrap,[.025,.975],axis=0)
    out={}
    for i,field in enumerate(FIELDS):
        out[field]=dict(n=n,mean=float(mean[i]),lo=float(intervals[0,i]),hi=float(intervals[1,i]),
                        min_loo=float(omitted[:,i].min()),max_loo=float(omitted[:,i].max()),
                        positive=int((by_stage[:,i]>1.e-10).sum()),tie=int((abs(by_stage[:,i])<=1.e-10).sum()))
    return out


def contrasts(tag,groups):
    rows=[]
    for exclude in ([set(),{6}] if tag=='ouro-trace' else [set()]):
        for left,right in PAIRS:
            pairs=contrast(groups,left,right,exclude)
            ds=[detail(groups,arm,exclude) for arm in (left,right)]
            for field,r in pairs.items():
                require(math.isclose(r['mean'],fmean(a[field]-b[field] for a,b in zip(*ds,strict=True)),
                                     abs_tol=1.e-9), 'Prompt-weighted and cell contrasts disagree')
                rows.append(dict(tag=tag,sample='full' if not exclude else 'exclude-cm',
                                 left=left,right=right,metric=field,**r))
    return rows
