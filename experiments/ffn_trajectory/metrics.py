"""Unrounded effect sizes shared by the release tables and SwanLab."""
from statistics import fmean
from math import sqrt
from experiments.long_training_retention.catalog import require

ARMS = ('final','mean','trajectory','shuffled','matched')


def trials(tasks):
    """Return one row per perturbation. Equal old tasks, target-token weighted within task."""
    require(len(tasks)>=2 and [r['position'] for r in tasks]==list(range(1,len(tasks)+1)),
            'Missing or misordered task')
    k = len(tasks)
    new = tasks[-1]
    for i,trial in enumerate(new['trials']):
        arm,rho=trial['arm'],trial['rho']
        require(all(t['trials'][i]['arm']==arm and t['trials'][i]['rho']==rho for t in tasks),
                'Unpaired perturbations')
        old = [t['trials'][i] for t in tasks[:-1]]
        yield dict(stage=k,arm=arm,rho=rho,new=new['base']-trial['ce'],new_kl=trial['kl'],
                   new_rms=trial['response'],old=fmean(t['ce']-r['base'] for t,r in zip(old,tasks[:-1])),
                   kl=fmean(t['kl'] for t in old),old_rms=sqrt(fmean(t['response']**2 for t in old)))


def interpolate(rows,x,target,y):
    """First crossing from zero, using only increasing positive step sizes."""
    left = {x:0., y:0., 'rho':0.}
    for r in sorted((r for r in rows if r['rho']>0), key=lambda row:row['rho']):
        if left[x]<target<=r[x]:
            return left[y]+(r[y]-left[y])*(target-left[x])/(r[x]-left[x])
        left = r
    return None


def paired(rows,other,x,target,y):
    a = interpolate(rows,x,target,y)
    b = interpolate(other,x,target,y)
    return None if a is None or b is None else (a,b)


def effects(scores,entry,k,exclude=frozenset()):
    """Gross loss and recovery are per item. Old-task changes are macro averages."""
    if k in exclude:
        return None
    old = [j for j in range(1,k) if j not in exclude]
    require(old,'No old tasks')
    def change(j):
        return [t-s for t,s in zip(scores[j],entry[j],strict=True)]
    changes = [change(j) for j in old]
    new = fmean(change(k))
    gain = fmean(fmean(max(0,x) for x in row) for row in changes)
    loss = fmean(fmean(max(0,-x) for x in row) for row in changes)
    delta = list(map(fmean,changes))
    return dict(new=new,old=fmean(delta),seen=fmean([new,*delta]),lost=loss,
                regained=gain,worst=min(delta))
