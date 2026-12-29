"""Fixed-task macro means, gross item changes and paired prompt-cluster intervals."""
from statistics import fmean
import math

import numpy as np

from experiments.long_training_retention.catalog import require

SEED = 101
DRAWS = 10000
PAIRED = {'task','ids','cluster','prompts','decoder','k','position'}


def loss_curve(events):
    """Token-weighted pre-update CE in ten disjoint windows of the local optimizer clock."""
    n = len(events)
    require(n>=10 and all(r['tokens']>0 and math.isfinite(r['ce']) and r['ce']>=0 for r in events),
            'Missing or invalid training losses')
    bins = []
    for i in range(10):
        lo,hi = n*i//10,n*(i+1)//10
        block = events[lo:hi]
        tokens = sum(r['tokens'] for r in block)
        bins.append(dict(decile=i+1,start=lo+1,end=hi,tokens=tokens,
                         ce=math.fsum(r['ce']*r['tokens'] for r in block)/tokens))
    return bins


def indexed(cells, *, diagnostic=False):
    require(diagnostic or all(r.get('method') not in ('current-off','orthogonal-off','last-call-off') for r in cells),
            'The rolling intervention never defines a retention trajectory')
    n = max(r['position'] for r in cells)
    stages = [n] if len(cells)==n else list(range(1,n+1))
    require(n>1 and [(r['k'],r['position']) for r in cells]==[(k,j) for k in stages for j in range(1,n+1)],
            'Expected a whole square matrix or just the last row')
    records = {(r['k'],r['position']):r for r in cells}
    for k,j in records:
        r = records[k,j]
        ref = records[n,j]
        require(all(r[h]==ref[h] for h in PAIRED-{'k'}) and len(r['values'])==len(ref['values'])
                and math.isclose(fmean(r['values']),100*r['score'],rel_tol=0.,abs_tol=1.e-9),
                'Unpaired observations within stream')
    return records,n,len(stages)==n


def mixed_gap(cells,mixed):
    """Attribute the gap to mixed training without treating its endpoint as a diagonal."""
    grid,n,serial = indexed(cells)
    ref,t,full = indexed(mixed)
    require(n==t and serial and not full,'Need a full stream and the matching mixed endpoint')
    rows = []
    for j in range(1,n+1):
        end = grid[n,j]
        require(all(ref[n,j][k]==end[k] for k in PAIRED) and len(ref[n,j]['values'])==len(end['values']),
                'Mixed endpoint and stream use different panels')
        m,a,p = (fmean(item['values']) for item in (ref[n,j],grid[j,j],end))
        rows.append(dict(position=j,task=end['task'],M=m,A=a,P=p,initial=m-a,net=a-p,total=m-p))
    avg = {k:fmean(r[k] for r in rows) for k in ('M','A','P','initial','net','total')}
    require(abs(avg['initial']+avg['net']-avg['total'])<1.e-9,'Mixed gap does not add up')
    lower = sorted((r for r in rows if r['net']>0.),key=lambda r:-r['net'])
    fraction = sum(r['net'] for r in lower[:2])/sum(r['net'] for r in lower) if lower else None
    return dict(avg,tasks=rows,down=[r['task'] for r in lower[:2]],fraction=fraction)


def analyze(cells):
    grid,n,serial = indexed(cells)
    scores = {key:fmean(row['values']) for key,row in grid.items()}
    tasks = []
    for j in range(1,n+1):
        end = grid[n,j]
        p = scores[n,j]
        record = dict(position=j,task=end['task'],rows=len(end['values']),P=p,A=None,gap=None,
                      before=None,learn=None,loss=None,gain=None,cap=100*fmean(end['length']),
                      trimmed=fmean(end['trim']),avg_tokens=fmean(end['tokens']),
                      valid=None if end['valid'][0]==-1 else 100*fmean(end['valid']))
        if serial:
            initial = grid[j,j]
            a = scores[j,j]
            diff = np.subtract(initial['values'],end['values'],dtype=np.float64)
            record.update(A=a,gap=a-p,loss=float(np.maximum(diff,0.).mean()),gain=float(np.maximum(-diff,0.).mean()),
                          down=int((diff>0).sum()),up=int((diff<0).sum()),same=int((diff==0).sum()))
            if j>1:
                base = scores[j-1,j]
                record.update(before=base,learn=a-base)
        tasks.append(record)
    p = fmean(r['P'] for r in tasks)
    out = dict(A=None,P=p,gap=None,F=None,learn=None,pre=None,loss=None,gain=None,
               trimmed=fmean(r['trimmed'] for r in tasks),tasks=tasks,paths=[])
    if not serial:
        return out
    paths = []
    for k in range(1,n+1):
        old = list(range(1,k))
        movement = [scores[k,j]-scores[k-1,j] for j in old]
        paths.append(dict(stage=k,task=grid[k,k]['task'],new=scores[k,k],
                          seen=fmean(scores[k,i] for i in range(1,k+1)),
                          old_change=fmean(movement) if old else None,
                          old_shifts=movement,learn=tasks[k-1]['learn']))
    a,loss,gain = (fmean(r[field] for r in tasks) for field in ('A','loss','gain'))
    require(abs((a-p)-(loss-gain))<1.e-9,'Signed and gross changes disagree')
    f = fmean(r['gap'] for r in tasks[:-1])
    require(abs(p-a+(n-1)*f/n)<1.e-9,'Old-task denominator mismatch')
    return dict(out,A=a,gap=a-p,F=f,pre=fmean(r['before'] for r in tasks[1:]),
                learn=fmean(r['learn'] for r in tasks[1:]),loss=loss,gain=gain,paths=paths)


def cluster_means(values,groups,rng,draws):
    """Resample entire prompt clusters within one task. Average over resampled *rows*."""
    n,d = values.shape
    require(len(groups)==n and n>0 and draws>0,'Empty or misaligned paired panel')
    _,idx = np.unique(groups,return_inverse=True)
    sizes = np.bincount(idx)
    count = len(sizes)
    sums = np.zeros((count,d))
    np.add.at(sums,idx,values)
    samples = np.empty((draws,d))
    for start in range(0,draws,512):
        chosen = rng.integers(0,count,size=(min(draws-start,512),count))
        samples[start:start+len(chosen)] = sums[chosen].sum(1)/sizes[chosen].sum(1,keepdims=True)
    return samples


def compare(left,right,draws=DRAWS):
    """Signed left-minus-right contrasts. Positive retention = smaller all-task net drop."""
    a,n,serial = indexed(left)
    b,m,other = indexed(right)
    require(n==m and serial and other and all(a[key][k]==b[key][k] for k in PAIRED for key in a),
            'Comparison requires corresponding stages, subjects and decoder')
    ds = []
    bootstrap = np.zeros((draws,3)) if draws else None
    for j in range(1,n+1):
        def gap(i):
            return np.subtract(a[i,j]['values'],b[i,j]['values'],dtype=np.float64)
        da,dp = gap(j),gap(n)
        pre = gap(j-1) if j>1 else da
        differences = np.column_stack([da,dp,da-pre])
        ds.append(dict(task=a[j,j]['task'],A=float(da.mean()),P=float(dp.mean()),
                       retention=float((dp-da).mean()),learn=float((da-pre).mean()) if j>1 else None))
        if draws:
            rng = np.random.default_rng(1009*SEED+j)
            bootstrap += cluster_means(differences,a[j,j]['cluster'],rng,draws)
    largest = max(range(n),key=lambda k: ds[k]['P'])
    loo = [fmean(row['P'] for j,row in enumerate(ds) if j!=i) for i in range(n)]
    ci = {}
    if draws:
        def interval(z):
            return tuple(float(v) for v in np.quantile(z,[.025,.975]))
        ci = dict(A=interval(bootstrap[:,0]/n),P=interval(bootstrap[:,1]/n),
                  retention=interval((bootstrap[:,1]-bootstrap[:,0])/n),
                  learn=interval(bootstrap[:,2]/(n-1)))
    return dict(A=fmean(d['A'] for d in ds),P=fmean(d['P'] for d in ds),
                retention=fmean(d['retention'] for d in ds),learn=fmean(d['learn'] for d in ds[1:]),
                ci=ci,tasks=ds,largest=ds[largest]['task'],without_best=loo[largest],without_worst=max(loo),
                wins=sum(r['P']>1.e-12 for r in ds),losses=sum(r['P']< -1.e-12 for r in ds))


def intervention(parent,trial,mode):
    base,n,serial = indexed(parent)
    variant,m,full = indexed(trial,diagnostic=True)
    require(mode in ('current-off','bounded') and n==m and serial and full
            and all(variant[key].get('method')==mode for key in variant)
            and all(base[key][v]==variant[key][v] for v in PAIRED for key in variant),
            'Invalid diagnostic comparison')
    effect = 1. if mode=='bounded' else -1.
    out = []
    for k in range(2,n+1):
        vals = [effect*100*(variant[k,j]['score']-base[k,j]['score']) for j in range(1,k+1)]
        out.append(dict(stage=k,task=base[k,k]['task'],new=vals[-1],old=fmean(vals[:-1]),
                        seen=fmean(vals),by_position=vals))
    return out


def partition(parent,off):
    """Account for each actual score transition using a matched within-stage ablation."""
    effects=intervention(parent,off,'current-off')
    base,n,_=indexed(parent)
    disabled,_,_=indexed(off,diagnostic=True)
    moves = []
    for step in effects:
        k=step['stage']
        for j,delta in enumerate(step['by_position'],1):
            prev,partial,full = (np.asarray(cell['values'],dtype=float)
                                 for cell in (base[k-1,j],disabled[k,j],base[k,j]))
            remain = float((partial-prev).mean())
            change = float((full-prev).mean())
            require(math.isclose(change,remain+delta,abs_tol=1.e-8),'Unmatched split by task')
            moves.append(dict(stage=k,current=step['task'],position=j,task=base[k,j]['task'],old=j<k,
                              before=float(prev.mean()),disabled=float(partial.mean()),after=float(full.mean()),
                              on_delta=delta,remaining=remain,change=change,
                              lower=int((full<partial).sum()),higher=int((full>partial).sum()),rows=len(full)))
    totals = []
    for j in range(1,n+1):
        old = [x for x in moves if x['position']==j and x['old']]
        delta,remain = [math.fsum(x[k] for x in old) for k in ('on_delta','remaining')]
        change = 100*(base[n,j]['score']-base[j,j]['score'])
        require(len(old)==n-j and math.isclose(delta+remain,change,abs_tol=1.e-8),
                'Intervention sum does not recover P minus A')
        totals.append(dict(position=j,task=base[j,j]['task'],on_delta=delta,remaining=remain,change=change))
    return moves,totals


def binary_counts(moves):
    """Recover CRG counts and require the paired wins and losses to explain every change."""
    require([(x['stage'],x['position']) for x in moves]==[(i,j) for i in range(2,11) for j in range(1,i+1)],
            'Missing CRG switch or task')
    rows=[]
    for k in range(2,11):
        group=[x for x in moves if x['stage']==k]
        old,new=group[:-1],group[-1]
        def count(item,which):
            n=item[which]*item['rows']/100.
            require(item['rows']==256 and 0<=n<=256 and math.isclose(round(n),n,abs_tol=1.e-8),
                    'Requires binary pass rates on the fixed CRG panel')
            return round(n)
        for x in group:
            require(count(x,'after')-count(x,'disabled')==x['higher']-x['lower'],'Unmatched CRG counts')
        chosen=min(old,key=lambda x:x['on_delta'])
        lost=sum(x['lower'] for x in old)
        recovered=sum(x['higher'] for x in old)
        delta=new['higher']-new['lower']
        rows.append(dict(stage=k,task=new['task'],new_off=count(new,'disabled'),new_on=count(new,'after'),
                         new=delta,lost=lost,recovered=recovered,old=recovered-lost,net=recovered-lost+delta,
                         largest=chosen['task'],old_off=count(chosen,'disabled'),old_on=count(chosen,'after')))
    return rows
