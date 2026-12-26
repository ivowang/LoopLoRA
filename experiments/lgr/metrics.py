"""Paired prompt metrics. All arrays are [training stage, task, dev item]."""
from functools import lru_cache
import hashlib
import json

import numpy as np

DRAWS = 10000
SEED = 101
FIRST = np.arange(10)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def validate(archives, size=256):
    """Join by stage and task, requiring exact tokenized prompts, panels and anchors."""
    index, task_fields, anchors = {}, {}, {}
    for item in archives:
        method,scope,arm = (item[k] for k in ('method','scope','arm'))
        require(scope in ('control','stream','fork') and method not in index and
                method==(arm if scope=='control' else f'{scope}-{arm}'), "Repeated or invalid method")
        require(item['tag']=='ouro-crg' and len(set(item['tasks']))==len(item['tasks'])==10
                and all(item[k]==archives[0][k] for k in ('tasks','n','stream_budget','paired_order','decoder')),
                "Unpaired streams or decoding")
        require((item['schedule']==item['paired_order'])==(method!='mixed'), "Mixed and serial batches conflated")
        if 'training' in item:
            log = item['training'].get('configuration',item['training'])
            require(log.get('schedule',item['schedule'])==item['schedule'], "Training schedule changed")
        ks = [8,9] if scope=='fork' else ([10] if method=='mixed' else range(1,11))
        required = {(k,j) for k in ks for j in range(1,11)}
        require(len(item['cells'])==len(required)==len({(x['k'],x['position']) for x in item['cells']})
                and required=={(x['k'],x['position']) for x in item['cells']}, "Incomplete stage matrix")
        x = np.full((10,10,size),np.nan)
        index[method] = x
        stages = {}
        for c in item['cells']:
            k,j = c['k'],c['position']
            pair = tuple(c[key] for key in ('task','ids','cap','prompts','hardware'))
            weights = c['projection_sha256'],c['model']
            require(c['task']==item['tasks'][j-1] and c['decoder']==digest(item['decoder'])
                    and stages.setdefault(k,weights)==weights and task_fields.setdefault(j,pair)==pair,
                    "Unmatched cell or projection")
            # Stage 8 is shared with InfLoRA. All candidate streams share a plain first task.
            if ((scope=='fork' or method=='inflora') and k==8) or (scope=='stream' and k==1):
                key = c['projection_sha256'],c['rows_sha256'],digest(c['pass'])
                require(anchors.setdefault((k,j),key)==key, "Different prefix weights or answers")
            values = c['pass']
            require(len(values)==size and set(values)<={0,1} and sum(values)==c['score']*size, "Wrong item counts")
            require(all(len(c[key])==size and set(c[key])<={0,1} for key in ('length','valid'))
                    and len(c['tokens'])==size and all(isinstance(t,int) and 0<t<=c['cap']
                    and (t==c['cap'] or not capped) and ok<=v
                    for t,capped,ok,v in zip(c['tokens'],c['length'],values,c['valid'],strict=True)),
                    "Wrong generation counts or stop reasons")
            x[k-1,j-1] = values
    return index


def flips(before,after):
    return dict(lost=int(((before==1)&(after==0)).sum()),won=int(((before==0)&(after==1)).sum()))


def parts(x, scope):
    if scope=='fork':
        require(np.isfinite(x[7:9]).all(), "Missing switch")
        return dict(new=x[8,8:9],old=x[8,:8],seen=x[8,:9],gain=x[8,8:9]-x[7,8:9],
                    old_delta=x[8,:8]-x[7,:8])
    require(scope=='stream' and np.isfinite(x).all(), "Missing full task stream")
    a = x[FIRST,FIRST]
    return dict(A=a,P=x[-1],gain=a[1:]-x[FIRST[:-1],FIRST[1:]],F=a[:-1]-x[-1,:-1])


def switch(x):
    return dict(**{k:100*float(z.mean()) for k,z in parts(x,'fork').items()},
                **flips(x[7,:8],x[8,:8]))


def stream(x):
    return dict(**{k:100*float(z.mean()) for k,z in parts(x,'stream').items()},
                **flips(x[FIRST[:-1],FIRST[:-1]],x[9,:9]))


@lru_cache(maxsize=2)
def weights(size):
    """Task-stratified multinomial counts. All comparisons reuse these draws."""
    rng = np.random.default_rng(SEED)
    table = np.empty((10,DRAWS,size),dtype=np.float32)
    offsets = size*np.arange(DRAWS,dtype=np.int32)[:,None]
    for counts in table:
        choices = rng.integers(size,size=(DRAWS,size),dtype=np.int32)
        counts[:] = np.bincount((choices+offsets).ravel(),minlength=size*DRAWS).reshape(DRAWS,size)
    return table


def interval(arr, start=0):
    """Mean paired difference and percentile interval in percentage points."""
    k,size = arr.shape
    require(0<=start and 1<=k<=10-start and np.isfinite(arr).all(), "Invalid comparison")
    boot = np.einsum('kbi,ki->b',weights(size)[start:start+k],arr.astype(np.float32),optimize=False)
    lo,hi = np.quantile(boot.astype(float)*(100./(size*k)),[.025,.975])
    return 100*float(arr.mean()),float(lo),float(hi)


def effects(panels,scope):
    """Plan-defined contrasts. Only compare mixed at the full training endpoint."""
    contrasts = [('loop',b) for b in ('tied','sample','loop-sep','plain','replay','inflora')]
    contrasts += [('loop-sep','tied-sep'), ('tied','tied-sep'), ('sample','tied')]
    if scope=='stream':
        contrasts += [('loop',b) for b in ('serial','fisher','mixed')]
    work = {}
    for name,x in panels.items():
        if name.startswith(scope+'-'):
            work[name[len(scope)+1:]] = parts(x,scope)
        elif name=='inflora' or scope=='stream' and name in ('serial','fisher'):
            work[name] = parts(x,scope)
        elif name=='mixed' and scope=='stream':
            work[name] = dict(P=x[-1])
    out = {}
    first = dict(new=8,gain=8) if scope=='fork' else dict(gain=1)
    for a,b in contrasts:
        if a in work and b in work:
            out[f"{a} - {b}"] = {k:interval(work[a][k]-work[b][k],first.get(k,0)) for k in work[b]}
    if {'loop','tied','loop-sep','tied-sep'} <= work.keys():
        out['interaction'] = {k:interval(work['loop'][k]-work['tied'][k]
                                        -work['loop-sep'][k]+work['tied-sep'][k],first.get(k,0)) for k in work['loop']}
    return out
