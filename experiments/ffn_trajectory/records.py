"""Audit and publish compact FFN probes without private prompts, weights or login data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import os

from experiments.depth_reuse import ledger
from experiments.long_training_retention.catalog import digest, require, sha
from .metrics import ARMS, trials
from . import tracking

HERE = Path(__file__).resolve().parent
OUT = HERE/'records'
REPORT = HERE/'report'
TAGS = tuple(ledger.TASKS)
RATES = (.001,.003,.01,.03,.10,-.01)
FINE = (.00003,.0001,.0003,.0006,-.0003)


def stages(tag):
    return range(2,len(ledger.TASKS[tag])+1)


def read(p):
    return json.loads(p.read_bytes())


def version(*modules):
    return digest({name:sha(HERE/f'{name}.py') for name in ('runtime','core',*modules)})


def path(tag,kind):
    require(tag in TAGS, 'Unknown cohort')
    return OUT/tag.removeprefix('ouro-')/f'{kind}.json.gz'


def proof(root,tag,mode,k=None):
    name = f'ffn-trajectory-{tag}-{mode}'+('' if k is None else f'-k{k}')
    p = read(root/'swanlab'/name/'verified.json')
    require(p['name']==name, 'Wrong receipt')
    return p


def verify_log(p,signature,stream):
    require(set(p)=={'name','project','run_id','signature','events','state','metrics','scalars','data'}
            and p['project']=='loora' and p['state']=='FINISHED' and p['signature']==signature
            and p['run_id']=='looplora_'+hashlib.sha256(signature.encode()).hexdigest()[:20]
            and p['events']==len(stream) and p['scalars']==sum(map(len,stream.values()))
            and p['metrics']==len({key for m in stream.values() for key in m})
            and p['data']==digest(stream),'SwanLab series do not match the records')


def grid(row,rates=RATES,arms=ARMS):
    got = row['trials']
    require(0<row['rows']<=row['tokens']<=row['input'] and math.isfinite(row['base']) and row['base']>=0
            and len(got)==len(arms)*len(rates)
            and {(t['arm'],t['rho']) for t in got}=={(a,x) for a in arms for x in rates}
            and all(math.isfinite(t[l]) and t[l]>=(-1e-5 if l=='kl' else 0.)
                    for t in got for l in ('kl','ce','response')), 'Incomplete probe grid')


def companion(child,parent):
    require(child['parent']==digest(parent) and all(child[l]==parent[l] for l in ('stage','selection','source'))
            and len(child['tasks'])==len(parent['tasks'])==parent['stage'], 'Changed fine grid inputs')
    meta=lambda row:{k:v for k,v in row.items() if k!='trials'}
    for a,b in zip(child['tasks'],parent['tasks'],strict=True):
        grid(a,FINE)
        require(meta(a)==meta(b), 'Unpaired held-out examples or changed entry CE')


def overlap(xs,ys):
    common=0
    for a,b in zip(xs,ys,strict=True):
        require(len(set(a))==len(a)==len(set(b))==len(b)==4 and min(a+b)>=0 and max(a+b)<5632,
                'Not four distinct channels per layer')
        common+=len(set(a)&set(b))
    return common/(4*len(xs))


def export(tag,kind):
    """Read original CPU receipts. No inference, data files or GPU access."""
    from .runtime import base_rows
    from . import collect, core
    import torch
    root=Path(os.environ['TRAJECTORY_ROOT'])
    src=root/tag
    rows=[read(src/kind/f'{k}.json') for k in stages(tag)]
    obj=dict(tag=tag,kind=kind,rows=rows,log=proof(root,tag,kind))
    if kind=='probe':
        obj.update(history=[],choices=[],metadata=[])
        checkpoints={c['k']:c for c in base_rows(tag)}
        for k in stages(tag):
            _,history=collect.read(src/'history',str(k-1))
            point=checkpoints[k-1]
            require(history['source']==dict(tag=tag,stage=k-1,model=point['model'],
                                           projection=point['projection_sha256']), 'Wrong Fisher starting point')
            obj['history'].append(history)
            data,meta=collect.read(src/'selection',str(k))
            obj['metadata'].append(meta)
            item=dict(scale=data['scale'].tolist())
            for a,ch in data['choices'].items():
                e=core.energy(ch['step'],ch['cost'])
                require(torch.allclose(e,torch.ones_like(e),atol=2e-6,rtol=0.), 'Non-unit local direction')
                item[a]={key:t.tolist() for key,t in ch.items() if key!='step'}
                item[a]['norm']=e.tolist()
            obj['choices'].append(item)
    check(tag,kind,obj)
    ledger.store(path(tag,kind),obj)


def check(tag,kind,obj=None):
    obj=ledger.load(path(tag,kind)) if obj is None else obj
    require(obj['tag']==tag and obj['kind']==kind and kind in ('probe','local'), 'Wrong experiment')
    rows=obj['rows']
    require([r['stage'] for r in rows]==list(stages(tag)), 'Missing switches')
    if kind=='local':
        parents=check(tag,'probe')['rows']
        for row,ref in zip(rows,parents,strict=True):
            require(row['version']==version('local','probe','features','collect'), 'Changed supplemental code')
            companion(row,ref)
    else:
        locked=[]
        old={}
        for k,h,m,s,r in zip(stages(tag),obj['history'],obj['metadata'],obj['choices'],rows,strict=True):
            locked.append(digest(h))
            require(h['source']==m['source']==r['source'] and h['source']['tag']==tag
                    and h['source']['stage']==k-1 and m['stage']==len(r['tasks'])==k
                    and h['version']==m['version']==version('collect')
                    and h['train']['rows']==128 and m['a']['rows']==m['b']['rows']==64
                    and m['history']==locked and digest(m)==r['selection'] and r['parity']['exact']
                    and r['version']==version('probe','features','collect'), 'Wrong chronology or readout code')
            for j,t in enumerate(r['tasks'],1):
                grid(t)
                require(t['position']==j, 'Missing task')
                if j==k:
                    require(m['held_rows']==t['rows'] and m['held']==t['ids'], 'Wrong new probe')
                else:
                    record=(t['ids'],t['rows'],t['input'],t['tokens'])
                    require(t['rows']==16 and old.setdefault(j,record)==record, 'Wrong old probes')
            require(len(s['scale'])==24 and min(s['scale'])>0 and set(s)=={'scale',*ARMS}
                    and s['trajectory']['idx']==s['matched']['idx'], 'Broken channel control')
            for arm in ARMS:
                branch=s[arm]
                require(all(len(v)==24 for v in branch.values()) and overlap(branch['idx'],branch['idx'])==1
                        and all(abs(w-1)<2e-6 for w in branch['norm'])
                        and min(min(v) for v in branch['cost'])>0, 'Changed selection')
    verify_log(obj['log'],digest(rows),tracking.probe_stream(rows))
    return obj


def sweep(tag,extra=False):
    """Yield each paired transition once. Optional extension appends to the frozen grid."""
    locked=check(tag,'probe')
    local=check(tag,'local') if extra else None
    for i,group in enumerate(locked['rows']):
        rows=list(trials(group['tasks']))
        if extra:
            rows.extend(trials(local['rows'][i]['tasks']))
        yield group,locked['choices'][i],rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=('probe','local'))
    p.add_argument('--export',action='store_true')
    a=p.parse_args()
    for tag in TAGS:
        if a.export:
            export(tag,a.kind)
        obj=check(tag,a.kind)
        print(tag,a.kind,len(obj['rows']),obj['log']['scalars'],sha(path(tag,a.kind)))
