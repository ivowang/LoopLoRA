"""Rebuild Fisher batches and audit both independent FFN optimizer streams on CPU."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean

from experiments.depth_reuse import ledger,analysis
from experiments.long_training_retention.catalog import digest, require, sha
from . import records as a, tracking

ARMS=('final','trajectory')
TOTALS={'ouro-crg':(14400,230400,4494080),'ouro-trace':(13872,219672,15909097)}


@lru_cache(maxsize=2)
def protocol(tag):
    ref,summaries=ledger.schedule(tag,tag=='ouro-trace')
    sizes=a.read(ledger.REPO/'experiments/mixed-lora-seed11/logs/lengths'/f'{tag}.json')
    return ref,summaries,sizes


@lru_cache(maxsize=16)
def batch_rows(tag,k):
    """Turn each canonical (task,id) pair digest back into the within-task IDs used here."""
    ref,summaries,sizes=protocol(tag)
    start,stop=ledger.END[tag][k-2:k]
    rng=Random(101*1009+k)
    pool=len(sizes[k-1])
    ids=[]
    while len(ids)<sum(item['rows'] for item in ref[start:stop]):
        shuffled=list(range(pool))
        rng.shuffle(shuffled)
        ids.extend(shuffled)
    require(digest(ids[:128])==summaries[k-1]['calibration'], 'Wrong calibration pool')
    offset=0
    rows=[]
    for i,row in enumerate(ref[start:stop],1):
        idx=ids[offset:offset+row['rows']]
        require(row['stage']==k and digest([(k-1,j) for j in idx])==row['batch'],
                'Changed training IDs')
        rows.append(dict(step=i,batch=digest(idx),ids=idx,rows=len(idx),tokens=row['tokens'],micro=row['micro']))
        offset+=len(idx)
    return rows


def event(actual,ref):
    scores=actual['scores']
    require(all(actual[key]==ref[key] for key in ('step','batch','rows','tokens')) and set(scores)==set(ARMS),
            'Training order or target count changed')
    for arm,v in scores.items():
        require(set(v)=={'micro','ce','norm','motion','peak_cost','avg_cost','projected','min_scale'}
                and all(math.isfinite(x) and x>=0 for x in v.values()) and v['micro']==ref['micro']
                and 0<v['min_scale']<=1 and v['avg_cost']<=v['peak_cost']+1e-7 and v['peak_cost']<=.10001
                and v['projected']<=1 and abs(24*v['projected']-round(24*v['projected']))<1e-5
                and (v['projected']>0)==(v['min_scale']<1.), f'Invalid {arm} training statistics')
    if ref['step']==1:
        require(scores['trajectory']['ce']==scores['final']['ce'] and
                all(s['norm']>0 and s['motion']>0 for s in scores.values()), 'Initial equality failed')


def journal_hash(events):
    h=hashlib.sha256()
    for r in events:
        h.update((json.dumps(r,sort_keys=True,allow_nan=False)+'\n').encode())
    return h.hexdigest()


def location(tag,k):
    return a.path(tag,f'train/{k}')


@lru_cache(maxsize=2)
def probes(tag):
    return a.check(tag,'probe')['rows']


def check(tag,k,obj=None):
    obj=ledger.load(location(tag,k)) if obj is None else obj
    record=obj['complete']
    cfg=record['config']
    rows=obj['events']
    ref=batch_rows(tag,k)
    source=probes(tag)[k-2]
    expected=dict(source=source['source'],stage=k,selection=source['selection'],schedule=ledger.SCHEDULE[tag],
                  nominal_rows=256000,seed=101,lr=.001,batch_ids=digest([b['ids'] for b in ref]),steps=len(ref),
                  version=a.version('train','features','collect'),task=ledger.TASKS[tag][k-1],
                  parameters=196608,depth=4,clip=1.,cap=.1,torch='2.14.0+cu130')
    require(cfg==expected and len(rows)==len(ref) and record['events']==journal_hash(rows)
            and record['parity']==source['parity'] and record['seconds']>0 and record['peak_mib']>0
            and len(record['weights'])==64 and obj['log']['name']==f'ffn-trajectory-{tag}-train-k{k}',
            f'Incorrect completed checkpoint for {tag} {k}')
    for actual,canonical in zip(rows,ref,strict=True):
        event(actual,canonical)
    a.verify_log(obj['log'],digest(cfg),tracking.train_stream(rows,len(ref)))
    return obj


def export(tag,k):
    base=Path(os.environ['TRAJECTORY_ROOT'])
    d=base/tag/'train'/str(k)
    meta=a.read(d/'complete.json')
    require(meta['weights']==sha(d/'branches.pt') and meta['events']==sha(d/'events.jsonl'),
            'Incomplete export')
    rows=[json.loads(line) for line in (d/'events.jsonl').read_text().splitlines()]
    obj=dict(complete=meta,events=rows,log=a.proof(base,tag,'train',k))
    check(tag,k,obj)
    ledger.store(location(tag,k),obj)


def summarize(obj):
    record=obj['complete']
    cfg=record['config']
    raw=obj['events']
    for arm in ARMS:
        seq=[dict(tokens=row['tokens'],**row['scores'][arm]) for row in raw]
        bins=analysis.loss_curve(seq)
        def weighted(values):
            return math.fsum(row['ce']*row['tokens'] for row in values)/sum(r['tokens'] for r in values)
        yield dict(tag=cfg['source']['tag'],stage=cfg['stage'],task=cfg['task'],arm=arm,
                   steps=len(raw),examples=sum(r['rows'] for r in raw),targets=sum(r['tokens'] for r in raw),
                   micro=sum(r['micro'] for r in seq),pair_seconds=record['seconds'],pair_peak_mib=record['peak_mib'],
                   ce=weighted(seq),last100=weighted(seq[-100:]),first_step=seq[0]['ce'],
                   clipping=fmean(r['norm']>1 for r in seq),projected=fmean(r['projected'] for r in seq),
                   min_scale=min(r['min_scale'] for r in seq),mean_motion=fmean(r['motion'] for r in seq),
                   avg_cost=seq[-1]['avg_cost'],peak_cost=seq[-1]['peak_cost'],
                   **{f"ce{b['decile']}":b['ce'] for b in bins})


def all_runs(tag):
    results=[]
    for k in a.stages(tag):
        results.extend(summarize(check(tag,k)))
    for arm in ARMS:
        require(tuple(sum(r[key] for r in results if r['arm']==arm) for key in ('steps','examples','targets'))
                ==TOTALS[tag], 'Incomplete training budget')
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=a.TAGS)
    p.add_argument('switches',type=int,nargs='*')
    p.add_argument('--export',action='store_true')
    args=p.parse_args()
    for k in args.switches or a.stages(args.tag):
        require(k in a.stages(args.tag), 'Invalid switch')
        if args.export:
            export(args.tag,k)
        results=list(summarize(check(args.tag,k)))
        print(args.tag,k,results[0]['steps'],*[round(r['last100'],4) for r in results],flush=True)
