"""Check scored generations against frozen Fisher, journal, prompts and decoder, without GPUs."""
import argparse
from functools import lru_cache
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.depth_reuse import ledger, scores
from . import records as a, journal, tracking


GENERATED=('entry','final','trajectory')
MODES=(*GENERATED,'fisher')
SIZES={'ouro-crg':13824,'ouro-trace':8071}
MATCH=('position','task','ids','prompts','decoder','cap','hardware','projection_sha256','rows_sha256',
       'values','score','valid','length','tokens','texts','cluster','trim')


@lru_cache(maxsize=2)
def reference(tag):
    if tag=='ouro-crg':
        rows=scores.existing('fisher')
    else:
        require(tag=='ouro-trace','Wrong dataset')
        raw=ledger.load(ledger.ROOT/'trace/fisher-scores.json.gz')
        scores.verify('trace','fisher',raw)
        rows=raw['scores']['cells']
    return {(r['k'],r['position']):r for r in rows}


@lru_cache(maxsize=2)
def spec(tag):
    panel=scores.panel(tag)
    p=ledger.REPO/f'experiments/loop_correction/report/records/{tag}-64k/vllm.json.gz'
    decoder,=scores.blob(p)['decoders'].values()
    require(digest(decoder)==scores.ID, 'Unexpected decoder implementation')
    return panel,decoder


def driver():
    files=['experiments/depth_reuse/evaluate.py','experiments/depth_reuse/deploy.py',
           'experiments/depth_mix/generate.py','experiments/loop_adam/evaluate.py',
           'experiments/long_training_retention/measure.py','looplora/scoring.py','looplora/crg_scoring.py']
    return digest(dict(qv=digest({n:sha(ledger.REPO/n) for n in files}),
                       ffn=a.version('evaluate','features','collect','train')))


def first_stop(cell):
    return fmean(t==1 and stop==0 for t,stop in zip(cell['tokens'],cell['length'],strict=True))


def check_cell(tag,row,j):
    expected=spec(tag)[0][j-1]
    n=len(expected['cluster'])
    require(row['position']==j and all(row[key]==v for key,v in expected.items())
            and all(len(row[key])==n for key in ('values','tokens','valid','length','trim'))
            and all(0<=x<=100 for key in ('values','trim') for x in row[key])
            and math.isclose(fmean(row['values']),100*row['score'],abs_tol=1e-9,rel_tol=0.)
            and row['elapsed']>0 and row['peak']>0
            and all(scores.valid_hash(row[l]) for l in ('model','projection_sha256','rows_sha256','texts','sha256')),
            'Bad evaluation scores or task panel')
    require(all(0<t<=row['cap'] and flag in (0,1) and (not flag or t==row['cap'])
                for t,flag in zip(row['tokens'],row['length'],strict=True)), 'Changed stopping conditions')
    if tag=='ouro-crg':
        require(set(row['pass'])<={0,1} and row['values']==[100*t for t in row['pass']]==row['trim']
                and all(0<=x<=v<=1 for x,v in zip(row['pass'],row['valid'],strict=True)), 'Wrong pass count')
    else:
        require(set(row['valid'])=={-1}, 'Format flags are undefined for TRACE')


def shape(group,k):
    require(group['stage']==k and set(group['cells'])==set(MODES)
            and all([r['position'] for r in cells]==list(range(1,k+1)) for cells in group['cells'].values()),
            'Incomplete seen-task panel')


def check(tag,k,group):
    shape(group,k)
    complete=journal.check(tag,k)['complete']
    source=complete['config']['source']
    ref=reference(tag)
    require(group['source']==source and group['training']==digest(complete) and group['driver']==driver()
            and source==dict(tag=tag,stage=k-1,model=ref[k-1,1]['model'],projection=ref[k-1,1]['projection_sha256']),
            'Wrong training, entry or driver')
    for mode,rows in group['cells'].items():
        method='ffn-'+mode
        base=dict(tag=tag,budget=256000,depth=4,seed=101,schedule=ledger.SCHEDULE[tag])
        header=dict(base,arm=method,decoder=spec(tag)[1],driver=group['driver'])
        weights=digest([source,complete['weights'],mode])
        info=dict(stage=k,signature=digest(header),weights=weights,training=digest(complete),entry=source)
        for j,row in enumerate(rows,1):
            check_cell(tag,row,j)
            if mode=='fisher':
                require(row==ref[k,j], 'Changed current-stage control')
                continue
            fields=dict(base,k=k,method=method,model=weights,kind='primary',engine='vllm',
                        signature=digest(header),checkpoint=digest(info),projection_sha256=source['projection'])
            require(all(row[key]==value for key,value in fields.items()) and
                    digest(row['item_ids'])==row['ids'] and scores.valid_hash(row['receipt'])
                    and row['calls']>0 and math.isfinite(row['sample']), 'Wrong decoding source')
            if mode=='entry':
                require(row['sample']==0. and all(row[l]==ref[k-1,j][l] for l in MATCH),
                        'Entry changed from archived Fisher')
            else:
                require(row['sample']>0., 'Missing write')
    return group


def location(tag,k):
    return a.path(tag,f'eval/{k}')


def export(tag,k):
    folder=Path(os.environ['TRAJECTORY_ROOT'])/tag
    group=check(tag,k,a.read(folder/'eval'/f'{k}.json'))
    for mode in GENERATED:
        for row in group['cells'][mode]:
            base=folder/'generations'/str(k)/mode
            raw=base/(row['task']+'.jsonl.gz')
            receipt=base/(row['task']+'.json')
            items=[json.loads(x) for x in gzip.decompress(raw.read_bytes()).splitlines()]
            require(sha(raw)==row['sha256'] and sha(receipt)==row['receipt'] and digest(items)==row['rows_sha256']
                    and digest([t['prediction'] for t in items])==row['texts']
                    and [t['id'] for t in items]==row['item_ids']
                    and [len(t['token_ids']) for t in items]==row['tokens']
                    and [int(t['finish_reason']=='length') for t in items]==row['length'], 'Changed generation file')
    ledger.store(location(tag,k),group)


def panel(tag,publish=False):
    if publish:
        for k in a.stages(tag):
            export(tag,k)
    rows=[check(tag,k,ledger.load(location(tag,k))) for k in a.stages(tag)]
    dest=a.path(tag,'eval/log')
    if publish:
        log=a.proof(Path(os.environ['TRAJECTORY_ROOT']),tag,'eval')
        a.verify_log(log,digest(rows),tracking.evaluation(rows))
        ledger.store(dest,log)
    log=ledger.load(dest)
    require(log['name']==f'ffn-trajectory-{tag}-eval','Incorrect scoring log')
    a.verify_log(log,digest(rows),tracking.evaluation(rows))
    for mode in MODES:
        require(sum(len(c['values']) for r in rows for c in r['cells'][mode])==SIZES[tag],
                'Expected the complete repeated development panels')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=a.TAGS)
    p.add_argument('switches',type=int,nargs='*')
    p.add_argument('--export',action='store_true')
    args=p.parse_args()
    tag=args.tag
    if not args.switches:
        groups=panel(tag,args.export)
    else:
        groups=[]
        for k in args.switches:
            require(k in a.stages(tag),'Invalid transition')
            if args.export:
                export(tag,k)
            groups.append(check(tag,k,ledger.load(location(tag,k))))
    for row in groups:
        print(tag,row['stage'],*[round(100*row['cells'][arm][-1]['score'],3) for arm in MODES])
