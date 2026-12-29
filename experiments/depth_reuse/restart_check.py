"""Re-evaluate TRACE stages 7 and 8 together and audit the change of vLLM process."""
import argparse
import gzip
import json
from math import fsum, isfinite
import os
from pathlib import Path

from . import ledger as l, scores as s

ARMS = ('orthogonal', 'last-call')
STABLE = ('k', 'position', 'task', 'method', 'tag', 'seed', 'schedule', 'budget', 'depth',
          'kind', 'hardware', 'engine', 'cap', 'decoder', 'model', 'checkpoint', 'signature',
          'projection_sha256', 'prompts', 'item_ids', 'ids', 'cluster', 'texts', 'rows_sha256', 'tokens',
          'length', 'values', 'valid', 'trim', 'score', 'rows')


def observations(row):
    return l.digest({key:row[key] for key in STABLE})


def evidence(primary, replay, original_devices, repeat_devices):
    l.require(len(primary)==len(replay)==len(original_devices)==len(repeat_devices)==16,
              'Need both complete evaluations of the last two stages')
    return dict(source=l.sha(__file__), cells=[
        dict(primary=x['receipt'], replay=y['receipt'], observations=observations(y),
             split_device=d, repeat_device=e, seconds=y['elapsed'],
             calls=y['calls'], peak=y['peak'], sha256=y['sha256'])
        for x,y,d,e in zip(primary,replay,original_devices,repeat_devices,strict=True)])


def verify(arm, primary, proof):
    rows = [r for r in primary if r['k'] in (7,8)]
    checkpoints = [(k,j,task) for k in (7,8) for j,task in enumerate(l.TASKS['ouro-trace'],1)]
    cells = proof['cells']
    l.require(arm in ARMS and proof['source']==l.sha(__file__) and len(cells)==16
              and [(r['k'],r['position'],r['task']) for r in rows]==checkpoints, 'Wrong repeat coverage')
    for orig, rec in zip(rows,cells,strict=True):
        l.require(orig['method']==arm and orig['receipt']==rec['primary']!=rec['replay']
                  and all(s.valid_hash(rec[k]) for k in ('primary','replay','split_device','repeat_device'))
                  and isfinite(rec['seconds']) and rec['seconds']>0
                  and observations(orig)==rec['observations'], 'Stage replay changed a task or reused an output')
    devices = [{r['split_device'] for r in group} for group in (cells[:8],cells[8:])]
    repeat = {r['repeat_device'] for r in cells}
    l.require(all(len(v)==1 for v in [*devices,repeat]) and len(set.union(*devices,repeat))==3
              and len({r[k] for r in cells for k in ('primary','replay')})==32, 'Expected two original devices and one independent repeat')
    return [dict(arm=arm,stage=k,cells=8,rows=sum(r['rows'] for r in rows if r['k']==k),
                 repeat_seconds=fsum(r['seconds'] for r,src in zip(cells,rows,strict=True) if src['k']==k))
            for k in (7,8)]


def seal(record):
    l.require(not record['complete'] and [r['stage'] for r in record['stages']]==[7,8]
              and len(record['cells'])==16 and 'receipt' not in record, 'Wrong isolated evaluation coverage')
    return dict(arm=record['arm'], source=l.sha(__file__), receipt=l.digest(record))


def bound(arm, scores, proof):
    """The repeat digest is reproducible without duplicating matching arrays."""
    result=verify(arm,scores['cells'],proof)
    selected=[r for r in scores['cells'] if r['k'] in (7,8)]
    cells=[dict(src, receipt=r['replay'], sha256=r['sha256'], elapsed=r['seconds'],
                peak=r['peak'], calls=r['calls']) for src,r in zip(selected,proof['cells'],strict=True)]
    record={k:v for k,v in scores.items() if k!='receipt'}
    record.update(cells=cells, complete=False, stages=scores['stages'][-2:])
    l.require(proof.get('completion')==seal(record),'Cannot reconstruct the repeat receipt')
    return result


def prepare(source, target):
    """Link only immutable checkpoint inputs. Never link any decoded output."""
    tip = l.read(source/'tip.json')
    l.require(tip['g']==l.STEPS['ouro-trace']==l.read(source/'complete.json')['g']
              and tip['signature']==l.digest(l.read(source/'manifest.json')), 'Not a complete training run')
    paths = ['tip.json','manifest.json','stage-7.pt','stage-7.json','stage-8.pt','stage-8.json']
    for k in (7,8):
        meta = l.read(source/f'stage-{k}.json')
        l.require(meta['stage']==k and meta['weights']==l.sha(source/f'stage-{k}.pt')
                  and meta['signature']==tip['signature'], 'Wrong source weights')
    target.mkdir(parents=True,exist_ok=False)
    for name in paths:
        (target/name).symlink_to((source/name).resolve(strict=True))


def repeat(arm, source, target):
    """Run the same unforked driver once, using no existing evaluation directory."""
    from unittest.mock import patch
    from . import evaluate
    prepare(source,target)
    with patch.dict(os.environ,DEPTH_REUSE_ROOT=str(target.parents[2])):
        evaluate.run('ouro-trace',arm,stages=[7,8])
    body=s.blob(target/'records.json.gz')
    receipt=body.pop('receipt')
    completion=seal(body)
    l.require(receipt==completion['receipt'], 'Wrong fresh decode digest')
    l.store(target/'repeat.json.gz',completion)
    print('Fresh stages',arm,receipt,flush=True)


def read(folder, *, full):
    data=s.blob(folder/'records.json.gz')
    receipt=data.pop('receipt')
    l.require(receipt==l.digest(data) and data['complete'] is full
              and [v['stage'] for v in data['stages']]==(list(range(1,9)) if full else [7,8]),
              'Changed decode record or wrong stage selection')
    rows = [r for r in data['cells'] if r['k'] in (7,8)]
    stages={r['stage']:r for r in data['stages']}
    l.require(len(data['cells'])==(64 if full else 16) and len(rows)==16,'Unexpected extra cells')
    devices = []
    for row in rows:
        path=folder/'eval'/f"stage-{row['k']}"/row['task']
        meta=l.read(path.with_suffix('.json'))
        with gzip.open(path.with_suffix('.jsonl.gz'),'rt') as f:
            items=[json.loads(line) for line in f]
        l.require(len(items)==row['rows'] and l.digest(items)==row['rows_sha256']==meta['rows_sha256'],
                  'Unmatched token or stop-reason record')
        stage=stages[row['k']]
        l.require(meta['driver']==data['driver'] and row['checkpoint']==l.digest(stage)
                  and row['model']==stage['weights'] and row['signature']==stage['signature']
                  and all(row[k]==v for k,v in meta['source'].items()),'Changed decoder or stage')
        l.require(l.sha(path.with_suffix('.json'))==row['receipt'] and meta['gpu']
                  and l.sha(path.with_suffix('.jsonl.gz'))==row['sha256']==meta['sha256']
                  and all(meta[k]==row[k] for k in ('texts','score','elapsed','projection_sha256')),
                  'Unmatched decode files')
        devices.append(l.digest(meta['gpu']))
    return rows,devices,{k:v for k,v in data.items() if k not in ('cells','stages','complete')}


def archive(arm, source, target):
    primary, split_devices, header=read(source,full=True)
    replay, repeat_devices, second=read(target,full=False)
    l.require(header==second and header['arm']==arm and header['tag']=='ouro-trace', 'Different decoder inputs')
    proof=evidence(primary,replay,split_devices,repeat_devices)
    proof['completion']=l.load(target/'repeat.json.gz')
    result=bound(arm,s.blob(source/'records.json.gz'),proof)
    l.store(l.ROOT/'trace'/f'{arm}-restart.json.gz',proof)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('mode',choices=('repeat','archive'))
    args=parser.parse_args()
    base=Path(os.environ['DEPTH_REUSE_ROOT']).resolve()
    l.require('packed' in base.name, 'Expected the TRACE packed root')
    folder=Path('ouro-trace')/'256000'/args.arm
    source,target=base/folder,base/'restart-packed'/folder
    if args.mode=='repeat':
        repeat(args.arm,source,target)
    else:
        print(archive(args.arm,source,target))
