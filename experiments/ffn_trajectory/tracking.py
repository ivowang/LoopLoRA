"""Mirror local rolling training journals and sealed measurements to private loora runs."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
from statistics import fmean

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.shared_loop.tracking_audit import check_series, exports, path_for
from .metrics import trials, effects


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(p)


def probe_stream(groups):
    output={}
    for group in groups:
        metrics={'cost/seconds':group['seconds']}
        for r in trials(group['tasks']):
            label=('m' if r['rho']<0 else 'p')+str(round(1.e6*abs(r['rho'])))
            for k in ('new','old','kl','new_rms','old_rms','new_kl'):
                metrics[f"{r['arm']}/{label}_{k}"]=r[k]
        output[f"step-{group['stage']}"]=metrics
    return output


def train_stream(events,total):
    output={}
    for j,event in enumerate(events,1):
        require(event['step']==j<=total,'Invalid training step')
        if j not in (1,total) and j%10:
            continue
        metrics={'batch/targets':event['tokens']}
        for arm,rec in event['scores'].items():
            metrics.update({f'{arm}/{k}':v for k,v in rec.items()})
        output[f'step-{j}']=metrics
    return output


def training(d,signature):
    if (d/'complete.json').exists():
        done=read(d/'complete.json')
        p=d/'events.jsonl'
        require(sha(p)==done['events'] and sha(d/'branches.pt')==done['weights'],'Broken checkpoint')
        events=[json.loads(r) for r in p.read_text().splitlines()]
        cfg=done['config']
        require(len(events)==cfg['steps'],'Incomplete journal')
        complete=True
    else:
        current=read(d/'progress.json')
        cfg=current['config']
        events=current['events']
        complete=False
    require(digest(cfg)==signature, 'Changed training run')
    return train_stream(events,cfg['steps']),complete


def evaluation(groups):
    output={}
    for group in groups:
        k=group['stage']
        fields={}
        panels={a:{c['position']:c['values'] for c in rows} for a,rows in group['cells'].items()}
        for arm,scores in panels.items():
            for j,v in scores.items():
                fields[f'{arm}/task{j}']=fmean(v)
            for key,val in effects(scores,panels['entry'],k).items():
                fields[f'{arm}/{key}']=val
        output[f'step-{k}']=fields
    return output


def stream(base,tag,mode,stage):
    if mode=='train':
        d=base/tag/mode/str(stage)
        cfg=read(d/'progress.json')['config']
        signature=digest(cfg)
        return signature,lambda:training(d,signature)
    records=[read(base/tag/mode/f'{k}.json') for k in range(2,11 if tag=='ouro-crg' else 9)]
    require(all(r['stage']==k and r['source']['tag']==tag for k,r in enumerate(records,2)),
            'Misidentified records')
    data=evaluation(records) if mode=='eval' else probe_stream(records)
    return digest(records),lambda:(data,True)


def uploaded(stream,series):
    """Validate every previously accepted server point before resuming the same run."""
    seen={}
    for row in series:
        name=row['key']
        for point in row['metrics']:
            k=f"step-{point['step']}"
            values=seen.setdefault(k,{})
            require(k in stream and name in stream[k] and name not in values and
                    math.isclose(stream[k][name],point['value'],rel_tol=2e-6,abs_tol=1e-7),
                    'Wrong or duplicated scalar on resume')
            values[name]=stream[k][name]
    return seen


def remaining(stream,seen):
    require(all(stream.get(step,{}).get(key)==v for step,fields in seen.items() for key,v in fields.items()),
            'Modified logged step')
    result={}
    for step,fields in stream.items():
        new={k:v for k,v in fields.items() if k not in seen.get(step,{})}
        if new:
            result[step]=new
    return result


def run(tag,mode,stage,verify):
    import swanlab
    base=Path(os.environ['TRAJECTORY_ROOT'])
    sig,load=stream(base,tag,mode,stage)
    require((mode=='train')==(stage is not None),'Train needs a single task switch')
    name=f'ffn-trajectory-{tag}-{mode}'+(f'-k{stage}' if stage is not None else '')
    disk=base/'swanlab'/name
    disk.mkdir(parents=True,exist_ok=True)
    done=disk/'complete.json'
    with (disk/'lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            receipt=read(done)
            data,finished=load()
            require(finished and receipt['data']==digest(data),'Wrong logged series')
            remote=swanlab.Api().run(path_for(receipt,name,sig))
            n,m=check_series(remote,data)
            proof=dict(name=name,project='loora',run_id=receipt['id'],signature=sig,events=len(data),
                       state=remote.state,metrics=n,scalars=m,data=receipt['data'])
            write(disk/'verified.json',proof)
            print(json.dumps(proof),flush=True)
            return
        if done.exists():
            require(read(done)['signature']==sig,'Different receipt for this name')
            print(name,'already sealed')
            return
        seen={}
        if (disk/'run.json').exists():
            old=read(disk/'run.json')
            server=swanlab.Api().run(path_for(old,name,sig))
            data,finished=load()
            keys=sorted({key for values in data.values() for key in values})
            seen=uploaded(data,exports(server,keys))
            if finished and server.state=='FINISHED' and not remaining(data,seen):
                check_series(server,data)
                write(done,dict(old,data=digest(data)))
                return
            print('Reusing',len(seen),'verified steps',flush=True)
        settings=swanlab.Settings(interactive=False,terminal={'proxy_type':'none'},
                    probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},
                    integration={'webhook':{'url':''}})
        rid='looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20]
        log=swanlab.init(project='loora',group='ffn-trajectory-ouro-101',experiment_name=name,
                         mode='online',public=False,id=rid,settings=settings,logdir=str(disk),
                         config=dict(tag=tag,mode=mode,stage=stage or 0,seed=101,depth=4,base_budget=256000,
                                     signature=sig),on_online_error='raise',resume='allow')
        try:
            receipt=dict(name=name,signature=sig,project='loora',id=log.id,url=str(log.url))
            path_for(receipt,name,sig)
            write(disk/'run.json',receipt)
            while True:
                data,finished=load()
                for key,metrics in remaining(data,seen).items():
                    log.log(metrics, step=int(key.split('-')[-1]))
                seen=data
                if finished:
                    break
                time.sleep(20)
        except BaseException:
            log.finish(state='aborted')
            raise
        log.finish(state='success')
        write(done,dict(receipt,data=digest(data)))
        print(name,len(data),'logged',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=('ouro-crg','ouro-trace'))
    p.add_argument('mode',choices=('train','eval','probe','local','decompose'))
    p.add_argument('stage',nargs='?',type=int)
    p.add_argument('--verify',action='store_true')
    run(**vars(p.parse_args()))
