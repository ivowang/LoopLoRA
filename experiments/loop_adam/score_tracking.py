"""Send two aggregate evaluation curves to loora after the ten archives are sealed."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path

from .tracking import ARMS, check_series, digest, path_for, read, write


HERE=Path(__file__).resolve().parent


def score_series(panels,tasks):
    if (not panels or len(set(tasks))!=len(tasks) or len(tasks)!=10
            or not all(re.fullmatch('[a-z0-9_]+',t) for t in tasks)
            or set(tasks)&{'seen','immediate','forgetting'}):
        raise ValueError('Invalid evaluation tasks')
    data={f'step-{k*1600}':{} for k in range(1,11)}
    for mode,x in panels.items():
        if (len(x)!=10 or any(len(row)!=10 or any(type(n)!=int or n<0 or n>256 for n in row)
                             for row in x)):
            raise ValueError('Incomplete or invalid correct counts')
        for k,row in enumerate(x,1):
            fields=data[f'step-{k*1600}']
            fields.update({f'{task}/{mode}':n*100/256 for task,n in zip(tasks,row,strict=True)})
            diagonal=sum(x[j][j] for j in range(k))
            seen=sum(row[:k])
            fields[f'seen/{mode}']=100*seen/(256*k)
            fields[f'immediate/{mode}']=100*diagonal/(256*k)
            if k>1:
                fields[f'forgetting/{mode}']=100*(diagonal-seen)/(256*(k-1))
    return data


def archived(host,root=HERE):
    def index(filename,key):
        with (root/'report'/filename).open() as f:
            rows=list(csv.DictReader(f))
        result={r[key]:r for r in rows}
        if len(result)!=len(rows):
            raise ValueError('Duplicate archive key')
        return result
    hashes=index('checksums.csv','path')
    scores=index('scores.csv','arm')
    if set(scores)!=set(ARMS):
        raise ValueError('Require the full ten-arm report')
    tasks=None
    inputs,panels={},{}
    for arm in ARMS:
        if arm.split('-')[0]!=host:
            continue
        filename=arm+'.json.gz'
        raw=(root/'records'/filename).read_bytes()
        inputs[arm]=hashlib.sha256(raw).hexdigest()
        rec=json.loads(gzip.decompress(raw))
        tasks=tasks or rec['tasks']
        if (inputs[arm]!=hashes[filename]['sha256'] or rec['arm']!=arm or rec['tasks']!=tasks
                or rec['training']['swanlab']['state']!='FINISHED' or len(rec['cells'])!=100):
            raise ValueError('Different evaluation archive')
        counts=[[None]*10 for _ in range(10)]
        for cell in rec['cells']:
            k,j=cell['k']-1,cell['position']-1
            bits=cell['pass']
            if (not (0<=k<10 and 0<=j<10) or counts[k][j] is not None or cell['task']!=tasks[j]
                    or len(bits)!=256 or set(bits)-{0,1} or sum(bits)!=cell['score']*256):
                raise ValueError('Mismatched evaluation cell')
            counts[k][j]=sum(bits)
        panels[arm.split('-')[1]]=counts
    series=score_series(panels,tasks)
    for mode in panels:
        for metric,field in [('A','immediate'),('P','seen'),('F','forgetting')]:
            value=series['step-16000'][field+'/'+mode]
            if not math.isclose(value,float(scores[host+'-'+mode][metric]),abs_tol=1e-10):
                raise ValueError('Different endpoint')
    return dict(host=host,seed=101,depth=4,budget=256000,panel='CRG-dev',archives=inputs,
                series=digest(series)),series


def run(host,verify=False):
    import swanlab
    config,series=archived(host)
    sig=digest(config)
    name=f'loop-adam-{host}-scores-256k'
    folder=Path(os.environ['LOOP_ADAM_ROOT'])/'swanlab'/name
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'complete.json'
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            meta=read(done)
            run=swanlab.Api().run(path_for(meta,name,sig))
            keys,count=check_series(run,series)
            result=dict(name=name,signature=sig,project='loora',run_id=meta['id'],
                        metrics=keys,scalars=count,state=run.state,series=config['series'])
            write(folder/'verified.json',result)
            write(HERE/'records'/f'scores-{host}.json',result)
            print(name,run.state,keys,count)
            return
        if done.exists():
            raise ValueError('Already uploaded, use --verify')
        opts=swanlab.Settings(interactive=False,terminal={'proxy_type':'none'},
              probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},
              integration={'webhook':{'url':''}})
        rid='looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20]
        log=swanlab.init(project='loora',group='loop-adam-ouro-crg-101',experiment_name=name,
             mode='online',public=False,id=rid,settings=opts,logdir=str(folder),config=config,
             on_online_error='raise',resume='allow')
        try:
            receipt=dict(name=name,project='loora',id=log.id,url=str(log.url),signature=sig)
            path_for(receipt,name,sig)
            for key,fields in series.items():
                log.log(fields,step=int(key.split('-')[-1]))
        except BaseException:
            log.finish(state='aborted')
            raise
        log.finish(state='success')
        write(done,receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('host',choices=['lora','inflora'])
    p.add_argument('--verify',action='store_true')
    run(**vars(p.parse_args()))
