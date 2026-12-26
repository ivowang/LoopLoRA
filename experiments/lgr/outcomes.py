"""Send only audited stage-level scores to two private SwanLab comparisons."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from .tracking import digest, read

HERE = Path(__file__).resolve().parent
N = 256000


def columns(scope, records, size=256):
    by_step={}
    for data in records:
        name,arm = data['method'],data['arm']
        if (data['scope'] not in ('control',scope) or (scope=='fork' and data['scope']=='control'
                and name!='inflora') or data['tag']!='ouro-crg' or data['n']!=N
                or data['tasks']!=records[0]['tasks'] or data['decoder']!=records[0]['decoder']):
            raise ValueError("Incompatible result group")
        ks=[8,9] if scope=='fork' else ([10] if arm=='mixed' else range(1,11))
        diag=[]
        for k in ks:
            cells=sorted((c for c in data['cells'] if c['k']==k),key=lambda c:c['position'])
            if [c['task'] for c in cells]!=data['tasks'] or len(cells)!=10 or any(
                    len(c['pass'])!=size or sum(c['pass'])!=c['score']*size for c in cells):
                raise ValueError("Unverified scores")
            scores=[c['score']*100 for c in cells]
            row=dict(zip(data['tasks'],scores,strict=True))
            row['seen']=mean(scores[:k])
            if scope=='fork':
                row['old8']=mean(scores[:8])
            elif arm!='mixed':
                diag.append(scores[k-1])
                row['instant']=mean(diag)
                if k>1:
                    row['net_forgetting']=mean(a-p for a,p in zip(diag[:-1],scores[:k-1],strict=True))
            by_step.setdefault(k*(N//160),{}).update({name+'/'+key:v for key,v in row.items()})
    return {f'step-{step}':by_step[step] for step in sorted(by_step)}


def panel(scope):
    with (HERE/'report'/'records.csv').open() as f:
        checks={r['method']:r['sha256'] for r in csv.DictReader(f)}
    expected=['inflora']
    if scope=='stream':
        expected+=['serial','fisher','mixed']+['stream-'+a for a in ('loop','tied','sample','replay')]
    else:
        expected+=['fork-'+a for a in ('loop','tied','sample','loop-sep','tied-sep','replay','plain')]
    if not set(expected).issubset(checks):
        raise ValueError("Wait for the complete paired study")
    names=sorted(set(expected)|{k for k in checks if k.startswith(scope+'-')})
    records=[]
    for name in names:
        raw=(HERE/'records'/str(N)/(name+'.json.gz')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=checks[name]:
            raise ValueError("Rebuild the report with the current evidence")
        record=json.loads(gzip.decompress(raw))
        if record['method']!=name:
            raise ValueError("Method mismatch")
        records.append(record)
    points=columns(scope,records)
    cfg=dict(scope=scope,arms=names,dataset='CRG dev',seed=101,depth=4,metric='pass@1 (%)',source=digest(points))
    return cfg,points


def run(scope,verify):
    import swanlab
    from experiments.shared_loop.tracking_audit import path_for,check_series
    cfg,points=panel(scope)
    sig=digest(cfg)
    name=f'lgr-{scope}-pass1-256k'
    disk=Path(os.environ['LGR_ROOT'])/'swanlab'/name
    disk.mkdir(exist_ok=True,parents=True)
    done=disk/'complete.json'
    with (disk/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if verify:
            meta=read(done)
            remote=swanlab.Api().run(path_for(meta,name,sig))
            keys,count=check_series(remote,points)
            result=dict(name=name,project='loora',signature=sig,metrics=keys,scalars=count,
                        records=len(points),state=remote.state,configuration=cfg)
            (disk/'verified.json').write_text(json.dumps(result,sort_keys=True)+'\n')
            print(name,remote.state,keys,count)
            return
        if done.exists():
            raise ValueError("Already uploaded, use --verify")
        settings=swanlab.Settings(interactive=False,terminal={'proxy_type':'none'},
                probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},
                integration={'webhook':{'url':''}})
        rid='looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20]
        log=swanlab.init(project='loora',group='lgr-ouro-crg-101',experiment_name=name,public=False,
                          mode='online',id=rid,config=cfg,settings=settings,on_online_error='raise',
                          resume='allow',logdir=str(disk))
        receipt=dict(name=name,signature=sig,project='loora',id=log.id,url=str(log.url))
        try:
            for key,row in points.items():
                log.log(row,step=int(key.split('-')[-1]))
        except BaseException:
            log.finish(state='aborted')
            raise
        log.finish(state='success')
        done.write_text(json.dumps(dict(receipt,records=len(points))))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scope',choices=['fork','stream'])
    cli.add_argument('--verify',action='store_true')
    run(**vars(cli.parse_args()))
