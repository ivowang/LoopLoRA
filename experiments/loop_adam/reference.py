"""Separate numerical replication across machines from the paired comparison."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

from experiments.lgr.metrics import require,digest
from experiments.lgr.report import save
from .report import HERE, read, cube, summary

REF={'lora':('ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08','plain/records/256000.zip','serial'),
     'inflora':('56da0881bb3b1119746452cff5ddea658d1acd22','records/ouro-crg/inflora-256000.zip','inflora')}


def compare_steps(past,new):
    keys=('g','batch','rows','tokens','micro')
    require(len(new)==len(past)>0 and all(i==a['g'] and all(a[k]==b[k] for k in keys)
            for i,(a,b) in enumerate(zip(past,new,strict=True),1)),'Different training schedule')
    info=dict(paired=len(new),batch_digest=digest([[x[k] for k in keys] for x in new]))
    for k in ('ce','norm'):
        changed=[a['g'] for a,b in zip(past,new,strict=True) if a[k]!=b[k]]
        info.update({f'same_{k}':len(new)-len(changed),f'first_{k}_diff':changed[0] if changed else None,
                     f'initial_local_{k}':new[0][k],f'initial_previous_{k}':past[0][k]})
    return info


def reference(host):
    rev,path,_=REF[host]
    payload=subprocess.check_output(['git','show',rev+':experiments/inflora_scaling/'+path],cwd=HERE)
    with ZipFile(BytesIO(payload)) as z:
        name,=[s for s in z.namelist() if s.endswith('/manifest.json')]
        cfg=json.loads(z.read(name))
        logs=[json.loads(z.read(f)) for f in sorted(z.namelist()) if '/records/' in f and f.endswith('.json')]
    rows=[r for rec in logs for r in rec['updates']]
    require(len(rows)==16000 and all(r['signature']==digest(cfg) for r in logs),'Reference archive mismatch')
    return cfg,rows,logs[0]['opened'],sha256(payload).hexdigest()


def run(root=None,through=16000,records=HERE/'records',out=None):
    require(1600<=through<=16000 and through%1600==0,'Only complete task boundaries')
    report=[]
    for h,(revision,_,prev) in REF.items():
        arm=h+'-adam'
        old,steps,first,archive=reference(h)
        if root is not None:
            folder=root/arm
            current=json.loads((folder/'manifest.json').read_text())
            opened=json.loads((folder/'stage-1.json').read_text())['opened']
            require(json.loads((folder/'tip.json').read_text())['g']>=through,'Prefix not sealed')
            with (folder/'events.jsonl').open() as f:
                events=[json.loads(next(f)) for _ in range(through)]
        else:
            work=read(records/(arm+'.json.gz'))['training']
            current=work['manifest']
            opened=work['stages'][0]['opened']
            rows=read(records/'logs'/(arm+'.json.gz'))
            require(digest(rows)==work['complete']['records'],'Corrupt local log')
            events=rows[:through]
        code=dict(old['code'])
        merger=code.pop('materialize')
        require(current['deps']==digest(code) and
                all(old[k]==current[k] for k in ('tag','rank','seed','schedule','budget','torch','lr'))
                and current['arm']==arm and first['parameters']==opened['parameters'],'Different host settings')
        row=dict(host=h,revision=revision,archive=archive,training_dependencies=digest(code),merge=merger)
        if h=='lora':
            require(first['initial']==opened['initial'] and old['optimizer']==current['optimizer']
                    and old['order']=='serial' and not old['calibration'],'Different plain LoRA training')
            row.update(initialization=first['initial'])
        else:
            require(all(opened[k]==first[k] for k in ('rows','inputs')) and
                    list(sorted(opened['projections']))==list(sorted(first['projections'])),'Different calibration')
            row.update(identical_input_bases=sum(v['input']==first['projections'][k]['input']
                       for k,v in opened['projections'].items()))
        row.update(compare_steps(steps[:through],events))
        if root is None and through==16000:
            baseline=read(HERE.parent/'lgr'/'records'/'256000'/(prev+'.json.gz'))
            live=read(records/(arm+'.json.gz'))
            require(all(live[k]==baseline[k] for k in ('tasks','decoder','schedule')),'Different reference evaluator')
            def keys(data):
                return [(r['k'],r['position'],r['task'],r['ids'],r['prompts'],r['cap']) for r in data['cells']]
            require(sorted(keys(live))==sorted(keys(baseline)),'Different panels')
            x,y=cube(live),cube(baseline)
            for tag,panel in [('local',x),('previous',y)]:
                row.update({tag+'_'+key:val for key,val in summary(panel).items() if key in ('A','P','F')})
            row.update(endpoint_agree=int((x[-1]==y[-1]).sum()))
        report.append(row)
        print(h,through,'matched updates, first CE',events[0]['ce'],steps[0]['ce'])
    save(out or records/'native-reference.csv',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--through',type=int,default=16000)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    run(Path(os.environ['LOOP_ADAM_ROOT']) if args.live else None,args.through,out=args.out)
