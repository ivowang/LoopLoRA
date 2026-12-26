"""After training, census disjoint cached, other old training and dev populations."""

import numpy as np
import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.loop_correction.archive import read_gz, save_gz
from experiments.loop_correction.prefix import load_backend
from . import evaluate, memory, model, protection as p, train


def rest(cache,n):
    selected=set(cache)
    require(len(selected)==len(cache) and selected<=set(range(n)), 'Not a training subset')
    return sorted(set(range(n))-selected)


def sensitivity(prob,ids):
    """Squared Frobenius norm of d(2 sqrt(bucket probabilities)) / d(logits)."""
    kept=prob.gather(-1,ids).double()
    other=prob.scatter(-1,ids,0.)
    tail=other.sum(-1).double()
    mass=kept.sum(-1)
    single=(kept*((mass[:,None]-kept)+tail[:,None])).sum(1)
    return single+other.square().sum(-1).double()/tail.clamp_min(1.e-30)*mass


@torch.no_grad()
def measure(bank,rows,refs,entry=False):
    values=dict(risk=[],sensitivity=[],target=[],exact=[])
    require(len(rows)==len(refs) and len(rows)%8==0, 'Incomplete panel')
    for a in range(0,len(rows),8):
        group=rows[a:a+8]
        ids,q=zip(*refs[a:a+8])
        sizes=[len(r.target_ids) for r in group]
        require(sizes==[len(i) for i in ids], 'Teacher positions do not match')
        z,y=bank.logits(bank.pack(group))
        ids=torch.cat(ids).to(z.device)
        diff=memory.residual(z,ids,torch.cat(q).to(z.device))
        data={'risk':diff.double().square().sum(-1)}
        if entry:
            data.update(sensitivity=sensitivity(z.float().softmax(-1),ids),target=(z.argmax(-1)==y).double())
        for name,tensor in data.items():
            vals=[float(v.mean()) for v in tensor.cpu().split(sizes)]
            values[name].extend(vals)
            if name=='target':
                values['exact'].extend(int(v==1.) for v in vals)
    return values if entry else values['risk']


def inputs(bank,raw,source,initial,counts,active,memo):
    from experiments.inflora_scaling import engine
    train_data=engine.train_data(train.TAG,bank.backend,count=8)
    rows,teachers=[],[]
    for i in range(8):
        selected=sorted(active[i])
        other=rest(selected,1600)
        require(len(selected)==32 and len(other)==1568, 'Changed cache allocation')
        dev=engine.encoded(bank.backend.tokenizer,raw[i])
        require(len(dev)==256, 'Changed development split')
        panel=[train_data[i][j] for j in selected+other]+dev
        p.install(bank,train.sliced(initial,counts[i]),p.cell(source,i+1,i))
        _,_,refs=p.describe(bank,panel[32:])
        rows.append(panel)
        teachers.append([memo[i,j] for j in selected]+refs)
    return rows,teachers


@torch.no_grad()
def run():
    from experiments.inflora_scaling import engine, protocol
    from .coverage_report import render
    base=train.root()
    parent=p.RECORDS/'protection.json.gz'
    earlier=read_gz(parent)
    windows=read_gz(p.RECORDS/'single-step.json.gz')
    require(earlier['code']==sha(p.__file__) and earlier['frozen']==sha(p.RECORDS/'single-step.json.gz'),
            'Missing previous protection readouts')
    files={k:p.RECORDS/(k+'.json.gz') for k in p.METHODS}
    require(earlier['records']=={k:sha(v) for k,v in files.items()}, 'Changed comparison group')
    source={k:read_gz(v) for k,v in files.items()}
    ref=source['inflora']
    shot=base/'diagnostic'/'snapshots'/'loop'/'restart-013000.pt'
    require(sha(shot)==windows['windows'][0]['snapshot'],'Wrong memory checkpoint')
    tip=torch.load(shot,map_location='cpu',weights_only=True)
    memo=train.restore_memory(tip['memory'])
    plan,order,schedule=train.curriculum(p.N)
    initial,counts,start=train.opening('fork',p.N)
    cfg=train.specification('fork','loop',p.N,start,schedule,engine.identity(train.TAG))
    require(digest(cfg)==tip['signature']==earlier['signature']
            and [v['task'] for v in plan]==ref['tasks'], 'Different training recipe')
    active=memory.selection(order,8)
    require(set(memo)=={(i,j) for i,keys in enumerate(active) for j in keys},'Changed original teachers')
    output=dict(code=sha(__file__),protection=sha(parent),signature=tip['signature'],
                cache=digest([sorted(keys) for keys in active]),before=[],other={})
    dev=protocol.inputs(train.TAG,'dev')[:8]
    with load_backend(train.TAG) as backend:
        backend.model.eval()
        bank=model.Bank(backend)
        rows,teachers=inputs(bank,dev,ref,initial,counts,active,memo)
        p.install(bank,initial,p.cell(ref,8,0))
        print('verified all eight teacher projections',flush=True)
        for i in range(8):
            stats=measure(bank,rows[i],teachers[i],True)
            v=np.asarray(stats['risk'])
            require(np.allclose(v[:32],earlier['before'][i]['train'],rtol=1.e-6,atol=1.e-7)
                    and np.allclose(v[1600:],earlier['before'][i]['dev'],rtol=1.e-6,atol=1.e-7),
                    'Changed entry probabilities on existing panels')
            output['before'].append(stats)
        print('verified all entry populations',flush=True)
        for name,record in source.items():
            if name=='inflora':
                state,key=evaluate.control_stage(name,p.N,9)
            else:
                arm=record['arm']
                state,key=evaluate.candidate_stage(train.get_work('fork',arm,p.N),'fork',arm,p.N,9,schedule)
            c=p.cell(record,9,0)
            require(c['model']==key,'Wrong trained arm')
            p.install(bank,state,c)
            output['other'][name]=[measure(bank,x[32:1600],y[32:1600])
                                   for x,y in zip(rows,teachers,strict=True)]
            print(name,'measured 12,544 other old examples',flush=True)
    output['seal']=digest(output)
    path=base/'diagnostic'/'coverage.json.gz'
    save_gz(path,output)
    render(path=path)
    save_gz(p.RECORDS/'coverage.json.gz',output)


if __name__=='__main__':
    run()
