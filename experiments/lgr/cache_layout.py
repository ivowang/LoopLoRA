"""Recheck shared-prefix training examples using their actual teacher batch layout."""
import os
import torch

from experiments.loop_correction.archive import save_gz
from experiments.loop_correction.prefix import load_backend
from . import evaluate, memory, model, protection as p, stream_memory as sm, train
from .metrics import digest, require, validate


@torch.no_grad()
def run():
    from experiments.inflora_scaling import engine
    require(os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1','2','3') and torch.cuda.device_count()==1,
            'Unexpected device')
    cache=p.RECORDS/'coverage.json.gz'
    record=sm.read(cache)
    previous=p.RECORDS/'protection.json.gz'
    require(record['protection']==sm.sha(previous),'Changed reference')
    source=sm.read(previous)
    files={k:p.RECORDS/(k+'.json.gz') for k in p.METHODS}
    require(source['records']=={k:sm.sha(v) for k,v in files.items()}, 'Changed group of checkpoints')
    scores={k:sm.read(v) for k,v in files.items()}
    validate(list(scores.values()))
    snap=train.root()/'diagnostic'/'snapshots'/'loop'/'restart-013000.pt'
    require(sm.sha(snap)==sm.read(p.RECORDS/'single-step.json.gz')['windows'][0]['snapshot'],
            'Different original teacher cache')
    tip=torch.load(snap,map_location='cpu',weights_only=True)
    memo=train.restore_memory(tip['memory'])
    _,order,schedule=train.curriculum(p.N)
    active=memory.selection(order,8)
    require(digest([sorted(keys) for keys in active])==record['cache'] and
            {k for k in memo}=={(i,j) for i,row in enumerate(active) for j in row},
            'Different memory membership')
    start,counts,_=train.opening('fork',p.N)
    out=dict(code=sm.sha(__file__),reader=sm.sha(sm.__file__),panel=sm.sha(cache),after={})
    with load_backend(train.TAG) as backend:
        backend.model.eval()
        bank=model.Bank(backend)
        data=engine.train_data(train.TAG,backend,count=8)
        batches=[]
        for i,keys in enumerate(active):
            p.install(bank,train.sliced(start,counts[i]),p.cell(scores['inflora'],i+1,i))
            rows=[data[i][j] for j in keys]
            refs=sm.references(bank,rows,keys,len(rows),i,memo)
            # 32 prompts in the original order, captured as 12, 12 and 8.
            require(len(keys)==32 and max(sm.matched(bank,rows,refs,24))<=1.e-12,'Nonzero self-distance')
            batches.append((rows,refs))
        def measure():
            result=[]
            for keys,(rows,refs) in zip(active,batches,strict=True):
                values=sm.matched(bank,rows,refs,24)
                result.append([v for _,v in sorted(zip(keys,values,strict=True))])
            return result
        p.install(bank,start,p.cell(scores['inflora'],8,0))
        out['before']=measure()
        for name,receipt in scores.items():
            if name=='inflora':
                state,key=evaluate.control_stage(name,p.N,9)
            else:
                arm=receipt['arm']
                state,key=evaluate.candidate_stage(train.get_work('fork',arm,p.N),'fork',arm,p.N,9,schedule)
            cell=p.cell(receipt,9,0)
            require(cell['model']==key,'Different model file')
            p.install(bank,state,cell)
            out['after'][name]=measure()
            print(name,'matched teacher batches',flush=True)
    out['seal']=digest(out)
    save_gz(p.RECORDS/'cache-layout.json.gz',out)


if __name__=='__main__':
    run()
