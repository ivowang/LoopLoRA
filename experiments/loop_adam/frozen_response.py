"""Measure the six committed Q/V trajectories on one shared, frozen set of inputs."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

from experiments.lgr.metrics import digest, require
from . import cumulative
from .report import HERE, HOSTS, read
from .transfer_report import sha


def check_empty(learner):
    learner.check_base()
    require(learner.stage==0 and learner.depth==4 and learner.opt is None and
            len(learner.layers)==48 and
            all(not layer.updates and layer.merged_weight is None and
                layer.input_factor is None and layer.output_factor is None
                for layer in learner.layers.values()),'Probe has an active or committed adapter')


def check_rows(rows):
    expected={(i,k,m) for k in range(2,11) for i in range(1,k) for m in cumulative.MODELS}
    data={(r['old'],r['stage'],r['model']):r for r in rows}
    require(set(data)==expected and len(rows)==len(expected),'Incomplete frozen probe')
    for (i,k,m),row in data.items():
        require(math.isfinite(row['energy']) and row['energy']>0 and
                math.isfinite(row['response']) and row['response']>=0 and
                row['energy']==data[i,i+1,m]['energy'] and
                (i!=1 or row['energy']==data[1,2,'adam']['energy']),
                'Invalid exit energy or response')
    return data


def load_weights(engine,train,host,reference):
    deps=engine.identity(train.TAG)
    data={}
    for mode in cumulative.MODELS:
        folder=train.root()/f'{host}-{mode}'
        cfg=json.loads((folder/'manifest.json').read_bytes())
        sig=reference['signatures'][mode]
        require(cfg==train.configuration(host,mode,train.SCHEDULE,deps) and digest(cfg)==sig and
                json.loads((folder/'complete.json').read_bytes())['signature']==sig,
                'Frozen probe needs the original complete training stream')
        data[mode]={}
        for k in range(1,11):
            info=json.loads((folder/f'stage-{k}.json').read_bytes())
            require(info['weights']==reference['weights'][mode][k-1],'Changed stage weights')
            data[mode][k]=train.load_stage(folder,k,sig)
    return data


def measure():
    import torch
    from experiments.inflora_scaling import engine
    from . import optimizer,train

    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1','2','3') and
            os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and torch.cuda.device_count()==1,
            'Expected one approved device')
    device=torch.device('cuda',0)
    dest=train.root()/'cumulative'/'frozen.json'
    require(not dest.exists(),'Existing frozen probe')
    started=time.monotonic()
    records=HERE/'records'
    tables,archives,data={}, {}, {}
    for host in HOSTS:
        path=records/f'cumulative-{host}.json.gz'
        tables[host]=read(path)
        cumulative.verify(tables[host],host,records)
        archives[host]=sha(path)
        data[host]=load_weights(engine,train,host,tables[host])
    rows={h:[] for h in HOSTS}
    timing=[]
    with torch.no_grad(),train.load_backend(train.TAG) as backend:
        # Empty InfLoRALinear wrappers use only their unchanged base.weight.
        # Adapter tensors below never enter the forward pass.
        learner=engine.Learner(train.TAG,backend,mixed=False)
        check_empty(learner)
        pool=engine.train_data(train.TAG,backend)
        require(len(pool)==10 and all(len(q)==1600 for q in pool),'Different training pools')
        require(all(list(state)==list(learner.layers) for h in data.values() for seq in h.values()
                    for state in seq.values()),'Different projection order')
        for i in range(1,10):
            t=time.monotonic()
            c,n=optimizer.calibrate(learner,pool[i-1],2048,device)
            check_empty(learner)
            require(all(n==tables[h]['timing'][i-1]['positions'] for h in HOSTS) and
                    c.shape==(24,2048,2048) and c.dtype==torch.float32 and torch.isfinite(c).all(),
                    'Unexpected frozen input moments')
            moment=hashlib.sha256(c.cpu().contiguous().numpy()).hexdigest()
            cov=c.double()
            del c
            for h in HOSTS:
                for m,states in data[h].items():
                    anchor=cumulative.mapping(states[i],2048,device)
                    base=cumulative.energy(anchor,cov)
                    for k in range(i+1,11):
                        delta=cumulative.mapping(states[k],2048,device).sub_(anchor)
                        rows[h].append(dict(old=i,stage=k,model=m,energy=base,
                                            response=cumulative.energy(delta,cov)))
                        del delta
                    del anchor
            del cov
            timing.append(dict(old=i,positions=n,questions=len(pool[i-1]),moment=moment,
                               seconds=time.monotonic()-t))
            print(i,n,round(timing[-1]['seconds'],2),'seconds',flush=True)
        check_empty(learner)
    for group in rows.values():
        check_rows(group)
    obj=dict(archives=archives,driver=sha(Path(__file__)),timing=timing,rows=rows,
             elapsed=time.monotonic()-started)
    train.write(dest,dict(obj,checksum=digest(obj)))


if __name__=='__main__':
    measure()
