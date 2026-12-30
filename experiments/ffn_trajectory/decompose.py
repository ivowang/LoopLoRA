"""Post-hoc matched-channel read/write swaps and position interventions. No training."""
import argparse
from itertools import accumulate
import time
from unittest.mock import patch

import torch
from experiments.long_training_retention.catalog import digest,require
from . import probe
from .runtime import Frozen, root, signature, jsonfile, write_json, TAGS
from .features import inputs, Branch


def rates():
    return (.001,.0003)


def cross(read,write):
    """Hold each donor's output weight in historical energy units, aligning sign by column."""
    require(torch.equal(read['idx'],write['idx']) and min(read['cost'].min(),write['cost'].min())>0,
            'Positions or costs not paired')
    inner=(read['step']*write['step']).sum(-1)
    sign=torch.where(inner<0,-1.,1.)
    scaled=write['step']*(sign*(write['cost']/read['cost']).sqrt()).unsqueeze(2)
    require(torch.allclose(scaled.square().mean(-1)*read['cost'],
                           write['step'].square().mean(-1)*write['cost'],atol=1e-9,rtol=1e-5),
            'Swapping readout changed column energy')
    return scaled


def masks(b):
    first=torch.zeros(b.ids.numel(),device=b.ids.device,dtype=torch.bool)
    label=torch.zeros_like(first)
    valid=torch.zeros_like(first)
    first[b.valid[list(accumulate([0,*b.lengths[:-1]]))]]=True
    label[b.pos]=True
    valid[b.valid]=True
    return {key:t.view(*b.ids.shape,1) for key,t in
            [('first',first),('rest',valid&~first),('label',label),('context',valid&~label)]}


class Masked(Branch):
    def __init__(self,params,scale,v,mode):
        super().__init__(params,scale,v)
        self.mode=mode

    def final(self,net,b,h,prev):
        if not hasattr(b,'interventions'):
            b.interventions=masks(b)
        self.active=b.interventions[self.mode]
        return super().final(net,b,h,prev)

    def hook(self,prev):
        fn=super().hook(prev)

        def apply(i,d,x,y):
            valid,stats=self.meter
            self.meter=None
            try:
                changed=fn(i,d,x,y)
            finally:
                self.meter=(valid,stats)
            updated=torch.where(self.active,changed,y)
            delta=(updated.float()-y.float()).reshape(-1,y.shape[-1]).index_select(0,valid)
            stats[i].add_(delta.square().sum()/y.shape[-1]/self.scale[i].square())
            return updated
        return apply


def branches(payload):
    arms={}
    m,t=(payload['choices'][a] for a in ('matched','trajectory'))
    for name,read,write in [('MM',m,m),('TT',t,t),('TM',t,m),('MT',m,t)]:
        v=(read['step'] if read is write else cross(read,write)).cuda()
        arms[name]=Branch(read,payload['scale'],v)
        if read is write:
            for mode in ('label','context','first','rest'):
                arms[f'{name}_{mode}']=Masked(read,payload['scale'],v,mode)
    angle=torch.nn.functional.cosine_similarity(m['step'],t['step'],dim=-1)
    weights={key:(part['step'].square().mean(-1)*part['cost']).tolist()
             for key,part in [('M',m),('T',t)]}
    return arms,angle.tolist(),weights


def aligned(trial,ref,rate):
    require(all(trial[key]==value for key,value in ref.items() if key!='trials'), 'Changed rows or entry')
    for name,arm in [('MM','matched'),('TT','trajectory')]:
        a,=[v for v in trial['trials'] if v['arm']==name and v['rho']==rate]
        b,=[v for v in ref['trials'] if v['arm']==arm and v['rho']==rate]
        require(dict(a,arm=arm)==b,'Changed measured anchor')


def run(tag,stages):
    from experiments.ouro_crg_full_sft.common import lock
    model=Frozen(tag)
    d=root()/tag/'decompose'
    d.mkdir(exist_ok=True,parents=True)
    for k in stages:
        p=d/f'{k}.json'
        main,small=(jsonfile(root()/tag/mode/p.name) for mode in ('probe','local'))
        parents=[digest(main),digest(small)]
        with lock(d/f'{k}.lock'):
            start=time.monotonic()
            payload,receipt=inputs(model,k)
            require(main['selection']==small['selection']==receipt and main['source']==small['source']==model.identity
                    and small['parent']==parents[0] and main['version']==signature('probe','features','collect')
                    and small['version']==signature('local','probe','features','collect'), 'Changed inputs')
            version=signature('decompose','probe','features','collect')
            if p.exists():
                require(jsonfile(p)['parents']==parents and jsonfile(p)['version']==version,
                        'Changed diagnostic')
                continue
            torch.cuda.reset_peak_memory_stats()
            arms,cosines,weights=branches(payload)
            results=[]
            with patch.object(probe,'rates',rates):
                for j in range(1,k+1):
                    held=model.ids[j-1][2]
                    trial=probe.test_task(model,j,held if j==k else held[:16],arms)
                    aligned(trial,main['tasks'][j-1],.001)
                    aligned(trial,small['tasks'][j-1],.0003)
                    results.append(trial)
                    print(tag,k,'decompose',j,round(time.monotonic()-start,2),flush=True)
            write_json(p,dict(parents=parents,version=version,source=model.identity,stage=k,cosines=cosines,weights=weights,
                              selection=receipt,tasks=results,seconds=time.monotonic()-start,
                              peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('stages',nargs='+',type=int)
    args=p.parse_args()
    run(args.tag,args.stages)
