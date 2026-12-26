"""Replay the entire frozen 8 -> 9 LGR switch, with extra readouts outside training."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.loop_correction.archive import read_gz, save_gz
from experiments.loop_correction.prefix import load_backend
from looplora.lgr import SplitAdam, combine
from . import finite, finite_report, memory, model, train
from .optim import candidate

N = 256000
BASE = 12800


def positions(active, ids):
    """Anonymous slot order agrees with the two committed-model anchor reads."""
    return [sorted(allowed).index(j) for allowed,j in zip(active,ids,strict=True)]


def one_step(bank,w,opt,rows,old,refs,rng,event):
    raw,ce=model.loss_grad(bank,w,rows,False,train.RETAIN)
    grad=combine(raw,'loop')
    cost,h,probe=model.old_response(bank,w,old,refs,rng,train.RETAIN)
    steps,norm=opt.update(grad)
    direction=grad.sum(0)
    update,info=candidate(steps,direction,cost,h,probe,train.EPS,False)
    game=finite.game(steps,direction,cost,h,probe,info['gain'])
    finite_report.check_game(game,event)
    move=update.view_as(w)
    full=model.measure(bank,w+move,old,refs)
    after,scale=full,1.
    if event['checks']:
        for scale in (1.,.5,.25,.125,0.):
            if scale<1.:
                after=model.measure(bank,w+move*scale,old,refs) if scale else cost
            if (after<=cost.clamp_min(train.EPS)+1.e-6).all():
                break
        require(np.allclose(after.tolist(),event['measured'],rtol=1.e-6,atol=1.e-8),'Measured step differs')
    updated=w+move*scale
    finite.verify(event,dict(info,g=event['g'],ce=ce,scale=scale,checks=event['checks'],
                             motion=float((updated-w).norm()),norm=float(norm)))
    w.copy_(updated)
    return dict(g=event['g'],checked=event['checks'],scale=scale,zero=event['motion']==0.,before=cost.tolist(),
                full=full.tolist(),after=after.tolist(),game=game,original=digest(event))


def check_tip(tip,w,opt,rng):
    actual=opt.state()
    require(torch.equal(w.cpu(),tip['w']) and torch.equal(rng.get_state(),tip['rng'])
            and actual['step']==tip['opt']['step'] and
            all(torch.equal(actual[k],tip['opt'][k]) for k in ('m','v','total_m')),
            'Different intermediate weights, moments or random state')


def same_endpoint(expected, actual):
    require(set(expected)==set(actual) and all(
        torch.equal(x,y) for name in expected for a,b in zip(expected[name]['updates'],actual[name]['updates'],strict=True)
        for x,y in zip(a,b,strict=True)), 'Mismatched factor at stage nine')


def run():
    from experiments.inflora_scaling import engine
    from experiments.ouro_crg_full_sft.common import lock
    folder=train.get_work('fork','loop',N)
    dest=Path(os.environ['LGR_ROOT'])/'diagnostic'
    windows=read_gz(finite_report.RECORD)
    initial,counts,source=train.opening('fork',N)
    plan,order,schedule=train.curriculum(N)
    cfg=train.specification('fork','loop',N,source,schedule,engine.identity(train.TAG))
    sig=digest(cfg)
    events=train.records(folder/'events.jsonl',BASE,BASE+1600)
    require(train.sealed(folder,sig,BASE,1600) and sig==windows['signature']
            and json.loads((folder/'manifest.json').read_text())==cfg and digest(events)==windows['training'],
            'Inconsistent trajectory metadata')
    final=train.load_stage(folder,9,sig)
    active=memory.selection(order,8)
    snapshots={}
    for cut in windows['windows']:
        path=dest/'snapshots'/'loop'/f"restart-{BASE+cut['cut']:06d}.pt"
        require(sha(path)==cut['snapshot'],'Different retained state')
        tip=torch.load(path,map_location='cpu',weights_only=True)
        require(tip['g']==BASE+cut['cut'] and tip['signature']==sig
                and tip['records']==digest(events[:cut['cut']]),'Different retained trajectory')
        snapshots[cut['cut']]=tip
    memo=train.restore_memory(snapshots[200]['memory'])
    require(set(memo)=={(i,j) for i,keys in enumerate(active) for j in keys},'Wrong old tasks')
    record=dict(code=sha(__file__),finite=sha(finite.__file__),window=sha(finite_report.RECORD),
                signature=sig,training=digest(events),steps=[])
    require(windows['anchors']['source']==record['finite'],'Stale replay implementation')
    with lock(dest/'trajectory.lock'),load_backend(train.TAG) as backend:
        data=engine.train_data(train.TAG,backend)
        bank=model.Bank(backend)
        bank.install(initial)
        backend.model.train()
        w=bank.start(9)
        rng=torch.Generator(device=w.device).manual_seed(1010009)
        opt=SplitAdam(4,w)
        for j,(group,e) in enumerate(zip(plan[8]['groups'],events,strict=True)):
            ids=memory.sample(active,j)
            require(e['g']==BASE+j+1 and e['old_ids']==ids and digest(group)==e['batch']
                    and e['checks']==(j==0 or (j+1)%16==0),'Unexpected step or query')
            rows=[data[i][v] for i,v in group]
            indices=list(enumerate(ids))
            old=[data[i][v] for i,v in indices]
            refs=[memo[key] for key in indices]
            step=one_step(bank,w,opt,rows,old,refs,rng,e)
            record['steps'].append(dict(step,slots=positions(active,ids)))
            if j+1 in snapshots:
                check_tip(snapshots[j+1],w,opt,rng)
            if (j+1)%40==0:
                print('verified through',j+1,flush=True)
        same_endpoint(final,model.assemble(initial,bank,w))
        save_gz(dest/'trajectory.json.gz',record)
        print('verified all 1,600 steps and final factors',flush=True)


if __name__=='__main__':
    run()
