"""Measure adjacent vectors on independent, read-only copies of the last 400 updates."""
import argparse
import json
from pathlib import Path

import torch

from experiments.lgr.metrics import require, digest
from . import adjacent, train
from .report import HERE, read, verified_events


def snapshot_step(opt,values,step):
    proposed=[]
    def observe(*args):
        proposed.append(values())
    with opt.register_step_post_hook(observe):
        result=step()
    require(len(proposed)==1,'Expected one Adam proposal per training step')
    return result,proposed[0]


@torch.no_grad()
def measure(g,before,proposal,after,previous):
    actual=(after.double()-before.double()).flatten()
    native=(proposal.double()-before.double()).flatten()
    result=dict(g=g,length=float(actual.norm()),adam=float(native.norm()),dot=float(actual@native),
                prev=None if previous is None else float(actual@previous[0]),
                prev_adam=None if previous is None else float(native@previous[1]))
    return result,(actual,native)


def replay(arm):
    from experiments.inflora_scaling import engine, protocol
    from . import optimizer
    host,mode=arm.split('-')
    plain=host=='lora'
    folder=train.root()/arm
    target=train.root()/'adjacent'/(arm+'.json')
    body=read(HERE/'records'/(arm+'.json.gz'))
    tr=body['training']
    plan=protocol.plan(train.TAG,train.N)
    cfg=train.configuration(host,mode,plan.key,engine.identity(train.TAG))
    sig=digest(cfg)
    require(cfg==tr['manifest']==json.loads((folder/'manifest.json').read_bytes()),'Changed program or course')
    events=verified_events(HERE/'records',arm,tr)
    require(events==train.records(folder/'events.jsonl',0,adjacent.END),'Different training journal')
    last=tr['stages'][-1]
    restart=folder/f'restart-{adjacent.START:06}.pt'
    checksum=train.sha(restart)
    require(train.sha(folder/'stage-10.pt')==last['weights'],'Wrong endpoint file')
    if target.exists():
        raw=json.loads(target.read_bytes())
        require(raw['restart']==checksum,'Different restart')
        adjacent.verify(raw,arm,body,events)
        print(arm,'verified existing replay')
        return
    state=torch.load(restart,weights_only=True,map_location='cpu')
    require(state['signature']==sig and state['g']==adjacent.START and
            state['records']==digest(events[:adjacent.START]),'Restart does not match the prefix')
    with train.load_backend(train.TAG) as backend:
        data=engine.train_data(train.TAG,backend)
        e=engine.Learner(train.TAG,backend,mixed=plain)
        e.restore(state['native'])
        require(e.opt is not None and e.stage==(1 if plain else 10),'Wrong active task')
        trainer=None
        if mode!='adam':
            trainer=optimizer.Trainer(e,mode,folder,state['custom'])
            trainer.begin(10)
        del state
        layout=optimizer.Layout(e)
        start=before=layout.values()
        previous=None
        steps=[]
        for g in range(adjacent.START+1,adjacent.END+1):
            group=plan.batches[g-1]
            rows=[data[i][j] for i,j in group]
            stats,proposal=snapshot_step(e.opt,layout.values,lambda:train.native_step(e,rows,trainer))
            trial=dict(g=g,stage=10,rows=len(rows),batch=digest(group),**stats)
            require(events[g-1]==trial,f'Replay mismatch at step {g}')
            after=layout.values()
            row,previous=measure(g,before,proposal,after,previous)
            steps.append(row)
            before=after
            if g%50==0:
                print(arm,g,'verified')
        distance=float((before.double()-start.double()).norm())
        if not plain:
            # Folding the active branch is the only part of finish() affecting
            # the factors. No need to recalibrate an unused future memory.
            e.bank.finish_task()
        e.check_base()
        factors=digest(engine.fingerprints(e.weights(),plain))
        raw=dict(arm=arm,signature=sig,restart=checksum,prefix=digest(events[:adjacent.START]),
                 tail=digest(events[adjacent.START:]),factors=factors,weights=last['weights'],
                 program=train.sha(Path(__file__)),distance=distance,steps=steps)
        raw=adjacent.seal(raw)
        result=adjacent.verify(raw,arm,body,events)
        train.write(target,raw)
        print(arm,result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('host',choices=train.HOSTS)
    args=cli.parse_args()
    for name in adjacent.ARMS:
        if name.split('-')[0]==args.host:
            replay(name)
            torch.cuda.empty_cache()
