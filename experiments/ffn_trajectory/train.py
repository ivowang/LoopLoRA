"""Two independent optimizers per switch sharing the unchanged first three loops."""
import argparse
import json
import math
import time

import torch
from experiments.long_training_retention.catalog import digest, sha, require
from experiments.depth_reuse import ledger
from . import core
from .runtime import Frozen, TAGS, root, signature, jsonfile, write_json
from .features import Branch, inputs, make_prefix, projection

ARMS = ('final','trajectory')
LR = .001


def batches(plan,k):
    cuts = {stage:end for end,stage in plan.ends.items()}
    group = plan.batches[cuts[k-1]:cuts[k]]
    if not group or any(not b or any(t!=k-1 for t,_ in b) for b in group):
        raise ValueError('Unexpected task indices')
    return [[i for _,i in b] for b in group]


def parameters(payload,device,width=2048):
    arms, opts = {}, {}
    for name in ARMS:
        params = payload['choices'][name]
        v = torch.nn.Parameter(torch.zeros((*params['idx'].shape,width),device=device))
        arms[name] = Branch(params,payload['scale'],v)
        opts[name] = torch.optim.AdamW([v], lr=LR,weight_decay=0.,fused=v.is_cuda)
    return arms, opts


def step(net,rows,arms,opts):
    n = sum(len(row.target_ids) for row in rows)
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    losses = {name:[] for name in arms}
    for chunk in net.pieces(rows):
        b = net.batch(chunk)
        h,prev = make_prefix(net,b,arms)
        require(not h.requires_grad,'Frozen prefix unexpectedly differentiable')
        for name,branch in arms.items():
            loss = net.loss(b,branch.final(net,b,h,prev[name]))
            (loss/n).backward()
            losses[name].append(loss.detach())
            del loss
        del prev,h
    scores = {}
    for name,branch in arms.items():
        v = branch.v
        before = v.detach().clone()
        require(v.grad is not None,'Lost terminal gradient')
        norm = torch.nn.utils.clip_grad_norm_([v],1.,error_if_nonfinite=True)
        opts[name].step()
        scale = projection(v,branch.cost)
        with torch.no_grad():
            costs = core.energy(v,branch.cost)
            vals = torch.stack([torch.stack(losses[name]).sum()/n, norm, (v-before).norm(),
                                costs.mean(), costs.max(), (scale<1.).float().mean(), scale.min()])
        stats = dict(zip(('ce','norm','motion','avg_cost','peak_cost','projected','min_scale'),
                         vals.tolist(), strict=True))
        require(all(math.isfinite(x) for x in stats.values()) and stats['peak_cost']<=.10001,
                'Invalid training update')
        scores[name] = dict(stats, micro=len(losses[name]))
    return scores


def config(net,k,receipt,schedule):
    return dict(source=net.identity,stage=k,selection=receipt, schedule=ledger.SCHEDULE[net.tag],
                nominal_rows=256000,seed=101, lr=LR, batch_ids=digest(schedule), steps=len(schedule),
                version=signature('train','features','collect'), task=ledger.TASKS[net.tag][k-1],
                parameters=196608, depth=4, clip=1., cap=.1, torch=str(torch.__version__))


def save(path, payload):
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(path) as tmp:
        torch.save(payload,tmp)


def resume(directory,cfg,arms,opts):
    temp = directory/'resume.pt'
    if not temp.exists():
        return [], 0.
    obj = torch.load(temp,map_location='cpu',weights_only=True)
    require(obj['cfg']==cfg,'Checkpoint is from another run')
    for name,branch in arms.items():
        branch.v.detach().copy_(obj['params'][name])
        opts[name].load_state_dict(obj['opts'][name])
        require(int(opts[name].state[branch.v]['step'])==len(obj['events']), 'Stale optimizer')
    return obj['events'],obj['elapsed']


def train(net,k,check):
    tag=net.tag
    d = root()/tag/'train'/str(k)
    d.mkdir(parents=True,exist_ok=True)
    payload,receipt = inputs(net,k)
    schedule = batches(net.plan,k)
    cfg = config(net,k,receipt,schedule)
    if not check and (d/'complete.json').exists():
        done = jsonfile(d/'complete.json')
        require(done['config']==cfg and done['weights']==sha(d/'branches.pt')
                and done['events']==sha(d/'events.jsonl'),'Changed completed stage')
        print('verified',tag,k,flush=True)
        return
    parity = net.parity(k)
    arms,opts = parameters(payload,'cuda')
    require(all(a.v.numel()==cfg['parameters'] for a in arms.values()) and
            not any(p.requires_grad for p in net.backend.model.parameters()),'Unfrozen model')
    events, elapsed = ([],0.) if check else resume(d,cfg,arms,opts)
    require(len(events)<=len(schedule),'Resume past end')
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for j in range(len(events),len(schedule)):
        indices = schedule[j]
        rows = net.examples(k,indices)
        scores = step(net,rows,arms,opts)
        if not j:
            require(scores['final']['ce']==scores['trajectory']['ce'] and all(
                s['norm']>0 and s['motion']>0 for s in scores.values()), 'Invalid zero branch control')
        row = dict(step=j+1, batch=digest(indices), rows=len(rows),
                   tokens=sum(len(r.target_ids) for r in rows), scores=scores)
        events.append(row)
        n = len(events)
        if n%100==0 or n in (1,10,len(schedule)):
            current = elapsed+time.monotonic()-start
            print(tag,k,n,len(schedule),'seconds',round(current,2),'CE',
                  *[round(s['ce'],5) for s in scores.values()], 'peak_MiB',
                  torch.cuda.max_memory_allocated()//2**20,flush=True)
            if not check:
                save(d/'resume.pt',dict(cfg=cfg,events=events,elapsed=current,
                     params={m:a.v.detach().cpu() for m,a in arms.items()},
                     opts={m:opt.state_dict() for m,opt in opts.items()}))
                write_json(d/'progress.json',dict(config=cfg,elapsed=current,events=events))
        if check and n==2:
            return
    require(not check and all(int(opts[m].state[a.v]['step'])==len(schedule)
                              for m,a in arms.items()), 'Missing updates')
    require(all(p.grad is None for p in net.backend.model.parameters()), 'Backbone gradient')
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(d/'events.jsonl') as tmp:
        tmp.write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in events))
    save(d/'branches.pt',{m:a.export() for m,a in arms.items()})
    write_json(d/'complete.json',dict(config=cfg,events=sha(d/'events.jsonl'),weights=sha(d/'branches.pt'),
               parity=parity,seconds=elapsed+time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20))
    (d/'resume.pt').unlink(missing_ok=True)


if __name__=='__main__':
    from experiments.ouro_crg_full_sft.common import lock
    p = argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('stages',type=int,nargs='+')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    net = Frozen(args.tag)
    for k in args.stages:
        require(2<=k<=len(net.data),'Invalid stage')
        d = root()/args.tag/'train'/str(k)
        d.mkdir(parents=True,exist_ok=True)
        with lock(d/'run.lock'):
            train(net,k,args.check)
