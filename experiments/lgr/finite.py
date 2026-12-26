"""Replay verified LGR states, measuring finite proposals without changing a trajectory."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import lru_cache
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.loop_correction.prefix import load_backend
from looplora.lgr import Calls, SplitAdam, combine, project_response
from . import train, model, memory
from .optim import candidate

CUTS = (200,600,1000,1400)
LENGTH = 16
N = 256000
PREFIX = 12800
MODES = ('loop','tied','loop-sep','tied-sep','adam')


def retain(folder,dest):
    """Preserve a committed tip before the trainer rotates restart files."""
    tip = json.loads((folder/'tip.json').read_text())
    require(tip['g']-PREFIX in CUTS and tip['file']==f"restart-{tip['g']:06d}.pt","Different replay cut")
    source = folder/tip['file']
    dest.mkdir(exist_ok=True,parents=True)
    snapshot = dest/source.name
    require(sha(source)==tip['sha'], "Changed restart")
    if not snapshot.exists():
        snapshot.hardlink_to(source)
    require(sha(snapshot)==tip['sha'], "Changed retained restart")
    train.write(snapshot.with_suffix('.json'),tip)


@lru_cache(maxsize=9)
def _order(i):
    r = list(range(256))
    random.Random(10100000+i).shuffle(r)
    return r


def dev_index(slot):
    require(0 <= slot < 64,"Unexpected dev row")
    return [(i,_order(i)[slot]) for i in range(8)] + [(8,j) for j in _order(8)[4*slot:4*slot+4]]


@contextmanager
def impulse(bank,w,proposal,n,d):
    require(1 <= d <= 4,"Wrong intervention position")
    with bank.activate(w,n) as all_calls, Calls(proposal,4,n) as changed:
        all_calls.parts[d-1] = changed.parts[d-1]
        yield


def drift(before,after):
    out = dict(exact_linear=[],exact_square=[],observed=[])
    for r,y in zip(before,after,strict=True):
        diff = y.double()-r.double()
        out["exact_linear"].append(float(2*(r.double()*diff).sum()))
        out["exact_square"].append(float(diff.square().sum()))
        out["observed"].append(float(y.square().sum()))
    return out


def cross(before,after,single):
    require(len(single)==4, "Need one response per call")
    out = dict(joint=[],separate=[],remainder=[])
    for r,y,*responses in zip(before,after,*single,strict=True):
        ds = torch.stack(responses).double()-r.double()
        linearized = ds.sum(0)
        out["joint"].append(float(linearized.square().sum()))
        out["separate"].append(float(ds.square().sum()))
        out["remainder"].append(float((y.double()-r.double()-linearized).square().sum()))
    return out


def verify(original,replica):
    for key in ('g','ce','gain','tied_gain','risk','predicted','motion','scale',
                'alpha','norm','radius','raw_gain','solver_fallback','checks'):
        require(np.shape(original[key])==np.shape(replica[key])
                and np.allclose(original[key],replica[key],atol=1.e-8,rtol=1.e-6),
                f"Replay mismatch at {original['g']} in {key}")


@torch.no_grad()
def vectors(bank,w,rows,refs,only=None):
    ctx = impulse(bank,w,*only) if only is not None else bank.activate(w,len(rows))
    with ctx:
        return model._vectors(bank,rows,refs)


@torch.no_grad()
def evaluate_ce(bank,w,rows,dev):
    with bank.activate(w):
        logits,labels = bank.logits(bank.pack(rows))
        if not dev:
            return float(F.cross_entropy(logits.float(),labels,reduction='sum')/len(labels))
        losses = F.cross_entropy(logits.float(),labels,reduction='none')
        return np.array([float(v.mean()) for v in losses.split([len(r.target_ids) for r in rows])])


def proposals(steps,grad,cost,h,probe):
    result = {}
    total = steps.sum(0,keepdim=True)
    for arm in MODES[:-1]:
        u = total if arm.startswith("tied") else steps
        result[arm] = candidate(u,grad,cost,h,probe,train.EPS,arm.endswith("-sep"))
    result['adam'] = (total[0].float(),dict(gain=float(-total[0]@grad.double())))
    require(abs(result['loop'][1]['tied_gain']-result['tied'][1]['gain'])<1.e-7 and
            abs(result['loop-sep'][1]['tied_gain']-result['tied-sep'][1]['gain'])<1.e-7,
            "Different tied counterfactual")
    return result


@torch.no_grad()
def game(steps,grad,cost,h,probe,chosen):
    """Freeze the full physical basis, including the common repair column, for subset solves."""
    total = steps.double().sum(0)
    repair = -h.sum((0,1)).double()
    radius = total.norm()
    basis = torch.cat((total[None],steps.double()[:-1],
                       (repair*(radius/repair.norm().clamp_min(1.e-30)))[None]))
    linear,z = project_response(basis,h,probe)
    response = z.sum(1,keepdim=True)
    return dict(gram=(basis@basis.T).tolist(),gain=(-(basis@grad.double())).tolist(),
                linear=linear.tolist(),quad=(response.mT@response).tolist(),
                limits=(train.EPS-cost.double()).clamp_min(0).tolist(),
                radius=float(radius),chosen=chosen)


@torch.no_grad()
def anchor_risks(bank,state,data,memo):
    """Hold the entire cache fixed. Read the committed model with no active branch."""
    bank.install(state)
    groups=[]
    for i in range(8):
        ids=sorted(j for task,j in memo if task==i)
        require(len(ids)==32,"Wrong memory size")
        values=[]
        for a in range(0,len(ids),8):
            js=ids[a:a+8]
            v=model._vectors(bank,[data[i][j] for j in js],[memo[i,j] for j in js])
            values.extend(float(x.square().sum()) for x in v)
        groups.append(values)
    return groups


@torch.no_grad()
def measure(bank,w,rows,old,refs,dev,ce,cost,choices,h,probe):
    r = vectors(bank,w,old,refs)
    require(torch.allclose(torch.stack([v.square().sum() for v in r]),cost,atol=1.e-8,rtol=1.e-6),
            "Forward and backward risk differ")
    ce0 = evaluate_ce(bank,w,rows,False)
    require(abs(ce-ce0)<1.e-6, "Different forward-only task loss")
    dev0 = evaluate_ce(bank,w,dev,True)
    updates = torch.stack([choices[v][0] for v in MODES])
    lin,z = project_response(updates,h,probe)
    j,s = z.sum(1).square(),z.square().sum(1)
    out = {}
    for pos,name in enumerate(MODES):
        move,info = choices[name]
        new = w+move.view_as(w)
        post = vectors(bank,new,old,refs)
        cur = drift(r,post)
        if name in ('loop','tied'):
            single = [vectors(bank,w,old,refs,(new,len(old),d)) for d in range(1,5)]
            cur.update(cross(r,post,single))
        if torch.equal(new,w):
            after,dev1 = ce0,dev0
        else:
            after = evaluate_ce(bank,new,rows,False)
            dev1 = evaluate_ce(bank,new,dev,True)
        quad = s if name.endswith('-sep') else j
        cur.update(gain=info["gain"],linear=lin[:,pos].tolist(),square=quad[:,pos].tolist(),
                   solver_fallback=info.get("solver_fallback",0),actual=ce0-after,
                   dev_decrease=(dev0-dev1).tolist(),motion=float((new-w).norm()))
        if name!='adam':
            predicted = np.asarray(cost.tolist())+cur["linear"]+np.asarray(cur["square"])
            require(np.allclose(predicted,info['predicted'],rtol=1.e-5,atol=2.e-6), "Wrong risk decomposition")
        out[name] = cur
    return out


def replay(bank,tip,events,groups,order,train_data,dev_data,cut):
    w = tip['w'].to(bank.device)
    rng = torch.Generator(device=bank.device).set_state(tip['rng'])
    opt = SplitAdam(4,w,tip['opt'])
    require(opt.t==cut and tip['completed']==8, "Wrong stage restart")
    memo = train.restore_memory(tip['memory'])
    active = memory.selection(order,8)
    out = []
    for j in range(cut,cut+LENGTH):
        old_ids = list(enumerate(memory.sample(active,j)))
        old = [train_data[i][v] for i,v in old_ids]
        refs = [memo[x] for x in old_ids]
        rows = [train_data[i][v] for i,v in groups[j]]
        rec = events[j]
        require(rec['batch']==digest(groups[j]) and rec['old_ids']==[v for _,v in old_ids],
                "Different training probes or batch")
        raw,ce = model.loss_grad(bank,w,rows,False,train.RETAIN)
        grad = combine(raw,'loop')
        cost,h,probe = model.old_response(bank,w,old,refs,rng,train.RETAIN)
        steps,norm = opt.update(grad)
        choices = proposals(steps,grad.sum(0),cost,h,probe)
        move,info = choices["loop"]
        scale = 1.
        if rec['checks']:
            for scale in (1.,.5,.25,.125,0.):
                seen = model.measure(bank,w+move.view_as(w)*scale,old,refs) if scale else cost
                if (seen <= cost.clamp_min(train.EPS)+1.e-6).all():
                    break
            require(np.allclose(seen.tolist(),rec['measured'],atol=1.e-8,rtol=1.e-6),"Changed check")
        updated = w+move.view_as(w)*scale
        g = PREFIX+j+1
        verify(rec,dict(info,g=g,ce=ce,norm=float(norm),motion=float((updated-w).norm()),scale=scale,
                        checks=(j+1)%16==0))
        slot = LENGTH*CUTS.index(cut)+(j-cut)
        dev = [dev_data[i][v] for i,v in dev_index(slot)]
        measures = measure(bank,w,rows,old,refs,dev,ce,cost,choices,h,probe)
        out.append(dict(g=g,cut=cut,slot=slot,ce=ce,risk=cost.tolist(),updates=measures,scale=scale,
                        checked=rec['checks'],exact=digest(rec),
                        game=game(steps,grad.sum(0),cost,h,probe,info['gain'])))
        w = updated
        print(g,'verified finite responses',flush=True)
    return out


def run(cuts):
    from experiments.inflora_scaling import engine, protocol
    work = train.get_work("fork","loop",N)
    cfg = json.loads((work/'manifest.json').read_text())
    schedule,order,key = train.curriculum(N)
    initial,_,source = train.opening('fork',N)
    require(cfg==train.specification("fork","loop",N,source,key,engine.identity(train.TAG)),
            "Different training recipe")
    base = train.root()/'diagnostic'
    with load_backend(train.TAG) as backend:
        train_data = engine.train_data(train.TAG,backend)
        dev_data = [engine.encoded(backend.tokenizer,raw) for raw in protocol.inputs(train.TAG,'dev')[:9]]
        bank = model.Bank(backend)
        bank.install(initial)
        backend.model.train()
        for c in cuts:
            snapshot = base/'snapshots'/'loop'/f'restart-{PREFIX+c:06d}.pt'
            receipt = json.loads(snapshot.with_suffix('.json').read_text())
            require(receipt==dict(signature=digest(cfg),g=PREFIX+c,sha=sha(snapshot),file=snapshot.name),
                    "Retained cut changed")
            tip = torch.load(snapshot,weights_only=True,map_location='cpu')
            events = train.records(work/'events.jsonl',PREFIX,PREFIX+c+LENGTH)
            require(tip['signature']==digest(cfg) and tip['records']==digest(events[:c])
                    and tip['g']==PREFIX+c,"Mismatch between cut and log")
            torch.cuda.reset_peak_memory_stats()
            results = replay(bank,tip,events,schedule[8]['groups'],order,train_data,dev_data,c)
            train.write(base/f'window-{c}.json',dict(signature=digest(cfg),snapshot=sha(snapshot),
                        source=sha(__file__),cut=c,steps=results,peak=torch.cuda.max_memory_allocated()))
        if (work/'complete.json').is_file():
            backend.model.eval()
            memo=train.restore_memory(tip['memory'])
            final=train.load_stage(work,9,digest(cfg))
            train.write(base/'anchors.json',dict(signature=digest(cfg),source=sha(__file__),
                        before=anchor_risks(bank,initial,train_data,memo),
                        after=anchor_risks(bank,final,train_data,memo)))


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--cuts',nargs='+',type=int,choices=CUTS,default=CUTS)
    cli.add_argument('--retain',action='store_true')
    args = cli.parse_args()
    if args.retain:
        retain(train.get_work('fork','loop',N),train.root()/'diagnostic'/'snapshots'/'loop')
    else:
        run(args.cuts)
