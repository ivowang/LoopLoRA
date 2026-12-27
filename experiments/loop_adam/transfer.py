"""Frozen one-step comparisons. Never install these alternatives in a training job."""
import argparse
import json
import math
import random
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.loop_correction.learn import retain_layers
from experiments.loop_correction.prefix import load_backend
from experiments.loop_correction.train import write
from looplora.loop_adam import frame, rotate
from looplora.training import _autocast, pack_examples, target_logits
from . import optimizer, snapshots, train, proposals


def panel(stage,task,offset):
    require(1<=task<=stage<=10 and offset in (400,800,1200),'Wrong diagnostic panel')
    ids=list(range(256))
    random.Random(101000+100*stage+task).shuffle(ids)
    j=offset//400-1
    cut=(0,86,171,256)
    return ids[cut[j]:cut[j+1]]


def check_step(log,trial):
    require(log.keys()==trial.keys(),'Replay fields differ')
    for k in log:
        require(log[k]==trial[k],f'Replay mismatch {k}, journal {log[k]}, replica {trial[k]}')


def spectrum(a,c,ranks):
    """The padding of inactive InfLoRA coordinates never enters the reported eigenvalues."""
    P,R,D=a.shape
    require(len(ranks)==P==2*len(c) and sum(ranks)>0 and all(0<=r<=R for r in ranks),
            'Wrong Q/V layout')
    A=a.double()
    ca=(A.reshape(P//2,2*R,D) @ c.double()).view_as(A)
    K=ca @ A.mT
    K=((K+K.mT)*.5).cpu().numpy()
    energy=c.double().diagonal(dim1=-2,dim2=-1).sum(-1).repeat_interleave(2).cpu().numpy()
    require(np.isfinite(energy).all() and min(energy)>0,'Invalid covariance energy')
    blocks=[(i,np.linalg.eigvalsh(K[i,:r,:r])) for i,r in enumerate(ranks) if r]
    values=np.concatenate([ev for _,ev in blocks])
    ratio=np.concatenate([ev/energy[i] for i,ev in blocks])
    return dict(active=len(values),nonpositive=int((values<=0).sum()),
                minimum=float(values.min()),median=float(np.median(values)),
                maximum=float(values.max()),min_trace_ratio=float(ratio.min()),
                median_trace_ratio=float(np.median(ratio)),trace=float(values.sum()))


def geometry(s,g,u,t):
    """Descent velocity per radian of the movable component in each space."""
    cols=torch.cat([s[None],g[None],u]).flatten(1).double()
    gram=(cols@cols.T).cpu().numpy()
    try:
        if not np.isfinite(gram).all():
            raise ArithmeticError('Non-finite frame')
        B,p=frame(gram)
    except (ArithmeticError,np.linalg.LinAlgError):
        B,p=None,np.empty(0)
    rho=float(np.linalg.norm(p)) if B is not None else None
    t=t.double().flatten()
    tol=max(1e-15,1e-11*float(t.norm()))
    p=torch.as_tensor(p,device=u.device)
    s,g=cols[:2]
    def remove(x,n):
        return x-n*((n@x)/(n@n).clamp_min(1e-300))
    free=remove(s,g)
    full_radius=float(free.norm())
    local=None
    local_length=0.
    if len(p)>1 and rho>1e-10:
        E=torch.as_tensor(B.T,device=u.device)@cols[2:]
        projected=remove(E@t,p)@E
        local_length=float(projected.norm())
        if local_length>tol:
            local=(-rho/local_length)*projected
        else:
            local_length=0.
    whole=None
    full_length=0.
    if full_radius>1e-10:
        projected=remove(remove(t,g),free)
        full_length=float(projected.norm())
        if full_length>tol:
            whole=(-full_radius/full_length)*projected
        else:
            full_length=0.
    require(local_length<=full_length*(1+1e-5)+1e-10,'Invalid tangent nesting')
    info=dict(frame_ok=B is not None,rho=rho,rho_all=full_radius,
              slope_loop=rho*local_length if B is not None else None,
              slope_global=full_radius*full_length,
              tangent_fraction=local_length/full_length if B is not None and full_length else None)
    return local,whole,info


def matched(x,y,g,velocity,chord,notes=None):
    if notes is None:
        notes={}
    if not chord:
        return y
    if velocity is None:
        notes['unpaired_reason']='no_tangent'
        return None
    v=velocity.double().reshape_as(y)
    r=float(v.norm())
    if not r or chord>2*r*(1+1e-5):
        notes['unpaired_reason']='radius'
        return None
    g=g.double()
    s=(y-x).double()
    p=s-g*((g*s).sum()/g.square().sum().clamp_min(1e-300))
    angle=2*math.asin(min(1,chord/(2*r)))
    z=(y.double()+p*(math.cos(angle)-1)+v*math.sin(angle)).to(y)
    err=max(abs(float((z-x).double().norm()/s.norm())-1),
            abs(float((g*(z-y)).sum()/(s.norm()*g.norm()).clamp_min(1e-300))),
            abs(float((z-y).double().norm())-chord)/float(s.norm()))
    notes['construction_error']=err
    if err>2.e-5:
        notes['unpaired_reason']='rounding'
        return None
    return z


def verdict(x,y,g,z,change):
    """Keep raw proposals separate from those passing the common finite-step checks."""
    if z is None:
        return dict(reason='unpaired',accepted=False,chord=None)
    e=(z-y)
    s=(y-x).double().flatten()
    actual=(z-x).double().flatten()
    g=g.double().flatten()
    chord=float(e.double().norm())
    if not chord:
        return dict(reason='unchanged',accepted=False,chord=0.)
    radius=float(s.norm())
    err=abs(float(actual.norm())/max(radius,1.e-30)-1.)
    gain_err=float(abs((actual-s)@g))/max(float(g.norm())*radius,1.e-30)
    risk=float(change(y,e))
    require(all(math.isfinite(v) for v in (err,gain_err,risk,chord)),'Non-finite diagnostic')
    if g@s>=0:
        reason='non_descent'
    elif g@actual>=0 or max(err,gain_err)>1.e-5:
        reason='constraint'
    elif risk>=0:
        reason='proxy'
    else:
        reason='accepted'
    return dict(reason=reason,accepted=reason=='accepted',chord=chord,change=risk,
                norm_error=err,gain_error=gain_err)


def _measure(rep,theta,rows,*,gradient=False,train_batch=False):
    """Use the training batch reduction for train, equal-question CE on held-out panels."""
    rep.install(theta)
    e=rep.e
    losses=[]
    grad=torch.zeros_like(theta) if gradient else None
    width=len(rows) if train_batch else 12
    for i in range(0,len(rows),width):
        group=rows[i:i+width]
        batch=pack_examples(group,e.backend.tokenizer.pad_token_id,rep.device)
        lengths=[len(r.target_ids) for r in group]
        with torch.set_grad_enabled(gradient),retain_layers(e.backend.model.model.layers,batch.ids.numel(),train.RETAIN):
            with _autocast(e.bank,rep.device):
                logits,labels=target_logits(e.backend,batch,4)
                tokens=F.cross_entropy(logits.float(),labels,reduction='none')
            require(sum(lengths)==len(labels),'Missing token losses')
            if gradient:
                weights=tokens.new_tensor([1/(L*len(rows)) for L in lengths for _ in range(L)])
                deriv=torch.autograd.grad((tokens*weights).sum(),rep.params)
                grad.add_(rep.pack(deriv))
        if train_batch:
            return float(tokens.detach().mean()),None
        losses.extend(float(part.mean()) for part in tokens.detach().cpu().split(lengths))
        del logits,tokens
    return float(np.mean(losses)),grad


def _project(grad,velocities):
    return {name:float(-(grad.flatten().double()@v)) if v is not None else None
            for name,v in velocities.items()}


def _compare(rep,rows,states,velocities,is_current):
    before=None
    if is_current:
        _,entry_grad=_measure(rep,states['before'],rows,gradient=True)
        before=_project(entry_grad,velocities)
    grad_ce,b=_measure(rep,states['adam'],rows,gradient=True)
    after=_project(b,velocities)
    adam,_=_measure(rep,states['adam'],rows)
    losses={'adam':adam}
    memo={id(states['adam']):adam}
    for name,w in states.items():
        if name in ('before','adam') or w is None:
            continue
        if id(w) not in memo:
            memo[id(w)]=_measure(rep,w,rows)[0]
        losses[name]=memo[id(w)]
    return dict(ce=losses,slopes=after,entry_slopes=before,grad_ce=grad_ce)


def probe(e,trainer,group,rows,stage,offset,logged,dev,dest=None):
    capture={}
    def observe(x,y,g,u,response):
        change=response.change
        def remember(point,delta):
            capture['raw']=point+delta
            return change(point,delta)
        with patch.object(response,'change',remember):
            z,stats=rotate(x,y,g,u,response)
        capture.update(x=x,y=y,g=g,u=u,response=response,z=z)
        return z,stats
    with patch.object(optimizer,'rotate',observe):
        action=train.native_step(e,rows,trainer)
    action.update(batch=digest(group),rows=len(rows),g=1600*(stage-1)+offset+1,stage=stage)
    check_step(logged,action)
    x,y,g,u,proxy,z=(capture[k] for k in ('x','y','g','u','response','z'))
    h=proxy.gradient(y)
    local,whole,info=geometry(y-x,g,u,h)
    raw=capture.get('raw',y)
    if action['accepted']:
        require(torch.equal(raw,z),'Accepted proposal mismatch')
        raw=z
    original=verdict(x,y,g,raw,proxy.change)
    require(original['accepted']==action['accepted'],'Replay acceptance mismatch')
    chord=original['chord']
    notes={}
    same=matched(x,y,g,whole,chord,notes)
    paired=dict(verdict(x,y,g,same,proxy.change),**notes)
    other,global_info=rotate(x,y,g,None,proxy)
    rep=trainer.rep
    require(torch.equal(rep.values(),z),'Different parameter write')
    velocities={'loop':local,'global':whole}
    states=dict(before=x,adam=y,loop=z,raw_loop=raw,global_free=other,equal_chord=same)
    artifacts=proposals.freeze(dest,states,rep.ranks,rep.fixed()) if dest is not None else None
    current={key:_measure(rep,w,rows,train_batch=True)[0] for key,w in states.items() if w is not None}
    require(math.isclose(action['ce'],current['before'],rel_tol=2e-5,abs_tol=1e-6),'Changed training CE')
    panels=[]
    for i in range(1,stage+1):
        ids=panel(stage,i,offset)
        observed=_compare(rep,[dev[i-1][j] for j in ids],states,velocities,i==stage)
        panels.append(dict(task=i,indices=ids,**observed))
    spectrum_info=(spectrum(rep.fixed(),trainer.history.c,rep.ranks) if not e.mixed else None)
    return dict(current=current,panels=panels,geometry=info,actual=action,global_free=global_info,
                original=original,matched=paired,replay_sha256=snapshots._digest(z.cpu()),updates=artifacts,
                spectrum=spectrum_info)


def run(arm,only=None):
    from experiments.inflora_scaling import engine,protocol
    folder=train.root()/arm
    snap=train.root()/'snapshots'/arm
    out=train.root()/'transfer'/arm
    cfg=json.loads((folder/'manifest.json').read_text())
    host=arm.split('-')[0]
    plan=protocol.plan(train.TAG,train.N)
    require(cfg==train.configuration(host,'loop',plan.key,engine.identity(train.TAG)),'Source drift')
    signature=digest(cfg)
    wanted=snapshots.steps() if only is None else only
    require(set(wanted)<=set(snapshots.steps()),'Only prespecified states')
    events=train.records(folder/'events.jsonl',0,max(wanted)+1)
    with load_backend(train.TAG) as backend:
        e=engine.Learner(train.TAG,backend,mixed=host=='lora')
        require(getattr(backend.model.config,'attention_dropout',0.)==0 and
                not any(m.p for m in backend.model.modules() if isinstance(m,torch.nn.Dropout)),
                'Stochastic forward incompatible with frozen comparisons')
        train_data=engine.train_data(train.TAG,backend)
        dev=[engine.encoded(backend.tokenizer,col) for col in protocol.inputs(train.TAG,'dev')]
        for g in wanted:
            start=time.monotonic()
            k=g//1600+1
            record=json.loads((snap/f'state-{g}.json').read_text())
            require(record['source']==digest(events[:g]),'Snapshot and journal disagree')
            identity=dict(arm=arm,signature=signature,step=g+1,stage=k,offset=g%1600,
                          source=record,event=digest(events[g]),verifier=sha(__file__))
            output=out/f'step-{g+1}.json'
            if output.is_file():
                cached=json.loads(output.read_text())
                require(cached['identity']==identity,'Stale probe')
                check_step(events[g],cached['result']['actual'])
                proposals.load(output.with_suffix('.pt'),cached['result']['updates'],
                               cached['result']['replay_sha256'],arm)
                continue
            state=snapshots.restore(snap,g,signature)
            e.restore(state['native'])
            trainer=optimizer.Trainer(e,'loop',folder,state['custom'])
            trainer.begin(k)
            del state
            batch=plan.batches[g]
            rows=[train_data[i][j] for i,j in batch]
            result=probe(e,trainer,batch,rows,k,g%1600,events[g],dev,output.with_suffix('.pt'))
            write(output,dict(identity=identity,result=result,elapsed=time.monotonic()-start))
            print(arm,g+1,'checked',round(time.monotonic()-start,2),flush=True)
            del trainer


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',choices=('lora-loop','inflora-loop'))
    cli.add_argument('--only',type=int,nargs='+')
    run(**vars(cli.parse_args()))
