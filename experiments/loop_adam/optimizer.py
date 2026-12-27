"""Attach matched optimizers to native Ouro LoRA and InfLoRA learners."""
from contextlib import contextmanager, ExitStack
import math
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looplora.loop_adam import directions, rotate
from looplora.loop_adam_history import History, Response
from looplora.training import _autocast, pack_examples, target_logits


class Layout:
    """Pack Q/V coordinates in parameter order. Pad only inactive InfLoRA ranks."""
    def __init__(self,e):
        self.e=e
        self.params=[]
        self.coords=[]
        self.ranks=[]
        for i,layer in enumerate(e.layers.values()):
            if e.mixed:
                branch,=layer.parts['all'].branches
                self.ranks.append(len(branch.a))
                self.params.extend([branch.a,branch.b])
                self.coords.extend([(i,0),(i,1)])
            else:
                self.ranks.append(layer.active_rank)
                if layer.active_rank:
                    self.params.append(layer.output_factor)
                    self.coords.append((i,0))
        if list(map(id,self.params))!=list(map(id,e.params)) or not self.params:
            raise ValueError('Unexpected parameter order')
        self.d=self.params[0].shape[1 if e.mixed else 0]
        self.rank=max(self.ranks)
        self.shape=(len(self.ranks),1+int(e.mixed),self.rank*self.d)
        self.full=all(r==self.rank for r in self.ranks)
        self.device=self.params[0].device

    def fixed(self):
        if self.e.mixed:
            return None
        return torch.stack([F.pad(layer.input_factor,(0,0,0,self.rank-r))
                            for r,layer in zip(self.ranks,self.e.layers.values(),strict=True)])

    def pack(self,items):
        if self.full:
            if self.e.mixed:
                return torch.stack([p.reshape(-1) for p in items]).view(self.shape)
            return torch.stack(items).view(self.shape)
        t=items[0].new_zeros(self.shape)
        for item,(i,j) in zip(items,self.coords,strict=True):
            t[i,j].view(self.d,self.rank)[:,:self.ranks[i]]=item
        return t

    def unpack(self,t):
        if tuple(t.shape)!=self.shape:
            raise ValueError('Changed adapter shape')
        if self.full:
            return [v.view_as(p) for p,v in zip(self.params,t.flatten(0,1).unbind(),strict=True)]
        return [t[i,j].view(self.d,self.rank)[:,:self.ranks[i]] for i,j in self.coords]

    def grad(self):
        return self.pack([p.grad for p in self.params])

    @torch.no_grad()
    def values(self):
        return self.pack(self.params)

    @torch.no_grad()
    def install(self,t):
        torch._foreach_copy_(self.params,self.unpack(t))


@contextmanager
def capture(layout):
    """A view per parameter use taps a VJP while retaining native tied .grad."""
    e=layout.e
    gradients={}
    packed=e.params[0].new_empty((4,*layout.shape))

    def tap(param):
        key=e.backend.step-1,id(param)
        if not 0<=key[0]<4:
            raise ValueError('Invalid physical call index')
        def record(g):
            if key in gradients:
                raise ArithmeticError('Repeated VJP on one call')
            gradients[key]=g.detach()
        view=param.view_as(param)
        view.register_hook(record)
        return view

    with ExitStack() as stack:
        for layer in e.layers.values():
            if e.mixed:
                part=layer.parts['all']
                pair,=part.branches
                stack.enter_context(patch.object(part,'_factors',lambda pair=pair:(tap(pair.a),tap(pair.b))))
            elif layer.active_rank:
                stack.enter_context(patch.object(layer,'_active_output_factor',
                                                 lambda layer=layer:tap(layer.output_factor)))
        yield packed
    if len(gradients)!=4*len(e.params):
        raise ArithmeticError('Missing call contribution')
    for d in range(4):
        packed[d]=layout.pack([gradients[d,id(p)] for p in e.params])


def segments(n):
    if n<4:
        raise ValueError('Need four nonempty sample groups')
    return [n//4+int(j<n%4) for j in range(4)]


def positions(mask,questions):
    """Square-root weights for equal questions and equal calls, ignoring padding."""
    return (mask.float()/(mask.sum(1,keepdim=True)*questions*4)).sqrt()


class _Collector:
    def __init__(self,e,n,d,device):
        self.e=e
        self.n=n
        self.c=torch.zeros(len(e.layers)//2,d,d,device=device)
        self.total=self.seen=0
        self.pending=None
        self.calls=set()

    def reset(self,mask):
        if self.pending is not None or (self.seen and len(self.calls)!=4*len(self.c)):
            raise ValueError('Incomplete calibration calls')
        self.weight=positions(mask,self.n)
        self.total+=4*int(mask.sum())
        self.seen+=len(mask)
        self.calls.clear()

    def collect(self,i,x):
        key=i//2,self.e.backend.step
        if i%2==0:
            if self.pending is not None or key in self.calls or not 1<=key[1]<=4:
                raise ValueError('Out-of-order Q input')
            self.pending=(key,x)
            return
        if self.pending is None or self.pending[0]!=key or self.pending[1] is not x:
            raise ValueError('Q/V inputs are not identical')
        self.calls.add(key)
        self.pending=None
        with torch.autocast(device_type=x.device.type,enabled=False):
            if x.shape[:-1]!=self.weight.shape:
                raise ValueError('Input mask shape mismatch')
            z=(x.float()*self.weight.unsqueeze(-1)).flatten(0,1)
            self.c[key[0]].addmm_(z.T,z)

    def result(self):
        if self.pending is not None or self.seen!=self.n or len(self.calls)!=4*len(self.c):
            raise ValueError('Missing input observations')
        return self.c


@contextmanager
def moments(e,n,d,device):
    c=_Collector(e,n,d,device)
    with ExitStack() as stack:
        for i,(key,layer) in enumerate(e.layers.items()):
            if key != 'core.{}.{}_proj'.format(i//2,'qv'[i%2]):
                raise ValueError('Unexpected Q/V order')
            handle=layer.register_forward_pre_hook(lambda module,args,i=i:c.collect(i,args[0]))
            stack.callback(handle.remove)
        yield c


@torch.no_grad()
def committed(e,d,device):
    """FP32 adapter increment only, with all submitted branches and no BF16 base."""
    out=torch.zeros(len(e.layers),d,d,device=device)
    for mat,layer in zip(out,e.layers.values(),strict=True):
        if e.mixed:
            part,=layer.parts['all'].branches
            mat.addmm_(part.b,part.a)
        else:
            for a,b in layer.updates:
                mat.addmm_(b.to(device),a.to(device))
    return out


@torch.no_grad()
def calibrate(e,rows,d,device):
    model=e.backend.model
    old=model.training
    try:
        model.eval()
        e.bank.set_folded(True)
        with torch.random.fork_rng(devices=[device]), moments(e,len(rows),d,device) as c:
            for i in range(0,len(rows),16):
                group=rows[i:i+16]
                batch=pack_examples(group,e.backend.tokenizer.pad_token_id,device)
                c.reset(batch.attention)
                with _autocast(e.bank,device):
                    e.backend.hidden(batch.ids,batch.attention,4)
            if c.total!=4*sum(len(r.ids) for r in rows):
                raise ArithmeticError('Incomplete token statistics')
            return c.result(),c.total
    finally:
        e.bank.set_folded(False)
        model.train(old)


def _batch_step(rep,rows,penalty=None):
    """Same native loss, with four independent row VJPs or a history gradient."""
    e=rep.e
    e.opt.zero_grad(set_to_none=True)
    batch=pack_examples(rows,e.backend.tokenizer.pad_token_id,rep.device)
    count=sum(len(row.target_ids) for row in rows)
    with _autocast(e.bank,rep.device):
        logits,targets=target_logits(e.backend,batch,4)
        loss=F.cross_entropy(logits.float(),targets,reduction='sum')
    objective=loss/count
    raw=None
    if penalty is None:
        # Use the very same forward, token weighting and native backward. In
        # particular, no change in the BF16 GEMM shapes or the attention mask.
        incoming,=torch.autograd.grad(objective,logits,retain_graph=True)
        parts=[]
        row=offset=0
        for size in segments(len(rows)):
            n=sum(len(x.target_ids) for x in rows[row:row+size])
            grads=torch.autograd.grad(logits[offset:offset+n],rep.params,
                                      grad_outputs=incoming[offset:offset+n],retain_graph=True)
            parts.append(rep.pack(grads))
            row+=size
            offset+=n
        if offset!=count:
            raise ArithmeticError('Missing sample targets')
        raw=torch.stack(parts)
    objective.backward()
    if penalty is not None:
        torch._foreach_add_([p.grad for p in rep.params],rep.unpack(penalty))
    norm=torch.nn.utils.clip_grad_norm_(rep.params,1.,error_if_nonfinite=True)
    e.opt.step()
    return dict(ce=float(loss.detach())/count,norm=float(norm),tokens=count,micro=1),raw


class Trainer:
    def __init__(self,e,mode,folder,state=None):
        if mode not in ('loop','sample','global','penalty'):
            raise ValueError('Unknown controller')
        self.e,self.mode=e,mode
        self.device=next(e.backend.model.parameters()).device
        self.history=History()
        self.m=None
        if state is not None:
            if state['mode']!=mode or state['keys']!=list(e.layers):
                raise ValueError('Changed optimizer layout')
            self.history=History.load(state['history'],self.device)
            if state['m'] is not None:
                self.m=state['m'].to(self.device)

    def state(self):
        return dict(mode=self.mode, keys=list(self.e.layers), history=self.history.state(),
                    m=None if self.m is None else self.m.cpu())

    def begin(self,k):
        if self.history.count!=k-1:
            raise ValueError('Wrong number of historical anchors')
        self.k=k
        self.rep=rep=Layout(self.e)
        self.iteration=0
        opt=self.e.opt
        group,=opt.param_groups
        if (group['betas']!=(.9,.999) or group['eps']!=1e-8 or group['weight_decay'] or not group['fused']):
            raise ValueError('Unsupported native AdamW')
        if opt.state:
            self.iteration=int(opt.state[rep.params[0]]['step'])
        self.lr=group['lr']
        if self.mode in ('loop','sample'):
            if self.m is None:
                if self.iteration:
                    raise ValueError('Lost continuous call moments')
                self.m=torch.zeros(4,*rep.shape,device=rep.device)
            if self.m.shape!=(4,*rep.shape):
                raise ValueError('Changed call layout')
        self.response=Response(self.history,rep.fixed(),
                committed(self.e,rep.d,rep.device) if self.history.count and not self.e.mixed else None)
        self.scale=1. if not self.history.count else max(float(self.history.b.sum()),1e-12)
        self.spectrum={}
        if self.response.gram is not None:
            eig=torch.linalg.eigvalsh(self.response.gram.double()).cpu()
            self.spectrum=dict(gram_min=float(eig.min()),gram_max=float(eig.max()),
                               gram_trace=float(eig.sum()),gram_median=float(eig.median()))

    def step(self,rows):
        rep=self.rep
        old=rep.values()
        self.iteration+=1
        raw=None
        if self.mode=='loop':
            with capture(rep) as raw:
                stats=self.e.step(rows)
        elif self.mode=='sample':
            stats,raw=_batch_step(rep,rows)
        elif self.mode=='penalty' and self.history.count:
            penalty=self.response.gradient(old)/self.scale
            stats,_=_batch_step(rep,rows,penalty=penalty)
            stats['penalty_norm']=float(penalty.norm())
        else:
            stats=self.e.step(rows)
        y=rep.values()
        move=y-old
        if self.mode=='penalty':
            stats.update(motion=float(move.norm()))
            return stats
        g=rep.grad()
        u=None
        if raw is not None:
            opt=self.e.opt
            v=rep.pack([opt.state[p]['exp_avg_sq'] for p in rep.params])
            u=directions(self.m,raw,stats['norm'],v,self.iteration,self.lr)
            clipped=raw.sum(0)*min(1.,1./(stats['norm']+1e-6))
            err=(clipped-g).norm()/g.norm().clamp_min(1e-20)
            mismatch=(u.sum(0)-move).norm()/move.norm().clamp_min(1e-20)
            stats['split_error'],stats['sum_error']=torch.stack((err,mismatch)).tolist()
            if not math.isfinite(stats['split_error']) or stats['split_error']>(1e-4 if self.mode=='loop' else .05):
                raise ArithmeticError('Split contributions disagree with the tied gradient')
        if not self.history.count:
            stats.update(motion=float(move.norm()),reason='no_history',accepted=False)
            return stats
        result,info=rotate(old,y,g,u,self.response)
        if info['accepted']:
            rep.install(result)
        stats.update(info)
        return stats

    def finish(self,k,rows):
        if self.k!=k or self.history.count!=k-1 or len(rows)!=1600:
            raise ValueError('Wrong historical calibration boundary')
        torch.cuda.synchronize()
        t=time.monotonic()
        info=dict(self.spectrum, prior_energy=self.scale if self.history.count else 0.)
        if not self.e.mixed:
            self.m=None
        if self.history.count:
            info['exit_risk']=float(self.response.score(self.rep.values()))
        self.response=None
        d=self.rep.d
        self.rep=None
        if k<10:
            c,total=calibrate(self.e,rows,d,self.device)
            m=committed(self.e,d,self.device)
            self.history.update(c,m)
            if not (torch.isfinite(self.history.b).all() and self.history.b.sum()>0):
                raise ArithmeticError('Missing historical responses')
            info.update(history_questions=len(rows),history_positions=total,
                        history_energy=float(self.history.b.sum()))
        torch.cuda.synchronize()
        return dict(info,history_seconds=time.monotonic()-t)
