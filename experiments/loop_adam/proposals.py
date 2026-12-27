"""Archive just the unfused trainable factors needed for local counterfactual decoding."""
import math
import torch
from torch.nn import functional as F
from experiments.long_training_retention.catalog import sha,require
from .snapshots import _digest,_seal

ORDER=('adam','loop','global_free','raw_loop','equal_chord')


def freeze(path,states,ranks,fixed):
    tensors,aliases,lookup={},{},{}
    for name in ORDER:
        step=states[name]
        if step is None:
            continue
        value=step.detach().cpu()
        signature=_digest(value)
        if signature not in lookup:
            lookup[signature]=name
            tensors[name]=value
        aliases[name]=lookup[signature]
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(aliases=aliases,ranks=ranks,fixed=None if fixed is None else fixed.detach().cpu(),tensors=tensors)
    return dict(aliases=aliases,signatures=lookup,file=_seal(path,payload),driver=sha(__file__))


def load(path,meta,replay,arm,projections=48,width=2048,rank=8):
    require(meta['file']==sha(path) and meta['driver']==sha(__file__),'Modified local proposal archive')
    obj=torch.load(path,map_location='cpu',weights_only=True)
    names=obj['aliases']
    states=obj['tensors']
    require(set(ORDER[:-1])<=set(names)<=set(ORDER) and names==meta['aliases']
            and set(names.values())==set(states) and all(names[k]==k for k in states)
            and {_digest(v):k for k,v in states.items()}==meta['signatures']
            and meta['signatures'].get(replay)==names['loop'],'Proposal identity mismatch')
    R=obj['ranks']
    fixed=obj['fixed']
    require(arm in ('lora-loop','inflora-loop') and len(R)==projections and 0<max(R)<=rank and min(R)>=0
            and (fixed is None)==(arm=='lora-loop'),'Wrong active branch')
    if fixed is not None:
        require(fixed.shape==(projections,max(R),width) and fixed.dtype==torch.float32
                and torch.isfinite(fixed).all(),'Wrong frozen basis')
    else:
        require(set(R)=={rank},'Unexpected LoRA rank')
    for step in states.values():
        require(step.shape==(projections,2 if fixed is None else 1,width*max(R))
                and step.dtype==torch.float32 and torch.isfinite(step).all(),'Invalid factor layout')
    return obj


def folded(obj,choice,keys,prefix):
    """Use the identical FP32 sum of all committed factors before casting the base."""
    step=obj['tensors'][obj['aliases'][choice]]
    ranks=obj['ranks']
    fixed=obj['fixed']
    require((fixed is None and prefix is None) or
            (fixed is not None and prefix is not None and list(prefix)==keys),'Wrong frozen prefix')
    result={}
    for i,(key,r) in enumerate(zip(keys,ranks,strict=True)):
        prev=[] if prefix is None else list(prefix[key]['updates'])
        if r:
            a=step[i,0].reshape(r,-1) if fixed is None else fixed[i,:r]
            b=step[i,-1].view(-1,max(ranks))[:,:r]
            prev.append((a.contiguous(),b.contiguous()))
        result[key]=dict(updates=prev,subspace=None)
    return result


def check_native(obj,native,prefix,motion):
    """Compare frozen factors and the realized movement to independent training files."""
    fixed=obj['fixed']
    active=native['active']
    weights=native['weights']
    R=max(obj['ranks'])
    start=[]
    if fixed is not None:
        require(list(weights)==list(active)==list(prefix),'Inconsistent input factor order')
        for i,(key,(a,b)) in enumerate(active.items()):
            r=obj['ranks'][i]
            require(len(a)==r and torch.equal(a,fixed[i,:r]) and bool(r)==(b is not None),
                    'Changed active InfLoRA basis')
            frozen=prefix[key]['updates']
            original=weights[key]['updates']
            require(len(original)==len(frozen) and all(torch.equal(v,x) and torch.equal(w,y)
                    for (v,w),(x,y) in zip(original,frozen,strict=True)),'Different InfLoRA prefix')
            start.append(F.pad(b,(0,R-r)) if r else fixed.new_zeros(fixed.size(-1),R))
    else:
        require(not active and not prefix,'Sequential LoRA uses no frozen branches')
        for layer in weights.values():
            pair,=layer['all']['branches']
            start.extend((pair['a'],pair['b']))
    z=obj['tensors'][obj['aliases']['loop']]
    before=torch.cat([v.flatten() for v in start]).view_as(z)
    require(math.isclose(float((z-before).double().norm()),motion,rel_tol=1.e-10,abs_tol=1.e-11),
            'The realized parameter movement differs from the train journal')
