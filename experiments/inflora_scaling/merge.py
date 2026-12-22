"""Materialize the ordered FP32 updates without using an adapter or its fold cache."""
import torch
from experiments.ouro_peft_order.replay import merge
from .protocol import check


@torch.no_grad()
def materialize(backend, weights, mixed):
    if mixed:
        return merge(backend,weights,1)
    seen = set()
    for target in backend.targets():
        bare = getattr(target.parent,target.attribute)
        check(isinstance(bare,torch.nn.Linear) and target.name not in seen,"Expected a bare projection")
        seen.add(target.name)
        w = bare.weight
        total = torch.zeros_like(w,dtype=torch.float32)
        for a,b in weights[target.name]["updates"]:
            check(a.shape[1]==w.shape[1] and b.shape[0]==w.shape[0],"Projection shape")
            torch.addmm(total,b.to(w.device),a.to(w.device),out=total)
        w.copy_((total+w.float()).to(w.dtype))
    check(seen==set(weights),"Missing Q/V target")
