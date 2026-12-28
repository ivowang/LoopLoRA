"""Independent on-model VJP check using zero-valued differentiable adapter paths on dev."""
import argparse
from contextlib import contextmanager
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.loop_correction.prefix import load_backend
from experiments.long_training_retention.catalog import require, sha
from looplora.training import pack_examples
from . import generate, calibrate, routing, positions, evidence


@contextmanager
def inject(layers,states,n,device,dtype=torch.float32):
    """Share a scalar across 48 projections, but never across examples, calls or directions."""
    coef=torch.zeros(4,n,len(states),device=device,dtype=torch.float64,requires_grad=True)
    hooks=[]

    def attach(layer):
        branches=[[(a.to(device=device,dtype=dtype),b.to(device=device,dtype=dtype))
                   for a,b in state[layer.key]["updates"]] for state in states]

        def add(module,args,out):
            # Ordinary factorized forward at coefficient zero. Its derivative w.r.t.
            # the coefficient must equal the measured directional contraction.
            x=args[0].detach().to(dtype)
            terms=coef[module.backend.step-1].to(dtype)
            inc=None
            for r,branch in enumerate(branches):
                scale=terms[:,r,None,None]
                for a,b in branch:
                    z=F.linear(F.linear(x,a)*scale,b)
                    inc=z if inc is None else inc+z
            return out+inc.to(out.dtype)
        return layer.register_forward_hook(add)

    try:
        for layer in layers:
            hooks.append(attach(layer))
        yield coef
    finally:
        for h in hooks:
            h.remove()


def compare(data,i,q,pos,margin,observed):
    ids=np.searchsorted(data["q"],q)
    require(len(q)>0 and len(set(q))==len(q) and (ids<len(data["q"])).all() and
            np.array_equal(data["q"][ids],q) and np.array_equal(data["pos"][ids],pos) and
            np.array_equal(data["denom"][ids],margin),"Mismatch in VJP controls")
    expected=data["raw"][:,ids][:,:,[i-1,9,12]]
    require(observed.shape==expected.shape and np.isfinite(observed).all(),"Invalid derivative panel")
    delta=observed-expected
    norm=float(np.linalg.norm(delta))
    rel=norm/max(1.e-12,float(np.linalg.norm(expected)))
    require(np.allclose(observed,expected,atol=1.e-4,rtol=3.e-4) and rel<5.e-5,
            f"Mismatch between factor path and per-call contractions (relative error {rel})")
    return dict(questions=len(q), entries=observed.size, max_abs=float(np.abs(delta).max()),
                error_norm=norm,reference_norm=float(np.linalg.norm(expected)),relative=rel)


def check_batch(router,i,states,group,refs,examples,data,source,device):
    backend=router.backend
    tok=backend.tokenizer
    batch=pack_examples([examples[j] for j in group],tok.pad_token_id,device)
    groups=[positions.prompt_group(refs[j]["prompt"]) for j in group]
    valid=batch.labels[:,1:]!=-100
    embed=backend.model.get_input_embeddings()(batch.ids).detach().requires_grad_(True)
    router.select(i,i)
    with backend.calibration_context(),inject(router.layers,states,len(group),device) as coeff:
        s3,s4=backend.hidden_from_embeds(embed,batch.attention,(3,4))
        z4=backend.project(s4[:,:-1][valid])
        with torch.no_grad():
            pick=calibrate.choose(backend.project(s3[:,:-1][valid]),z4,batch.labels,groups)
        margins=calibrate.scored(z4,pick)
        observed=torch.autograd.grad(margins.sum(),coeff)[0].cpu().numpy()
    active=np.isin(group,data["q"])
    require(np.array_equal(pick.which,np.flatnonzero(active)) and not observed[:,~active].any(),
            "Unselected examples participated in the gradient")
    ids=np.array(group)[active]
    sel=np.flatnonzero(source["pick"])
    idx=sel[np.searchsorted(source["q"][sel],ids)]
    require(np.array_equal(source["c"][idx],pick.rivals.cpu().numpy()) and
            np.array_equal(source["target"][idx],pick.targets.cpu().numpy()),"Changed token pair")
    return compare(data,i,ids,pick.position,margins.detach().cpu().numpy(),observed[:,active])


def run(arm):
    from experiments.ouro_crg_full_sft.common import lock
    from experiments.ouro_crg_full_sft.model import encoded
    base=generate.root()
    dest=base/"audit"/arm
    src=base/"calibration"/arm
    info=evidence.read(src/"complete.json")
    require(info["arm"]==arm and info["program"]==calibrate.driver(),"Stale exit VJPs")
    pool,db=generate.panel_source(arm)
    results=[]
    device=torch.device("cuda",0)
    start=time.monotonic()
    with lock(dest/"worker.lock"),load_backend(generate.TAG) as backend:
        states=routing.states(arm,db)
        router=routing.Routing(backend,states,db)
        random=calibrate.independent(router.keys,2048)
        backend.model.eval()
        with router.installed():
            for v in info["panels"]:
                if v["split"]!="dev" or not v["selected"]:
                    continue
                i=v["i"]
                examples=encoded(backend.tokenizer,pool["dev"][i-1])
                p=base/"probe"/arm/f"dev-{i}.npz"
                c=src/f"dev-{i}.npz"
                require(sha(p)==v["probe"] and sha(c)==v["sha"],"Different control and calibration")
                with np.load(p,allow_pickle=False) as source, np.load(c,allow_pickle=False) as data:
                    ids=set(data["q"])
                    group=next(g for g in positions.batches(examples) if ids.intersection(g))
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    tick=time.monotonic()
                    stats=check_batch(router,i,[states[i],states[10],random],group,pool["dev"][i-1],
                                      examples,data,source,device)
                    torch.cuda.synchronize()
                    row=dict(i=i,seconds=time.monotonic()-tick,rows=len(group),
                             peak=torch.cuda.max_memory_allocated(),**stats)
                    print(arm,row,flush=True)
                    results.append(row)
        evidence.write(dest/"complete.json",dict(arm=arm,elapsed=time.monotonic()-start,
            check=sha(__file__),calibration=sha(src/"complete.json"),results=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=generate.ARMS)
    run(**vars(p.parse_args()))
