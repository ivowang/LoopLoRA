"""Paired Q/V switches in all 16 old/new configurations, only for aligned dev errors."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from looplora.training import pack_examples
from experiments.loop_correction.prefix import load_backend
from . import evidence, factorial, generate, positions, probe, routing
from .evidence import check


class Switch(routing.PerLoop):
    """prefix stores old weights and last stores new weights throughout one comparison."""
    @property
    def weight(self):
        step=self.backend.step
        check(1<=step<=4 and 0<=self.mask<16,"Invalid call or switch")
        return self.prefix if self.mask & (1<<(step-1)) else self.last


@torch.no_grad()
def grid(router,batch,locations,i,k):
    """Full forward per configuration, including the reference controls."""
    backend=router.backend
    valid=batch.labels[:,1:]!=-100
    targets=batch.labels[:,1:][valid]
    router.select(i,k)
    indices=torch.as_tensor(locations,device=targets.device,dtype=torch.long)
    scores=[]
    for mask in range(16):
        for layer in router.layers:
            layer.mask=mask
        _,h4=backend.hidden_at_depths(batch.ids,batch.attention,(3,4))
        z=backend.project(h4[:,:-1][valid])
        val,idx=z.topk(2,dim=1)
        other=torch.where(idx[:,0]==targets,val[:,1],val[:,0])
        gap=positions.column(z,targets)-other.float()
        scores.append(gap.index_select(0,indices))
        del h4,z
    return torch.stack(scores,dim=1).cpu().numpy()


def collect(router,i,d,examples,device):
    cases=factorial.cases(d,i)
    check(np.array_equal([len(x.target_ids) for x in examples],d["length"]),"Mismatched targets")
    results={}
    batches=rows=0
    tok=router.backend.tokenizer
    start=time.monotonic()
    for group in positions.batches(examples):
        active=[(k,q) for k,q in cases if q in group]
        if not active:
            continue
        batch=pack_examples([examples[q] for q in group],tok.pad_token_id,device)
        lengths=d["length"][group]
        offsets=dict(zip(group,np.cumsum(lengths)-lengths,strict=True))
        for k in sorted({k for k,q in active}):
            keys=[key for key in active if key[0]==k]
            locations=[int(offsets[q]+cases[k,q]["pos"]) for _,q in keys]
            z=grid(router,batch,locations,i,k)
            batches+=1
            rows+=len(group)
            for key,v in zip(keys,z,strict=True):
                check(key not in results and np.isfinite(v).all() and
                      np.array_equal(v[list(factorial.CONTROLS)],cases[key]["checks"]),
                      f"Failed switch identity at {i} / {key}")
                results[key]=v
    keys=sorted(cases)
    check(sorted(results)==keys,"Missing adjudicated errors")
    out=dict(k=np.array([k for k,q in keys],int),q=np.array([q for k,q in keys],int),
             pos=np.array([cases[key]["pos"] for key in keys],int),
             gap=np.asarray([results[key] for key in keys],np.float32).reshape(-1,16))
    meta=dict(i=i,pairs=len(keys),control_scores=4*len(keys),batches=batches,rows=rows,
              full_forwards=16*batches,examples=16*rows,elapsed=time.monotonic()-start)
    print(meta,flush=True)
    return out,meta


def code():
    return {"exchange":evidence.sha(Path(__file__)), "factorial":evidence.sha(Path(factorial.__file__))}


def run(arm):
    from experiments.ouro_crg_full_sft.common import lock
    from experiments.ouro_crg_full_sft.model import encoded
    start=time.monotonic()
    device=torch.device("cuda",0)
    dest=generate.root()/"calls"/arm
    doc=evidence.read(evidence.RECORDS/f"{arm}-probe.json")
    check(doc["driver"]==probe.driver(),"Unmatched factual program")
    panels,_=evidence.load(arm,"dev",False)
    pools,db=generate.panel_source(arm)
    data={}
    steps=[]
    with lock(dest/"worker.lock"),load_backend(generate.TAG) as backend:
        weights=routing.states(arm,db)
        router=routing.Routing(backend,weights,db)
        router.layers=[Switch(backend,m.bias,m.key).eval() for m in router.layers]
        torch.cuda.reset_peak_memory_stats()
        backend.model.eval()
        with router.installed():
            for i,d in panels.items():
                raw=pools["dev"][i-1]
                evidence.check_prompts(d,raw)
                data[i],step=collect(router,i,d,encoded(backend.tokenizer,raw),device)
                steps.append(step)
        file=evidence.bundle(dest/"calls.npz",data)
        evidence.write(dest/"complete.json",dict(arm=arm,file=file,dev=doc["files"]["dev"],
              driver=probe.driver(),program=code(),steps=steps,elapsed=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated(),torch=str(torch.__version__)))


def pack(arm):
    root=generate.root()/"calls"/arm
    meta=evidence.read(root/"complete.json")
    check(meta["program"]==code(),"Recheck switch driver")
    arrays=evidence.unpack(root/"calls.npz",meta["file"])
    folder=evidence.RECORDS
    check(evidence.bundle(folder/f"{arm}-calls.npz",arrays)==meta["file"],"Inconsistent numerical records")
    factorial.analyze(arm,folder,meta)
    evidence.write(folder/f"{arm}-calls.json",meta)
    print(arm,"all 16 switch configurations verified",sum(x["pairs"] for x in meta["steps"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=generate.ARMS)
    p.add_argument("--pack",action="store_true")
    a=p.parse_args()
    (pack if a.pack else run)(a.arm)
