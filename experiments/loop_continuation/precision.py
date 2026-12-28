"""Dev-only precision control on the same reproduced optimizer step. No model updates."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.loop_correction.prefix import load_backend
from looplora.training import pack_examples
from . import evidence as ev, generate, local, positions, routing, probe
from .evidence import check

MODES=("bf16","fp32_rounded","fp32")


@contextmanager
def inject(layers,delta,n):
    """Derivative of the pre-step outputs along *the actual merged matrix difference*."""
    coef=torch.zeros(n,device=delta[0].device,dtype=torch.float32,requires_grad=True)
    hooks=[]
    def direction(dw):
        def add(module,args,out):
            term=F.linear(args[0].detach().float(),dw)
            return out+(term*coef[:,None,None]).to(out.dtype)
        return add
    try:
        for layer,dw in zip(layers,delta,strict=True):
            hooks.append(layer.register_forward_hook(direction(dw)))
        yield coef
    finally:
        for hook in hooks:
            hook.remove()


def ids(labels,keys):
    pick=torch.as_tensor(keys,dtype=torch.long,device=labels.device)
    pos,y,c=pick.unbind(1)
    valid=labels[:,1:]!=-100
    lengths=valid.sum(1)
    check(len(pos)==len(labels) and bool(((pos>=0)&(pos<lengths)&(y!=c)).all()),
          "Invalid comparison positions")
    flat=torch.cumsum(lengths,0)-lengths+pos
    row,source=[x[flat] for x in torch.where(valid)]
    check(torch.equal(row,torch.arange(len(labels),device=labels.device)) and
          torch.equal(y,labels[row,source+1]),"Mismatched labels for precision audit")
    return row,source,y,c


def contrast(router,batch,keys,dw):
    b=router.backend
    row,source,y,c=ids(batch.labels,keys)
    def margin(h):
        logits=b.project(h[row,source])
        return logits[row,y].float()-logits[row,c].float()
    with torch.no_grad():
        router.select(12,12)
        post=margin(b.hidden_at_depths(batch.ids,batch.attention,(4,))[0])
        router.select(11,11)
        known=margin(b.hidden_at_depths(batch.ids,batch.attention,(4,))[0])
    inp=b.model.get_input_embeddings()(batch.ids).detach().requires_grad_(True)
    with b.calibration_context(),inject(router.layers,dw,len(keys)) as scale:
        hit=margin(b.hidden_from_embeds(inp,batch.attention,(4,))[0])
        check(torch.equal(known,hit),"Zero coefficient changed the reference forward")
        slope=torch.autograd.grad(hit.sum(),scale)[0]
    return torch.stack((known,hit.detach(),post-known,slope)).cpu().numpy()


def inputs(arm,backend,pool,panels,meta):
    from experiments.ouro_crg_full_sft.model import encoded
    result={}
    arrays={}
    for i,d in panels.items():
        raw=pool[i-1]
        ev.check_prompts(d,raw)
        examples=encoded(backend.tokenizer,raw)
        path=generate.root()/"probe"/arm/f"dev-{i}.npz"
        match,=[p for p in meta["panels"] if p["i"]==i and p["split"]=="dev"]
        check(ev.sha(path)==match["probe"],"Original target/competitor panel changed")
        with np.load(path,allow_pickle=False) as data:
            sel=data["pick"]
            q=data["q"][sel]
            pos=data["pos"][sel]
            check(np.array_equal(sel,d["pick"]) and len(q)==match["selected"] and
                  np.array_equal(data["length"],d["length"]),"Unmatched precision selection")
            keys=list(zip(pos.tolist(),data["target"][sel].tolist(),data["c"][sel].tolist(),strict=True))
        result[i]=([examples[j] for j in q],keys)
        arrays[i]=dict(q=q,pos=pos,**{k:np.full((3,len(q)),np.nan,np.float32)
                                      for k in ("pre","control","delta","slope")})
    return result,arrays


def frozen_dev(arm,panels):
    """The probe has already frozen all prompt groups. No need to reopen train or test."""
    from experiments.peft_replication import protocol as rep
    root=Path(os.environ["REP_DATA"])/"crg"
    catalog=ev.read(rep.HERE.parent/"crg-algorithmic-seed11/data-manifest.json")
    expected={r["task"]:r["dev_ids_sha256"] for r in rep.rows("splits") if r["benchmark"]=="crg"}
    pool=[]
    for i,name in enumerate(generate.archive(arm)["tasks"][:9],1):
        path=root/name/"dev.jsonl"
        check(ev.sha(path)==catalog["tasks"][name]["splits"]["dev"]["sha256"],"Development source changed")
        keys={g.decode() for g in panels[i]["group"]}
        rows=[r for r in map(json.loads,path.read_text().splitlines())
              if positions.prompt_group(r["prompt"]) in keys][:256]
        check(len(rows)==256 and rep.digest([r["id"] for r in rows])==expected[name],"Unmatched dev IDs")
        ev.check_prompts(panels[i],rows)
        pool.append(rows)
    return pool


def measure(mode,router,items,arrays,device):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    bumps=[v.float()-u.float() for u,v in zip(router.bank[11],router.bank[12],strict=True)]
    norm=sum(float(torch.sum(w.square(),dtype=torch.float64)) for w in bumps)**.5
    pad=router.backend.tokenizer.pad_token_id
    batches=rows=tokens=0
    with router.installed():
        for i,(examples,keys) in items.items():
            seen=np.zeros(len(examples),bool)
            for group in positions.batches(examples,max_tokens=4096,max_rows=48):
                batch=pack_examples([examples[j] for j in group],pad,device)
                scores=contrast(router,batch,[keys[j] for j in group],bumps)
                check(np.isfinite(scores).all() and not seen[group].any(),"Invalid step controls")
                for name,v in zip(("pre","control","delta","slope"),scores,strict=True):
                    arrays[i][name][MODES.index(mode),group]=v
                seen[group]=True
                batches+=1
                rows+=len(group)
                tokens+=int(batch.attention.sum())
            check(seen.all(),"Incomplete precision check")
            print(mode,i,rows,batches,round(time.monotonic()-start,2),flush=True)
    torch.cuda.synchronize()
    return dict(mode=mode,rows=rows,tokens=tokens,batches=batches,forwards=3*batches,
                backward=batches,peak=torch.cuda.max_memory_allocated(),motion=norm,
                elapsed=time.monotonic()-start)


def run(arm):
    from experiments.ouro_crg_full_sft.common import lock
    device=torch.device("cuda",0)
    start=time.monotonic()
    dest=generate.root()/"precision"/arm
    root=ev.RECORDS
    cal=ev.read(root/f"{arm}-calibration.json")
    panels,_=ev.load(arm,"dev",True)
    check(ev.read(root/f"{arm}-probe.json")["driver"]==probe.driver(),"Unmatched probe")
    a,b=local.load(arm)
    check(ev.read(local.target(arm)/"complete.json")==cal["replay"],"Unmatched step")
    pool=frozen_dev(arm,panels)
    with lock(dest/"worker.lock"),load_backend(generate.TAG) as backend:
        torch.set_float32_matmul_precision("highest")
        check(torch.get_float32_matmul_precision()=="highest","Unexpected TF32")
        backend.model.eval()
        items,arrays=inputs(arm,backend,pool,panels,cal)
        router=routing.Routing(backend,{}, {})
        router.add(11,a)
        router.add(12,b)
        check(all(v==cal["projections"][str(k)] for k,v in router.hashes.items()),
              "The deployed matrices differ from those used for the original step")
        stats=[measure(MODES[0],router,items,arrays,device)]
        rounded=router.bank
        del router
        backend.model.float()
        router=routing.Routing(backend,{}, {})
        router.bank={k:[w.float() for w in weights] for k,weights in rounded.items()}
        stats.append(measure(MODES[1],router,items,arrays,device))
        router.add(11,a)
        router.add(12,b)
        for k,weights in router.bank.items():
            check(all(torch.equal(x.bfloat16(),y) for x,y in zip(weights,rounded[k],strict=True)),
                  "Failed to reproduce deployed matrices by rounding the FP32 merge")
        stats.append(measure(MODES[2],router,items,arrays,device))
        digest=ev.bundle(dest/"precision.npz",arrays)
        ev.write(dest/"complete.json",dict(arm=arm,stats=stats,elapsed=time.monotonic()-start,
                 driver=ev.sha(Path(__file__)),calibration=ev.sha(root/f"{arm}-calibration.json"),
                 torch=str(torch.__version__),attention=backend.model.config._attn_implementation,
                 matmul=torch.get_float32_matmul_precision(),file=digest))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=generate.ARMS)
    run(**vars(p.parse_args()))
