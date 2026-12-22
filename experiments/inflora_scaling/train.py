"""One fresh InfLoRA curriculum or one fixed-prefix LoRA stream, atomically resumable."""
from argparse import ArgumentParser
from pathlib import Path
import time

import torch
from experiments.ouro_crg_full_sft.common import digest, lock, log, read, sha, write
from experiments.ouro_peft_order.train import save
from .engine import Learner, fingerprints, immutable, train_data, training_model
from .prefix import mixed_home, stream
from .preflight import binding, verify
from .protocol import (DOC, GRID, LR, SEED, TAGS, check, device, home, plan, read_csv, root,
                       settings, stages)


def point(tag, n, k):
    return next(r for r in read_csv(DOC/"prefixes.csv" if n>=128000 else DOC/"stages.csv")
                if r["tag"]==tag and int(r["budget"])==n and int(r.get("k",r.get("stage")))==k)


def job(tag, n, k):
    mixed = k is not None
    check((n is None) == mixed, "Specify either one complete budget or one proper task prefix")
    if mixed:
        where = mixed_home(tag,k)
        p = stream(tag,k)
        labels = {g:(b,k) for g,b in p.outputs.items()}
    else:
        where = home(tag,n)
        p = plan(tag,n)
        labels = {g:(n,s) for g,s in p.ends.items() if s in stages(tag,n)}
    for g,(budget,stage) in labels.items():
        r = point(tag,budget,stage)
        check(int(r.get("updates",r.get("step")))==g, "Unregistered output")
        if mixed:
            check(r["mixed_sha256"]==digest(p.batches[:g]), "Mixed prefix schedule")
        elif "inflora_sha256" in r:
            check(r["inflora_sha256"]==digest(p.batches[:g]), "Serial prefix schedule")
    return where,p,labels


def manifest(tag,n,k,p,labels):
    mixed = k is not None
    return dict(tag=tag,method="lora" if mixed else "inflora",budget=n,k=k,
                steps=len(p.batches),schedule=p.key,seed=SEED,rank=8,lr=.0003 if mixed else LR,
                outputs={str(g):list(key) for g,key in labels.items()},
                pilot=verify(tag,mixed),code=binding(tag),trainer=sha(Path(__file__)),
                torch=str(torch.__version__))


def resume_path(where,g):
    return where/"resume"/f"{g:06}.pt"


def model_path(where,g):
    return where/"models"/f"{g:06}.pt"


def record_path(where,g):
    return where/"records"/f"{g:06}.json"


def load_tip(where,signature):
    latest = where/"latest.json"
    if not latest.is_file():
        return 0,signature,0,0
    tip = read(latest)
    g = tip["step"]
    path = record_path(where,g)
    rec = read(path)
    check(tip["record"]==sha(path) and signature==rec["signature"]==tip["signature"] and
          g==rec["step"] and rec["restart"]==sha(resume_path(where,g)), "Invalid training tip")
    return g,tip["record"],rec["examples"],rec["tokens"]


def check_stage(start,finish,previous,new):
    check(immutable(previous,new) and start["inputs"]==finish["inputs"] and
          start["rows"]==finish["rows"], "InfLoRA history or calibration mismatch")
    for name,v in start["projections"].items():
        check(len(new[name])==len(previous[name])+int(v["rank"]>0) and
              (not v["rank"] or new[name][-1][0]==v["input"]), "Input factor changed")


def train(tag,n,k,stop=None):
    gpu = device()
    mixed = k is not None
    tasks = settings(tag)[2]
    where,p,labels = job(tag,n,k)
    with lock(where/"train.lock"):
        spec = manifest(tag,n,k,p,labels)
        spec_path = where/"manifest.json"
        if spec_path.exists():
            check(read(spec_path)==spec,"Trajectory identity mismatch")
        else:
            write(spec_path,spec)
        signature = digest(spec)
        start,parent,examples,tokens = load_tip(where,signature)
        total = len(p.batches)
        if start==total or stop and start>=stop:
            log("complete" if start==total else "paused",tag=tag,budget=n,k=k,step=start)
            return
        log("loading",tag=tag,budget=n,k=k,gpu=gpu,step=start,total=total)
        with training_model(tag) as backend:
            data = train_data(tag,backend,k)
            e = Learner(tag,backend,mixed)
            stage_info = None
            if start:
                state = torch.load(resume_path(where,start),map_location="cpu",weights_only=True)
                check(state["signature"]==signature and state["step"]==start,"Stale restore")
                e.restore(state)
                stage_info = state["opening"]
                check(fingerprints(e.weights(),mixed)==read(record_path(where,start))["factors"],
                      "Unverified restored factors")
                del state
            prior = None if mixed else fingerprints(e.weights(),False)
            last = 0 if mixed else max((g for g in p.ends if g<=start),default=0)
            torch.cuda.reset_peak_memory_stats()
            log("ready",step=start,examples=examples,stage=e.stage,gpu=gpu)
            device_uuid = str(torch.cuda.get_device_properties(0).uuid)
            tic = time.monotonic()
            new_rows = []
            opened = None
            previous = start
            for g in range(start+1,total+1):
                group = p.batches[g-1]
                if e.opt is None:
                    check(not mixed or g==1, "Mixed optimizer must stay continuous")
                    ix = None if mixed else p.cal[e.stage]
                    log("opening",step=g,stage=e.stage+1,calibration=len(ix) if ix else 0)
                    opened = e.begin(None if mixed else [data[e.stage][i] for i in ix])
                    stage_info = dict(opened,indices=ix)
                    log("active",step=g,stage=e.stage,params=opened["parameters"],seconds=opened["seconds"])
                check(all(t<k if mixed else t+1==e.stage for t,j in group),"Task set drift")
                stats = e.step([data[t][i] for t,i in group])
                examples += len(group)
                tokens += stats["tokens"]
                new_rows.append(dict(g=g,batch=digest(group),rows=len(group),**stats))
                closing = not mixed and g in p.ends
                if g%25==0 or g==start+1 or closing or g in labels:
                    log("progress",step=g,total=total,stage=e.stage,examples=examples,
                        ce=round(stats["ce"],6),micro=stats["micro"],
                        seconds_per_step=round((time.monotonic()-tic)/len(new_rows),4),
                        peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                if g%128 and g not in labels and not closing and g!=stop:
                    continue
                local = g-last
                check(all(int(e.opt.state[x]["step"])==local for x in e.params), "AdamW step mismatch")
                closed = None
                if closing:
                    check(e.stage==p.ends[g] and p.cal[e.stage-1]==stage_info["indices"], "Wrong calibration")
                    log("consolidate",stage=e.stage,task=tasks[e.stage-1],step=g)
                    closed = e.finish([data[e.stage-1][i] for i in stage_info["indices"]])
                    last = g
                weights = e.weights()
                keys = fingerprints(weights,mixed)
                if closing:
                    check_stage(stage_info,closed,prior,keys)
                    prior,stage_info = keys,None
                elif not mixed:
                    check(prior==keys, "History changed during task")
                state = e.snapshot()
                state.update(signature=signature,step=g,opening=stage_info)
                restart = save(resume_path(where,g),state)
                del state
                model = None
                if g in labels:
                    r = point(tag,*labels[g])
                    check(examples==int(r.get("actual_examples",r.get("cumulative_examples"))) and
                          tokens==int(r["target_tokens"]) and (mixed or closing), "Unpaired output")
                    model = save(model_path(where,g),weights)
                record = record_path(where,g)
                write(record,dict(signature=signature,parent=parent,stage=e.stage,step=g,examples=examples,
                                  tokens=tokens,optimizer_step=local,opened=opened,closed=closed,
                                  updates=new_rows,factors=keys,restart=restart,model=model,
                                  seconds=time.monotonic()-tic,gpu=gpu,uuid=device_uuid,
                                  peak_bytes=torch.cuda.max_memory_allocated()))
                parent = sha(record)
                write(where/"latest.json",dict(step=g,record=parent,signature=signature))
                if previous:
                    resume_path(where,previous).unlink(missing_ok=True)
                previous = g
                log("commit",step=g,examples=examples,tokens=tokens,stage=e.stage,output=labels.get(g),model=model)
                opened,new_rows,tic = None,[],time.monotonic()
                if g==stop and g!=total:
                    log("paused",step=g)
                    return
            check(spec==manifest(tag,n,k,p,labels),"Source change during training")
            log("complete",tag=tag,budget=n,k=k,step=total,examples=examples,tokens=tokens)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--budget",type=int,choices=GRID)
    choice.add_argument("--prefix",type=int)
    cli.add_argument("--stop",type=int,help="Checkpoint and exit at this global update")
    args = cli.parse_args()
    with lock(root()/"devices"/device()):
        train(args.tag,args.budget,args.prefix,args.stop)
