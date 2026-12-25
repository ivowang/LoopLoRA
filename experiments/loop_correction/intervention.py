"""Hold every shared factor fixed. Repeat the deployed endpoint and then set c to zero."""
from argparse import ArgumentParser
from importlib.metadata import version
import math
import os
from pathlib import Path
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from .archive import read, save_gz, RECORDS, key_name
from .deploy import checkpoint
from .evaluate import (base_identity, check_vllm, config, engines, implementation,
                       installed, generate_vllm, store_file, verify_file)
from .prefix import root


def contrast(state):
    return dict(state, c=torch.zeros_like(state["c"]))


@torch.no_grad()
def size_of_contrast(state):
    """Compute the exact rank-r Gram form without expanding large Q/V weights."""
    total = correction = 0.
    for k,c in zip(state["keys"],state["c"],strict=True):
        branch, = state["factors"][k]["all"]["branches"]
        a,b = branch["a"].double(),branch["b"].double()
        metric = (a@a.T)*(b.T@b)
        total += float(metric.sum())*len(c)
        correction += float(((c.double() @ metric)*c.double()).sum())
    require(total > 0 and correction >= -1e-10, "Degenerate contrast")
    return dict(shared=math.sqrt(total), correction=math.sqrt(max(0,correction)),
                relative=math.sqrt(max(0,correction)/total))


def paired(task,dev,main,repeat,zero):
    values = [grade(task,dev,out,score) for out,score in (main,repeat,zero)]
    row = dict(task=task,count=len(dev),deployed=100*main[1],repeat=100*repeat[1],zero=100*zero[1],
               deployed_minus_zero=100*(main[1]-zero[1]),repeat_minus_zero=100*(repeat[1]-zero[1]))
    for key,i,original,changed in [("repeat",0,main,repeat), ("zero",1,repeat,zero)]:
        same_order = list(zip(original[0],changed[0],strict=True))
        row[key+"_changed_tokens"] = sum(a["token_ids"]!=b["token_ids"] for a,b in same_order)
        row[key+"_changed_score"] = sum(a["value"]!=b["value"] for a,b in zip(values[i],values[i+1],strict=True))
    return row


def parent(tag,n,k):
    return root()/"eval/vllm/ours"/tag/str(n)/f"stage-{k}"


def files(tag,n,k,arm):
    return root()/"intervention"/tag/str(n)/f"stage-{k}"/arm


def source(meta,arm):
    return dict(meta["source"], kind=arm, parent=meta["rows_sha256"],
                intervention=sha(__file__))


def original(folder,tag,n,k,j,name,dev,key):
    meta = read(folder/(name+".json"))
    src = meta["source"]
    require(all(src[u] == v for u,v in dict(tag=tag,budget=n,k=k,position=j,model=key,engine="vllm",
                task=name,kind="primary",method="ours",ids=digest([r["id"] for r in dev])).items()),
            "Wrong parent checkpoint")
    return verify_file(folder,src,dev)


def run(tag,n,stage=None,export=False,output=RECORDS):
    from experiments.inflora_scaling import evaluate as ev
    from experiments.ouro_crg_full_sft.common import lock,log
    model,_,names,depth = ev.settings(tag)
    k = stage or len(names)
    state,key = checkpoint("ours",tag,n,k)
    home = parent(tag,n,k)
    dev = ev.inputs(tag, "dev")
    inputs = [original(home,tag,n,k,j,task,items,key)
              for j,(task,items) in enumerate(zip(names,dev,strict=True),1)]
    require(len({row["projection_sha256"] for row,_ in inputs}) == 1
            and len({row["source"]["decoder"] for row,_ in inputs}) == 1, "Stage identity")
    actions = ("repeat","zero")
    task_rows,projections = [], {}
    if not export:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") in tuple("0123")
                and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID", "Unallocated device")
        code = inputs[0][0]["source"]["decoder"]
        recipe = read(root()/"eval/vllm/decoders"/(code+".json"))
        require(digest(recipe) == code and recipe["sources"] == implementation(tag)
                and recipe["base"] == base_identity(tag) and recipe["native"] == ev.code_id()
                and recipe["config"] == vars(config(tag)) and recipe["vllm"] == version("vllm")
                and recipe["torch"] == str(torch.__version__) and recipe["transformers"] == version("transformers")
                and recipe["evaluate"] == sha(Path(__file__).with_name("evaluate.py"))
                and recipe["deploy"] == sha(Path(__file__).with_name("deploy.py")), "Different decoder")
        with engines(tag,"vllm",ev) as (backend,worker):
            for arm,weights in zip(actions,(state,contrast(state)),strict=True):
                dest = files(tag,n,k,arm)
                with lock(dest/"worker.lock"), installed(backend,worker,weights,"ours",depth) as folded:
                    for rows,(meta,_) in zip(dev,inputs,strict=True):
                        src = source(meta,arm)
                        if not (dest/(src["task"]+".json")).exists():
                            tic = time.monotonic()
                            items,extra = generate_vllm(backend,worker,rows,src["cap"])
                            extra.update(elapsed=time.monotonic()-tic,projection_sha256=folded,
                                         hardware=torch.cuda.get_device_name(),
                                         gpu=str(torch.cuda.get_device_properties(0).uuid))
                            store_file(dest,src,rows,items,extra)
                        frame,items = verify_file(dest,src,rows)
                        require(frame["projection_sha256"] == folded, "Wrong intervention weights")
                        check_vllm(frame,items,rows,backend.tokenizer)
                        log("counterfactual",tag=tag,n=n,k=k,arm=arm,task=src["task"],score=frame["score"])
    from looplora.backends import model_snapshot
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_snapshot(model)),trust_remote_code=True,local_files_only=True)
    for rows,(meta,items) in zip(dev,inputs,strict=True):
        base = [(items,meta["score"])]
        check_vllm(meta,items,rows,tok)
        for arm in actions:
            frame,answers = verify_file(files(tag,n,k,arm),source(meta,arm),rows)
            require(frame["hardware"] == meta["hardware"] and frame["prompts"] == meta["prompts"]
                    and projections.setdefault(arm,frame["projection_sha256"]) == frame["projection_sha256"],
                    "Hardware, projection or prompt mismatch")
            check_vllm(frame,answers,rows,tok)
            base.append((answers,frame["score"]))
        require(projections["repeat"] == meta["projection_sha256"], "Replay did not load the same weights")
        task_rows.append(paired(meta["source"]["task"],rows,*base))
    if export:
        sizes = []
        for stage_number in range(1,k+1):
            point,stage_key = checkpoint("ours",tag,n,stage_number)
            sizes.append(dict(stage=stage_number,sha=stage_key,**size_of_contrast(point)))
        record = dict(tag=tag,n=n,stage=k,key=key,sizes=sizes,projection=projections,rows=task_rows,
                      script=sha(__file__))
        save_gz(output/key_name(tag,n)/f"readout-{k}.json.gz",record)
    log("checked_intervention", tag=tag,n=n,k=k,total=sum(row["count"] for row in task_rows),
        repeat_changed=sum(row["repeat_changed_score"] for row in task_rows),
        zero_changed=sum(row["zero_changed_score"] for row in task_rows),
        delta=sum(row["repeat_minus_zero"] for row in task_rows)/len(task_rows))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("n", type=int)
    cli.add_argument("--stage", type=int)
    cli.add_argument("--export", action="store_true")
    cli.add_argument("--output", type=Path, default=RECORDS)
    run(**vars(cli.parse_args()))
