"""Native generation for one immutable stage. Run primary and replay in fresh processes."""
from argparse import ArgumentParser
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch
from experiments.ouro_crg_full_sft.common import digest, lock, log, read, sha, write
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.peft_replication import crg_native_replay as crg
from experiments.peft_replication import inkling_decode as ink
from experiments.peft_replication import native_generation as ouro
from experiments.peft_replication.decode import run_task
from experiments.peft_replication.engine import initialize
from experiments.peft_replication.inkling_evidence import verify_blocks as ink_verify
from experiments.peft_replication.trace_decode import stage_vocabulary
from looplora.run import EVAL_TOKENS
from looplora.scoring import score_task
from looplora.training import AdapterBank, METHODS
from .ledger import load_weights, verify_run
from .merge import materialize
from .protocol import (GRID, HERE, LONG, REPO, TAGS, check, device, inputs, rep, root,
                       settings, stages)

KINDS = ("primary","replay")


def directory(where,step,kind):
    return where/"eval"/f"{step:06}"/kind


def code_id():
    code = [Path(__file__),HERE/"merge.py",REPO/"experiments/ouro_peft_order/replay.py",
            REPO/"experiments/ouro_crg_full_sft/decode.py",
            REPO/"experiments/ouro_crg_full_sft/extension/trace_runtime.py"]
    code.extend(rep.HERE/(name+".py") for name in ("decode","crg_native_replay","native_generation",
                                                   "inkling","inkling_decode","trace_decode"))
    return {str(p.relative_to(REPO)):sha(p) for p in code}


def projection_key(backend,bank,mixed):
    h = hashlib.sha256()
    for target in backend.targets():
        layer = getattr(target.parent,target.attribute)
        if bank is None:
            weight = layer.weight
        elif mixed:
            weight = layer._merged_base
        else:
            weight = layer.merged_weight if layer.merged_weight is not None else layer.base.weight
        check(weight is not None and not weight.requires_grad,"Missing frozen Q/V weight")
        h.update(target.name.encode())
        h.update(weight.detach().view(torch.uint8).contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def prepared(tag,where,rec,mixed,kind):
    weights = load_weights(where,rec,mixed)
    backend = initialize(tag)
    bank = None
    if kind=="primary":
        bank = AdapterBank(backend,METHODS["lora" if mixed else "inflora"],settings(tag)[3],2.)
        bank.restore(weights)
        bank.set_folded(True)
    else:
        materialize(backend,weights,mixed)
    backend.model.eval()
    check(not any(p.requires_grad for p in backend.model.parameters()),"Active training parameter")
    key = projection_key(backend,bank,mixed)
    if tag.startswith("inkling"):
        if tag=="inkling-trace":
            stage_vocabulary(backend)
        with ink.native(backend):
            yield backend,key
    else:
        ouro.validate_model(backend)
        yield backend,key


def cut(tag,n,k,mixed):
    check(k in stages(tag,n) and (not mixed or (n in LONG and k<len(settings(tag)[2]))),
          "Missing stage or already verified full-set control")
    where,points,_ = verify_run(tag,None if mixed else n,k if mixed else None)
    check((n,k) in points,"Requested stage has not committed")
    return where,points[n,k]


def source(tag,n,k,mixed,rec,kind,task,rows):
    return dict(tag=tag,budget=n,k=k,method="lora" if mixed else "inflora",
                step=rec["step"],examples=rec["examples"],tokens=rec["tokens"],
                task=task,kind=kind,model=rec["model"],training_record=rec["record"],
                ids=digest([r["id"] for r in rows]),cap=EVAL_TOKENS[task],decoder=digest(code_id()))


def generate(tag,backend,src,rows,folder,signature):
    kind,task = src["kind"],src["task"]
    if tag=="ouro-crg":
        blocks = crg.generate(backend,kind,task,rows)
        items = crg.reconstruct(task,rows,blocks)
        return items,dict(blocks_sha256=digest(blocks),batch=EVAL_BATCH,cache=ouro.CACHE)
    if tag=="ouro-trace":
        recorder = ouro.Recorder(backend)
        replay = kind=="replay"
        results,sizes = run_task(recorder,rows,task,ouro.DEPTH,replay)
        items,batches,cache = ouro.collect(recorder,task,rows,results,sizes,replay)
        return items,dict(batches=batches,cache_batches=cache,recipe=ouro.identity(signature))
    binding = ink.bind(tag)
    items,evidence = ink.batch_rows(backend,rows,src,folder,binding)
    return items,dict(evidence,code=binding,vocab_staged=tag=="inkling-trace")


def verify_crg(task,rows,items,meta):
    cap = EVAL_TOKENS[task]
    blocks = []
    for ids,signature in crg.batches(task):
        width = max(len(items[i]["token_ids"]) for i in ids)
        outputs = [items[i]["token_ids"]+[ouro.EOS]*(width-len(items[i]["token_ids"])) for i in ids]
        blocks.append((signature,cap,outputs))
    check(meta["cache"]==ouro.CACHE and meta["batch"]==EVAL_BATCH and
          meta["blocks_sha256"]==digest(blocks) and crg.reconstruct(task,rows,blocks)==items,
          "CRG generation provenance")


def verified(folder,src,rows,signature):
    tag,task = src["tag"],src["task"]
    info = read(folder/(task+".json"))
    path = folder/(task+".jsonl.gz")
    check(info["source"]==src and sha(path)==info["sha256"] and info["rows"]==len(rows),
          "Stale stage or output")
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        items = [json.loads(s) for s in stream]
    texts = [r["prediction"] for r in items]
    check([x["id"] for x in rows]==[x["id"] for x in items] and
          digest(items)==info["rows_sha256"] and digest(texts)==info["texts"] and
          score_task(task,texts,rows)==info["score"], "Scoring mismatch")
    if tag=="ouro-crg":
        verify_crg(task,rows,items,info)
    elif tag=="ouro-trace":
        ouro.verify_blocks(info,items,ouro.identity(signature))
    else:
        check(info["vocab_staged"]==(tag=="inkling-trace"),"Inkling placement")
        ink_verify(tag,folder,info,items)
    return info,items


def match(primary,replay):
    check(primary["source"]==dict(replay["source"],kind="primary") and
          replay["source"]["kind"]=="replay" and
          all(primary[k]==replay[k] for k in ("projection_sha256","rows_sha256","score","texts")),
          "Independent merge or token disagreement")


def evaluate(tag,n,k,mixed,kind):
    where,rec = cut(tag,n,k,mixed)
    folder = directory(where,rec["step"],kind)
    tasks,dev = settings(tag)[2],inputs(tag,"dev")
    primary = directory(where,rec["step"],"primary")
    if kind=="replay":
        check(all((primary/f"{t}.json").exists() for t in tasks),"Incomplete primary")
    with lock(folder/"eval.lock"):
        code = code_id()
        log("load_evaluation",tag=tag,budget=n,k=k,kind=kind,mixed=mixed,model=rec["model"])
        with prepared(tag,where,rec,mixed,kind) as (backend,key):
            for task,rows in zip(tasks,dev,strict=True):
                src = source(tag,n,k,mixed,rec,kind,task,rows)
                receipt = folder/(task+".json")
                if kind=="replay":
                    first,_ = verified(primary,dict(src,kind="primary"),rows,rec["signature"])
                    check(first["projection_sha256"]==key,"Independent projection materialization differs")
                if not receipt.exists():
                    log("decoding",task=task,kind=kind,stage=k)
                    begin = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    items,meta = generate(tag,backend,src,rows,folder,rec["signature"])
                    texts = [x["prediction"] for x in items]
                    score = score_task(task,texts,rows)
                    info = dict(meta,source=src,rows=len(rows),score=score,texts=digest(texts),
                                projection_sha256=key,rows_sha256=digest(items),gpu=device(),
                                elapsed=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated())
                    if kind=="replay":
                        match(first,info)
                    out = folder/(task+".jsonl.gz")
                    ink.save_gzip(out,"".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in items))
                    check(code_id()==code,"Changed generation code")
                    write(receipt,dict(info,sha256=sha(out)))
                    log("task",kind=kind,task=task,rows=len(rows),elapsed=info["elapsed"],score=score)
                meta,_ = verified(folder,src,rows,rec["signature"])
                check(meta["projection_sha256"]==key,"Stale merged weights")
                if kind=="replay":
                    match(first,meta)
    log("evaluated",tag=tag,budget=n,k=k,mixed=mixed,kind=kind,model=rec["model"])


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("--budget",required=True,type=int,choices=GRID)
    cli.add_argument("--k",type=int,required=True)
    cli.add_argument("--mixed",action="store_true")
    cli.add_argument("--kind",required=True,choices=KINDS)
    args = cli.parse_args()
    with lock(root()/"devices"/device()):
        evaluate(args.tag,args.budget,args.k,args.mixed,args.kind)
