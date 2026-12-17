"""Greedy development generation on immutable snapshots, with a fresh independent merge."""
import argparse
import gc
import gzip
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from experiments.ouro_crg_full_sft.common import atomic,digest,lock,log,read,sha,write
from experiments.ouro_crg_full_sft.extension.trace_runtime import EVAL_BATCH,EVAL_CAPACITY,predict
from experiments.ouro_peft_order.replay import merge
from looplora.run import EVAL_TOKENS,generate_batched
from looplora.training import AdapterBank,METHODS
from looplora.scoring import score_task
from .engine import initialize,hashes
from .evidence import chain,directory
from .protocol import check,settings,inputs,root,GRID


def prepare(tag,arm,n,rec,replay):
    _, _, tasks, depth = settings(tag)
    path = directory(tag,arm)/"models"/f"{n}.pt"
    weights = torch.load(path,map_location="cpu",weights_only=True)
    check(hashes(weights)==rec["branches"] and sha(path)==rec["model"], "Model hash")
    backend = initialize(tag)
    count = 1 if arm=='mixed' else len(tasks)
    check(len(rec['branches'])==count and rec['examples']==n, "Stage or budget")
    if replay:
        merge(backend,weights,count)
    else:
        bank = AdapterBank(backend,METHODS['lora' if arm=='mixed' else 'shared_fisher_lora'],depth,2.)
        for part in weights.values():
            part["all"]["history"]=[]
        bank.restore(weights)
        bank.set_folded(True)
        check(all(layer._merged_base is not None for layer in bank.layers.values()),"Unmerged adapter")
    backend.model.eval()
    check(not any(p.requires_grad for p in backend.model.parameters()),"Trainable evaluation model")
    return backend


def run_task(backend, rows, task, depth, replay):
    check(depth==4, "Expected Ouro")
    if not replay:
        return predict(backend,task,rows,depth,EVAL_CAPACITY)
    cfg = SimpleNamespace(max_length=2048,max_new_tokens=0,device="cuda",eval_batch=EVAL_BATCH,
                          eval_cache_gib=EVAL_CAPACITY*backend.cache_bytes_per_token(depth)/2**30)
    texts = generate_batched(backend,rows,cfg,depth,task)
    return [dict(id=row['id'],prediction=t) for row,t in zip(rows,texts,strict=True)],[]


def output(tag,arm,n,kind):
    return root()/"eval"/tag/arm/str(n)/kind


def evaluate(tag,arm,n,rec,replay):
    kind='replay' if replay else 'primary'
    model,bench,tasks,depth=settings(tag)
    where=output(tag,arm,n,kind)
    data=inputs(tag,"dev")
    backend=None
    code=sha(Path(__file__))
    for task,rows in zip(tasks,data,strict=True):
        proof=where/(task+'.json')
        generated=where/(task+'.jsonl.gz')
        source=dict(tag=tag,arm=arm,budget=n,task=task,step=rec['step'],kind=kind,
                    model=rec['model'],ids=digest([r['id'] for r in rows]),cap=EVAL_TOKENS[task],decoder=code)
        if proof.exists():
            prior=read(proof)
            check(prior["source"]==source and sha(generated)==prior['sha256'],"Stale prediction")
            continue
        if backend is None:
            gc.collect()
            torch.cuda.empty_cache()
            backend=prepare(tag,arm,n,rec,replay)
        torch.cuda.reset_peak_memory_stats()
        log("decoding",tag=tag,arm=arm,n=n,task=task,kind=kind)
        start=time.monotonic()
        items,sizes=run_task(backend,rows,task,depth,replay)
        check([r['id'] for r in items]==[r['id'] for r in rows],"Question order")
        texts=[r['prediction'] for r in items]
        score=score_task(task,texts,rows)
        h=digest(texts)
        if replay:
            first=read(output(tag,arm,n,'primary')/(task+'.json'))
            check(first['texts']==h and first['score']==score and first['source']['model']==rec['model'],
                  f'Independent replay mismatch {task}')
        with atomic(generated) as tmp:
            buf=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in items)
            tmp.write_bytes(gzip.compress(buf.encode(),mtime=0))
        dt=time.monotonic()-start
        write(proof,dict(source=source,seconds=dt,score=score,rows=len(rows),batches=sizes,texts=h,
                         sha256=sha(generated),peak_bytes=torch.cuda.max_memory_allocated(),
                         gpu_uuid=str(torch.cuda.get_device_properties(0).uuid)))
        log("task",tag=tag,arm=arm,n=n,task=task,kind=kind,score=score,seconds=round(dt,2))


def run(tag,budgets,modes):
    for n in budgets:
        for replay in modes:
            for arm in ("mixed",f"cl{n//1000:03}"):
                rec = chain(tag,arm).get(n)
                if not rec:
                    continue
                if replay and not all((output(tag,arm,n,'primary')/(t+'.json')).exists() for t in settings(tag)[2]):
                    continue
                with lock(output(tag,arm,n,"replay" if replay else "primary")/"worker.lock"):
                    evaluate(tag,arm,n,rec,replay)
                gc.collect()
                torch.cuda.empty_cache()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--budget',type=int,nargs='+',choices=GRID,default=GRID)
    cli.add_argument('--mode',choices=['both','primary','replay'],default='both')
    args=cli.parse_args()
    run("ouro-trace",args.budget,{"both":[False,True],"primary":[False],"replay":[True]}[args.mode])
