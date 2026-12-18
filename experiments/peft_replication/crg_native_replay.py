"""Read-only native cache replication of all published Ouro CRG endpoints.

Keep the original 50-row batches. Use the two existing independent merge and
batching paths, and store every answer outside the original study. Do not select
or overwrite any of the published measurements on the basis of this comparison.
"""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import gc
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import torch
from experiments.ouro_crg_full_sft.common import atomic, digest, lock, log, read, sha, verify_model, write
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH, predict, truncate
from experiments.ouro_peft_order.replay import merge
from experiments.ouro_peft_order.train import hashes
from experiments.ouro_peft_scaling import protocol as original
from experiments.ouro_peft_scaling.audit import audit
from looplora.crg_scoring import score_crg_example
from looplora.run import EVAL_TOKENS, generate_batched
from looplora.training import AdapterBank, METHODS, prompt_ids
from .engine import initialize
from . import native_generation as gen
from .protocol import GRID, HERE, check, root

TAG = "ouro-crg"
KINDS = ("primary", "replay")
PUBLISHED = "c7da53c2c78a082c4dba9af3cad0559aff71a41968e414ccce3b3ca5715ad8fc"


def folder():
    return root()/"diagnostics"/"ouro-crg-dynamic"


def verify_published(archive, answers):
    """Pin the local endpoints and per-row comparison inputs to the published run."""
    check(sha(archive) == PUBLISHED, "Different CRG records.zip")
    with ZipFile(archive) as records:
        for arm,n,step in original.jobs():
            stem = f"{arm}/{step:04}"
            local = read(original.locations(arm,step)[0])
            check(local == json.loads(records.read(f"train/{stem}.json")),
                  f"Different published checkpoint at {stem}")
            for task in original.TASKS:
                raw = gzip.decompress(records.read(f"dev/{stem}/{task}.jsonl.gz"))
                rows = [json.loads(line) for line in raw.splitlines()]
                check(rows == answers[arm,n,task], f"Different published answers at {stem}/{task}")


def validate_inputs():
    verify_model()
    report = original.HERE/"report"/"audit.json"
    archived = read(report)
    actual, _, _, _, answers = audit(original.run())
    check(all(archived[k] == v for k,v in actual.items()) and len(answers) == 200 and
          original.CONFIG["eval_batch"] == EVAL_BATCH == 50 and original.GRID == GRID,
          "Unverified original CRG experiment")
    verify_published(report.with_name("records.zip"), answers)
    recipe = gen.binding(sha(HERE/"preflight"/gen.ARCHIVE/"dependencies.json"), True)
    shared = {k:recipe[k] for k in ("model","cache_implementation","depth","transformers_sources")}
    code = dict(**shared, tag=TAG, source=sha(Path(__file__)), generation=sha(HERE/"native_generation.py"),
                batch_size=EVAL_BATCH, reference=sha(report), records_sha256=PUBLISHED)
    log("verified_crg", rows=sum(map(len,answers.values())), identity=digest(code))
    return answers, code


def checkpoint(arm, n, step):
    rec, path, _, _ = original.locations(arm,step)
    meta = read(rec)
    check((meta["arm"],meta["examples"],meta["step"],meta["sha256"]) == (arm,n,step,sha(path)),
          "Changed CRG adapter file")
    weights = torch.load(path,map_location="cpu",weights_only=True)
    check(hashes(weights) == meta["branches"] and
          len(meta["branches"]) == (1 if arm == original.MIX else 10), "Wrong CRG factors")
    return meta["sha256"], weights


def model(arm, weights, kind):
    backend = initialize(TAG)
    if kind == "replay":
        merge(backend, weights, 1 if arm==original.MIX else 10)
    else:
        bank = AdapterBank(backend, METHODS[original.method(arm)], gen.DEPTH, 2.)
        for parts in weights.values():
            parts["all"]["history"] = []
        bank.restore(weights)
        bank.set_folded(True)
        check(len(bank.layers)==48 and all(x._merged_base is not None for x in bank.layers.values()),
              "Incorrect CRG fold")
    backend.model.eval()
    check(not any(p.requires_grad for p in backend.model.parameters()), "Unfrozen CRG weights")
    gen.validate_model(backend)
    return backend


@lru_cache(maxsize=10)
def batches(task):
    rows = original.inputs("dev")[task]
    cap = EVAL_TOKENS[task]
    check(cap == original.CAPS[task] and len(rows) == 256, "Different CRG records or cap")
    prompts = [prompt_ids(gen.tokenizer(),r["prompt"],2048-cap) for r in rows]
    order = sorted(range(len(rows)), key=lambda i:len(prompts[i]))
    return [(indices, digest(gen.padded(prompts, indices))) for pos in range(0,len(order),EVAL_BATCH)
            for indices in [order[pos:pos+EVAL_BATCH]]]


def reconstruct(task, rows, blocks):
    items = [None]*len(rows)
    tok = gen.tokenizer()
    for (indices, signature), (key,cap,seqs) in zip(batches(task),blocks,strict=True):
        check(key == signature and cap == original.CAPS[task], "Changed CRG batch")
        steps = len(seqs[0])
        for i,raw in zip(indices,seqs,strict=True):
            seq,_ = truncate(raw,gen.EOS)
            check(len(raw) == steps and all(x==gen.EOS for x in raw[len(seq):]), "Unexpected padding")
            row = gen.item(tok,rows[i],seq,cap)
            valid,correct = score_crg_example(task,row["prediction"],rows[i])
            items[i] = dict(row,format_valid=valid,correct=correct)
        check(max(items[i]["generated_tokens"] for i in indices)==steps, "CRG batch termination")
    check(all(items), "Incomplete CRG batch set")
    return items


def generate(backend, kind, task, rows):
    recorder = gen.Recorder(backend)
    if kind=="primary":
        expected = predict(recorder,task,rows,gen.DEPTH)
    else:
        cfg = SimpleNamespace(device="cuda",max_length=2048,max_new_tokens=0,eval_cache_gib=0.,
                              eval_batch=EVAL_BATCH)
        expected = generate_batched(recorder,rows,cfg,gen.DEPTH,task)
    items = reconstruct(task,rows,recorder.blocks)
    observed = [(x["prediction"],x["finish_reason"],x["generated_tokens"]) if kind=="primary"
                else x["prediction"] for x in items]
    check(observed == expected,"Inconsistent CRG tokenizer or batching")
    return recorder.blocks


def path_for(source):
    return folder()/source["arm"]/str(source["examples"])/source["kind"]/source["task"]


def read_result(source, rows):
    name = path_for(source)
    raw = name.with_suffix(".json.gz")
    receipt = read(name.with_suffix(".json"))
    check(receipt["source"] == source and receipt["sha256"] == sha(raw), "Changed CRG generation")
    return reconstruct(source["task"],rows,json.loads(gzip.decompress(raw.read_bytes())))


def run_point(arm, n, step, code, kinds, *, audit_only):
    key, weights = checkpoint(arm,n,step)
    for kind in kinds:
        backend = None
        for task, rows in original.inputs("dev").items():
            src = dict(arm=arm, examples=n, step=step, model=key, kind=kind, task=task,
                       ids=digest([r["id"] for r in rows]), code=code)
            name = path_for(src)
            if not name.with_suffix(".json").exists():
                check(not audit_only, f"Missing {name}")
                if backend is None:
                    backend = model(arm,weights,kind)
                blocks = generate(backend,kind,task,rows)
                raw = name.with_suffix(".json.gz")
                with atomic(raw) as tmp:
                    tmp.write_bytes(gzip.compress(json.dumps(blocks,separators=(",",":")).encode(),mtime=0))
                write(name.with_suffix(".json"),dict(source=src,sha256=sha(raw),
                                                     gpu=str(torch.cuda.get_device_properties(0).uuid)))
            items = read_result(src,rows)
            if kind == "replay":
                check(items == read_result(dict(src,kind="primary"),rows), "Native CRG replays differ")
                yield key, task, items
        del backend
        gc.collect()
        if not audit_only:
            torch.cuda.empty_cache()
        log("crg_native", arm=arm, examples=n, kind=kind, checkpoint=key)


def comparison(arm,n,key,task,ref,items):
    check([x["id"] for x in ref] == [x["id"] for x in items] and len(items)==256,
          "Mismatched CRG prompts")
    def changed(field):
        return sum(x[field]!=y[field] for x,y in zip(ref,items,strict=True))
    common = [{k:row[k] for k in old} for old,row in zip(ref,items,strict=True)]
    check(all(set(row) == set(old) | {"token_ids"} for old,row in zip(ref,items,strict=True)),
          "Unexpected CRG comparison fields")
    return dict(arm=arm,examples=n,task=task,count=len(ref),
                original_correct=sum(x["correct"] for x in ref),native_correct=sum(x["correct"] for x in items),
                changed_correct=changed("correct"), changed_valid=changed("format_valid"),
                changed_text=changed("prediction"), changed_length=changed("generated_tokens"),
                changed_reason=changed("finish_reason"), model=key, original=digest(ref), native=digest(common),
                native_token_ids=digest([r["token_ids"] for r in items]))


def run(mode, budgets):
    answers, code = validate_inputs()
    table = []
    if mode == "audit":
        check(tuple(budgets)==GRID,"Audit all original budgets together")
    for arm,n,step in original.jobs():
        if n not in budgets:
            continue
        if mode == "inputs":
            checkpoint(arm,n,step)
            continue
        with lock(folder()/arm/str(n)/"worker.lock"):
            for key,task,items in run_point(arm,n,step,code,KINDS,audit_only=mode=="audit"):
                table.append(comparison(arm,n,key,task,answers[arm,n,task],items))
    if mode == "inputs":
        print("Checked",2*len(budgets),"checkpoint files and",sum(len(batches(t)) for t in original.TASKS),
              "batches per endpoint")
    if mode == "audit":
        check(len(table)==200 and sum(r["count"] for r in table)==51200, "Incomplete native reevaluation")
        with atomic(folder()/"comparison.csv") as tmp, tmp.open("w",encoding="utf-8",newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(table[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(table)
        totals = {k:sum(row[k] for row in table) for k in table[0] if k.startswith("changed_")}
        write(folder()/"summary.json",dict(recipe=code, totals=totals, models=20, rows=51200,
                                            comparison=sha(folder()/"comparison.csv")))
        print(totals)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("mode",choices=("inputs","evaluate","audit"))
    cli.add_argument("--budget",type=int,nargs="+",choices=GRID,default=GRID)
    args = cli.parse_args()
    run(args.mode,args.budget)
