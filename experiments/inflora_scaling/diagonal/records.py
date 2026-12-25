"""Reproduce each immediate score from its exact training record and two independent decodes."""
from argparse import ArgumentParser
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from experiments.ouro_peft_order.archive import unpack, write_zip
from experiments.peft_replication.audit import TRACE_EXACT_MATCH_TASKS, response_counts
from .. import evaluate, records
from ..baseline import entry
from ..extra.recover import history
from ..ledger import load_weights
from ..protocol import GRID, HERE, TAGS, check, inputs, root, settings
from ..trace_formats import inspect
from .measure import DIR, folder, keys, previous, proof


def archive(tag,n):
    return DIR/"records"/tag/f"{n}.zip"


def evidence(tag,n):
    return DIR/"evidence"/tag/f"{n}.json"


def score(tag,n,k,where,r,task,dev,lora=False):
    """Use the raw strings for all main scores. Keep the TRACE sensitivity check separate."""
    pair = []
    for kind in evaluate.KINDS:
        src = evaluate.source(tag,n,k,lora,r,kind,task,dev)
        dest = evaluate.directory(where,r["step"],kind)
        pair.append(evaluate.verified(dest,src,dev,r["signature"]))
    (a,items),(b,again) = pair
    evaluate.match(a,b)
    check(items==again and a["sha256"]==b["sha256"],"Different answers in immediate replay")
    item = entry(tag,n,task,dev,items,r["model"],r["step"])
    item.update(tokens=r["tokens"],**response_counts(items),
                output_tokens=sum(x["generated_tokens"] for x in items),primary=digest(a),replay=digest(b))
    trimmed = item["score"]
    if tag.endswith("-trace") and (task=="ScienceQA" or task.casefold() in TRACE_EXACT_MATCH_TASKS):
        w = inspect(task,[x["prediction"] for x in items],dev)
        check(abs(100*w["raw_correct"]/len(dev)-item["score"])<1.e-10,"Different strict score")
        trimmed = 100*(w["trimmed_correct"]/len(dev))
    return item,a["projection_sha256"],trimmed


def verify_rows(tag,n,*,tensors):
    orig,stages,_ = history(tag,n,tensors=tensors)
    work = folder(tag,n)
    data = []
    files = []
    dev = inputs(tag,"dev")
    t = len(stages)
    final = read(HERE/"evidence"/tag/f"inflora-{n}-{t:02}.json")
    for k,task in enumerate(settings(tag)[2],1):
        r = stages[k]
        if k<t:
            where = work
            path = work/"stages"/f"{k:02}.json"
            files.append(path)
            saved = read(path)
            check(saved==proof(tag,n,k,r,saved["model"]),"Unverified boundary identity")
            r = dict(r,model=saved["model"])
            if tensors:
                load_weights(where,r,False)
            for kind in evaluate.KINDS:
                loc = evaluate.directory(where,r["step"],kind)
                files.extend(records.responses(tag,loc,task))
            prior = previous(tag,n,k)
        else:
            where,prior = orig,final
        item,merged,trimmed = score(tag,n,k,where,r,task,dev[k-1])
        if prior is not None:
            check(prior["scores"][k-1]==item and prior["merged"]==merged and
                  prior["record"]==r["record"] and prior["training"]==r["signature"],
                  "Archived stage or original pass differs")
        data.append(dict(k=k,record=r["record"],training=r["signature"],examples=r["examples"],
                         merged=merged,trimmed=trimmed,**item))
    check(data[-1]["score"]==final["scores"][-1]["score"],"Last task identity")
    return dict(tag=tag,budget=n,method="inflora",training=final["training"],terminal=final["model"],
                decoder=digest(evaluate.code_id()),producer=sha(DIR/"measure.py"),scores=data),files


def check_zip(tag,n,path,expected):
    with TemporaryDirectory() as tmp,patch.dict(os.environ,INF_ROOT=tmp):
        unpack(records.archive(tag,n,None),root())
        count = unpack(path,root())
        result,files = verify_rows(tag,n,tensors=False)
        check(result==expected and len(set(files))==len(files)==count and all(f.is_file() for f in files),
              "Wrong diagonal package or evidence")
        return dict(tag=tag,budget=n,tasks=len(result["scores"]),
                    answers_per_pass=sum(s["rows"] for s in result["scores"]),sha256=sha(path))


def verify(tag,n):
    return check_zip(tag,n,archive(tag,n),read(evidence(tag,n)))


def pack(tag,n):
    result,files = verify_rows(tag,n,tensors=True)
    target = archive(tag,n)
    out = evidence(tag,n)
    check(not out.exists() or read(out)==result,"Inconsistent old scores")
    with atomic(target) as tmp:
        write_zip(tmp,{f.relative_to(root()):f for f in files})
        summary = check_zip(tag,n,tmp,result)
        check(not target.exists() or sha(target)==summary["sha256"],"Existing package changed")
    write(out,result)
    return summary


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("action",choices=("pack","verify"))
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("budgets",nargs="+",type=int,choices=GRID)
    a = cli.parse_args()
    for n in a.budgets:
        print((pack if a.action=="pack" else verify)(a.tag,n),flush=True)
