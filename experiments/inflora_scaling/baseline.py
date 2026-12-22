"""Read-only native full-set LoRA controls. No dependency on old sequential scores."""
from argparse import ArgumentParser
from math import isclose

from experiments.ouro_crg_full_sft.common import digest
from experiments.peft_replication import crg_native_replay as cache
from experiments.peft_replication.audit import verify
from experiments.peft_replication.evidence import chain
from experiments.peft_replication.ledger import dependencies
from experiments.peft_replication.variant import native_ouro
from looplora.scoring import score_task, task_metric
from .protocol import (GRID, HERE, TAGS, check, crg, csv_file, inputs, read_csv, rep,
                       settings, target)


def entry(tag, n, task, rows, items, key, step):
    check([r["id"] for r in rows] == [r["id"] for r in items], "Control IDs")
    texts = [r["prediction"] for r in items]
    return dict(tag=tag,budget=n,step=step,tokens=target(tag,n),task=task,
                metric="pass@1" if tag.endswith("crg") else task_metric(task),
                rows=len(items),score=100*score_task(task,texts,rows),model=key,
                ids=digest([r["id"] for r in rows]),responses=digest(items),texts=digest(texts))


def original_crg():
    tag = "ouro-crg"
    answers, code = cache.validate_inputs()
    truth = {(int(r["examples"]),r["task"]):r for r in
             read_csv(rep.HERE/"diagnostics/ouro-crg-dynamic/comparison.csv") if r["arm"]=="mixed"}
    dev = dict(zip(settings(tag)[2],inputs(tag,"dev"),strict=True))
    for n in GRID:
        step = crg.STEPS[n]
        for key,task,items in cache.run_point("mixed",n,step,code,cache.KINDS,audit_only=True):
            r = cache.comparison("mixed",n,key,task,answers["mixed",n,task],items)
            check({a:str(b) for a,b in r.items()}==truth[n,task] and
                  all(not v for k,v in r.items() if k.startswith("changed_")), "CRG replay")
            yield entry(tag,n,task,dev[task],items,key,step)


def replication(tag):
    check(not tag.startswith("ouro") or native_ouro(tag), "Native Ouro root required")
    dependencies(tag, archived=True, full=True)
    records = chain(tag,"mixed",recovery=True,tensors=True)
    check(set(GRID)<=set(records), "Incomplete mixed checkpoints")
    dev = inputs(tag,"dev")
    old = {(int(r["examples"]),r["task"]):r for r in
           read_csv(rep.HERE/"report"/tag/"scores.csv") if r["arm"]=="mixed"}
    for n in GRID:
        rec = records[n]
        check(rec["tokens"]==target(tag,n), "Control token count")
        if tag=="inkling-trace":
            from experiments.peft_replication.trace_provenance import receipt
            for kind in ("primary","replay"):
                check(receipt("mixed",n,kind)["model_sha256"]==rec["model"], "TRACE vocabulary")
        for task,rows in zip(settings(tag)[2],dev,strict=True):
            primary, replay = [verify(tag,n,"mixed",rec,task,rows,kind=mode)[0]
                               for mode in ("primary","replay")]
            check(primary==replay, "Baseline generation mismatch")
            row = entry(tag,n,task,rows,primary,rec["model"],rec["step"])
            if (n,task) in old:
                r = old[n,task]
                check(isclose(row["score"],float(r["score_pct"]),abs_tol=1e-10) and
                      row["texts"]==r["texts"] and r["model"]==rec["model"],"Published score changed")
            yield row


def run(tag):
    rows = list(original_crg() if tag=="ouro-crg" else replication(tag))
    check([(r["budget"],r["task"]) for r in rows]==[(n,t) for n in GRID for t in settings(tag)[2]],
          "Baseline coverage")
    csv_file(HERE/"controls"/f"{tag}.csv",rows)
    print(tag,len(rows),sum(r["rows"] for r in rows),"mixed responses verified")


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("tag",choices=TAGS)
    run(parser.parse_args().tag)
