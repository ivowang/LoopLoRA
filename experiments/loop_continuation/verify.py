"""Rebuild the statistical results from the public numeric records and audit them independently."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from . import additive_report, estimate, evidence, factorial, generate, measure, numerics, selection, third, report as summary
from .evidence import check, sha, read

HERE=generate.HERE
CATEGORIES=("observed","forecast","approximation","summary")


def compare_tree(a,b):
    def tree(folder):
        return {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    x,y=tree(a),tree(b)
    delta={k for k in set(x)|set(y) if x.get(k)!=y.get(k)}
    check(x and not delta,f"Reproduction changed {sorted(delta)}")
    return x


def loss_audit(d,when,row):
    """Recount directly by question, without broadcasting indices or reducing masks."""
    fields="learned lost covered at_repair at_pick return_c pick_return_c flip_to_c pick_flip_to_c"
    s={k:0 for k in fields.split()}
    start=0
    for q,n in enumerate(d["length"]):
        base=start
        start+=n
        grades=d["passed"][:,q]
        if not grades[0]:
            continue
        s["learned"]+=1
        failed=[j for j,value in enumerate(grades) if not value]
        if not failed or (when=="final" and grades[-1]):
            continue
        s["lost"]+=1
        s["covered"]+=int(any(d["repair"][base:start]))
        t=failed[0] if when=="first" else len(grades)-1
        pos=d["first"][t,q]
        if pos>=n or not d["repair"][base+pos]:
            continue
        s["at_repair"]+=1
        picked=int(d["pick"][base+pos])
        s["at_pick"]+=picked
        if d["hit_c"][t,q]:
            s["return_c"]+=1
            s["pick_return_c"]+=picked
            if d["first"][0,q]>pos:
                s["flip_to_c"]+=1
                s["pick_flip_to_c"]+=picked
    check(all(s[k]==int(row[k]) for k in s),f"Inconsistent {when} loss attribution")


def risk_audit(d,i,rows):
    risk={(int(r["q"]),int(r["k"])):r for r in rows}
    check(len(risk)==len(rows),"Repeated forecast")
    start=j=0
    for q,n in enumerate(d["length"]):
        base=start
        start+=n
        selected=np.flatnonzero(d["pick"][base:start])
        if not len(selected):
            continue
        check(len(selected)==1,"Multiple picks")
        pos=selected.item()
        for k in range(i+1,10):
            if not d["passed"][:k-i+1,q].all():
                break
            row=risk.pop((q,k),None)
            check(row is not None and int(row["pos"])==pos and row["group"]==d["group"][q].decode()
                  and int(row["y"])==1-d["passed"][k-i+1,q]
                  and int(row["reachable"])==int(d["first"][k-i,q]>=pos),"Invalid risk set or label")
            for field in ("nn","on","no","now_gap","current_c","now_third"):
                column=field if field!="now_third" else "third_gap"
                check(float(row[column])==float(d[field][k-i-1,j]),"Forecast reads the wrong time")
        j+=1
    check(not risk,"Unaccounted-for forecast")


def read_csv(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",newline="") as f:
        return list(csv.DictReader(f))


def check_predictors(predictions,metrics,groups):
    """Audit fold assignment, overlap exclusion and pooled scores against sklearn."""
    for r in predictions:
        train=r["split"]=="train"
        want=int(sha256(r["group"].encode()).hexdigest(),16)%5 if train else -1
        check(int(r["fold"])==want,"Incorrect prompt fold")
        check((r["status"]=="dev_overlap")==bool(train and r["group"] in groups),
              "Incomplete development exclusion")
        check(r["status"]!="ok" or int(r["k"])>=3,"Scored before any historical outcome")
    for row in metrics:
        if row["level"]!="overall":
            continue
        data=[r for r in predictions if r["arm"]==row["arm"] and r["split"]==row["split"]
              and r["status"]=="ok" and (row["subset"]=="all" or r["reachable"]=="1")]
        y=np.asarray([int(r["y"]) for r in data])
        check(len(y)==int(row["scored_n"]) and y.sum()==int(row["scored_events"]),"Wrong denominator")
        if row["status"]!="ok":
            check(not row["ll_base"] and not row["ap_on"],"Unreported sparse stratum")
            continue
        for name in ("base","on","no","both","flex","flex_on"):
            p=np.array([float(r["p_"+name]) for r in data])
            for key,actual in [("ll_",log_loss(y,p)),("ap_",average_precision_score(y,p))]:
                check(math.isclose(float(row[key+name]),actual,rel_tol=1.e-9,abs_tol=1.e-11),
                      f"Forecast metric mismatch for {key}{name}")


def switch_audit(panels,steps):
    """The same microbatch may cover many errors but is executed once for each mask."""
    check([r["i"] for r in steps]==sorted(panels),"Incomplete switch timing records")
    count=0
    for r in steps:
        ks=panels[r["i"]]["k"]
        n,batches,rows=len(ks),r["batches"],r["rows"]
        check(n==r["pairs"] and 4*n==r["control_scores"] and
              len(set(ks))<=batches<=n<=rows<=64*batches and
              16*batches==r["full_forwards"] and 16*rows==r["examples"] and
              math.isfinite(r["elapsed"]) and r["elapsed"]>=0,"Inconsistent switch accounting")
        count+=n
    return count


def audit(report,records):
    pred=read_csv(report/"forecast"/"predictions.csv.gz")
    metrics=read_csv(report/"forecast"/"metrics.csv")
    check_predictors(pred,metrics,set(read(records/"dev-prompts.json")))
    by_task=defaultdict(list)
    for r in pred:
        by_task[r["arm"],r["split"],int(r["i"])].append(r)
    obs=read_csv(report/"observed"/"coverage.csv")
    check(len(obs)==144,"Incomplete coverage")
    coverage={(r["arm"],r["split"],int(r["i"]),r["when"]):r for r in obs}
    signatures={}
    calls=local_rows=0
    for arm in generate.ARMS:
        switches=read(records/f"{arm}-calls.json")
        scores=evidence.unpack(records/f"{arm}-calls.npz",switches["file"])
        check(sorted(scores)==list(range(1,10)),"Missing switch panel")
        check(switches["program"]=={k:sha(HERE/(k+".py")) for k in ("factorial","exchange")},
              "Changed switch program")
        calls+=switch_audit(scores,switches["steps"])
        local_rows+=read(records/f"{arm}-precision.json")["stats"][0]["rows"]
        meta=read(records/f"{arm}-calibration.json")
        evidence.validate_audit(meta["panels"],meta["audit"]["results"])
        check(meta["replay"]["start"]==15600 and meta["replay"]["end"]==15601,"Wrong local step")
        for split in evidence.SPLITS:
            panels,_=evidence.load(arm,split,True,records)
            for i,d in panels.items():
                key=(arm,split,i)
                for when in ("first","final"):
                    loss_audit(d,when,coverage[(*key,when)])
                risk_audit(d,i,by_task.pop(key,[]))
                sig=sha256(d["group"].tobytes()+d["length"].tobytes()).hexdigest()
                check(signatures.setdefault((split,i),sig)==sig,"Question identities differ between arms")
    check(not by_task,"Unexpected forecast groups")
    return dict(label_panels=len(coverage),forecast_rows=len(pred),switch_cases=calls,control_scores=4*calls,
                precision_positions=local_rows,scored_rows=sum(r["status"]=="ok" for r in pred))


def run(seal=False):
    report=measure.REPORT
    records=evidence.RECORDS
    hashes={}
    for path in [records/"dev-prompts.json",records/third.SOURCE,*[records/f"{a}-{s}.json" for a in generate.ARMS
                     for s in ("probe","calibration","calls","precision","addition")],*sorted(records.glob("*.npz"))]:
        hashes[str(path.relative_to(HERE))]=sha(path)
    evidence_count=2+len(generate.ARMS)*11
    check(len(hashes)==evidence_count,"Missing numeric evidence")
    stats=audit(report,records)
    with TemporaryDirectory() as tmp:
        dst=Path(tmp)
        measure.run(out=dst)
        estimate.run(out=dst)
        summary.run(out=dst)
        factorial.run(out=dst)
        numerics.run(out=dst)
        selection.run(out=dst)
        third.run(out=dst)
        additive_report.run(out=dst)
        for sub in CATEGORIES:
            for k,v in compare_tree(report/sub,dst/sub).items():
                hashes[f"report/{sub}/{k}"]=v
        for split in ("train","dev"):
            f=f"tasks-{split}.md"
            check(sha(report/f)==sha(dst/f),"Different task tables")
            hashes["report/"+f]=sha(report/f)
    proof=dict(bootstrap_draws=2000,arms=list(generate.ARMS),sha256=hashes,**stats)
    record=report/"verified.json"
    if seal:
        evidence.write(record,proof)
    else:
        check(proof==read(record),"Different verification manifest")
    print("Independently recounted loss panels and rolling risks",stats)
    print("Byte-identical statistical files",len(hashes)-evidence_count)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seal",action="store_true",help="Write the manifest after exact reproduction")
    run(**vars(cli.parse_args()))
