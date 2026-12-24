"""Export immutable historical InfLoRA updates, with the original journal as the reference."""
from argparse import ArgumentParser

import torch

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from ..engine import fingerprints
from ..ledger import load_weights, verify_run
from ..preflight import same
from ..protocol import HERE, LONG, TAGS, check, csv_file, home, plan, read_csv, settings
from ..train import model_path, record_path
from .schedule import EXTRA, point, recovered_home


def extract(weights,expected):
    """Count nonzero updates per projection, since some layers can receive rank zero."""
    check(weights.keys()==expected.keys(),"Wrong projection set")
    result = {}
    for name,state in weights.items():
        check(set(state)=={"updates","subspace"} and state["subspace"] is None,"Not inference weights")
        selected = state["updates"][:len(expected[name])]
        # Fresh storage avoids carrying any later update in a view of a larger tensor.
        result[name] = dict(subspace=None,updates=[(a.clone(),b.clone()) for a,b in selected])
    check(fingerprints(result,False)==expected,"Extracted factors differ from the stage journal")
    return result


def history(tag,n,*,tensors=False):
    """Read only the original training run. All journal links and final factors must agree."""
    t = len(settings(tag)[2])
    orig,cuts,cal = verify_run(tag,n,tensors=tensors,final=tensors)
    schedule = plan(tag,n)
    check((n,t) in cuts and len(cal)==t and len(schedule.ends)==t,"Incomplete original run")
    last = cuts[n,t]
    published = read(HERE/"evidence"/tag/f"inflora-{n}-{t:02}.json")
    check((published["record"],published["model"],published["training"],published["schedule"])==
          (last["record"],last["model"],last["signature"],schedule.key),"Different series A source")
    rows = {}
    micro = 0
    for f in sorted((orig/"records").glob("*.json")):
        rec = read(f)
        micro += sum(u["micro"] for u in rec["updates"])
        g = rec["step"]
        if g not in schedule.ends:
            continue
        k = schedule.ends[g]
        check(rec["closed"] is not None and rec["stage"]==k and f==record_path(orig,g),
              "Not a task boundary")
        if n in EXTRA:
            spec = point(tag,n,k)
            check((g,rec["examples"],rec["tokens"])==tuple(int(spec[x]) for x in
                  ("updates","actual_examples","target_tokens")) and
                  digest(schedule.batches[:g])==spec["inflora_sha256"],"Unmatched serial stop")
            check((rec["model"] is None)==(k<t),"Unexpected original export")
        rows[k] = dict(rec,record=sha(f),micro=micro)
    check(rows[t]==last and list(rows)==list(range(1,t+1)),"Missing original stages")
    return orig,rows,cal


def receipt(tag,n,k,rec,last,model):
    return dict(tag=tag,budget=n,k=k,step=rec["step"],record=rec["record"],
                training=rec["signature"],final_model=last["model"],model=model,
                factors=digest(rec["factors"]),projections=len(rec["factors"]),
                updates=sum(map(len,rec["factors"].values())))


def build(tag,n):
    """Write only to the separate recovered tree. No optimizer, calibration or training."""
    where = recovered_home(tag,n)
    orig,rows,_ = history(tag,n,tensors=True)
    t = len(rows)
    final = load_weights(orig,rows[t],False)
    write(where/"manifest.json",read(orig/"manifest.json"))
    proofs = []
    for k in range(1,t):
        rec = rows[k]
        out = model_path(where,rec["step"])
        state = extract(final,rec["factors"])
        if not out.exists():
            with atomic(out) as tmp, tmp.open("wb") as stream:
                torch.save(state,stream)
        r = dict(rec,model=sha(out))
        check(same(load_weights(where,r,False),state),"Different saved stage")
        proofs.append(receipt(tag,n,k,rec,rows[t],r["model"]))
    path = where/"recovery.json"
    check(not path.exists() or read(path)==proofs,"Existing receipts differ")
    write(path,proofs)
    return proofs


def recover(tag,n,*,tensors=False):
    """Resolve a cut for evaluation or for offline reconstruction from the original ZIP."""
    where = recovered_home(tag,n)
    orig,rows,cal = history(tag,n)
    check(read(where/"manifest.json")==read(orig/"manifest.json"),"Original manifest mismatch")
    proofs = read(where/"recovery.json")
    check(len(proofs)==len(rows)-1,"Missing recovered cuts")
    cuts = {}
    for k,p in enumerate(proofs,1):
        r = rows[k]
        check(len(p["model"])==64 and p==receipt(tag,n,k,r,rows[len(rows)],p["model"]),
              "Wrong historical stage")
        cuts[n,k] = dict(r,model=p["model"])
        if tensors:
            load_weights(where,cuts[n,k],False)
    return where,cuts,cal


def compare_exports(tag,n):
    """Control test on a run that really exported every stage at training time."""
    check(n in LONG,"Direct stage exports required")
    orig,rows,_ = history(tag,n,tensors=True)
    final = load_weights(orig,rows[len(rows)],False)
    for k,rec in rows.items():
        restored = extract(final,rec["factors"])
        check(same(restored,load_weights(orig,rec,False)),f"Direct export mismatch at {k}")
    print(tag,n,len(rows),"original stage exports identical")


def index():
    rows = []
    for tag in TAGS:
        for n in EXTRA:
            rows.extend(read(recovered_home(tag,n)/"recovery.json"))
    check([(r["tag"],r["budget"],r["k"]) for r in rows]==
          [(tag,n,k) for tag in TAGS for n in EXTRA for k in range(1,len(settings(tag)[2]))],
          "Incomplete recovered model set")
    out = HERE/"extra"/"recovered.csv"
    if out.exists():
        check(read_csv(out)==[{k:str(v) for k,v in r.items()} for r in rows],"Published receipts differ")
    csv_file(out,rows)
    print(len(rows),"verified cuts,",sum(r["projections"] for r in rows),"projections")


if __name__=="__main__":
    cli = ArgumentParser()
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("index")
    for name in ("build","compare"):
        p = sub.add_parser(name)
        p.add_argument("tag",choices=TAGS)
        if name=="compare":
            p.add_argument("budget",type=int,choices=LONG)
    args = cli.parse_args()
    if args.action=="index":
        index()
    elif args.action=="compare":
        compare_exports(args.tag,args.budget)
    else:
        for budget in EXTRA:
            print(args.tag,budget,len(build(args.tag,budget)),"recovered")
