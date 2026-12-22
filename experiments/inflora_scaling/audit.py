"""Re-score both reads of every task, including held-out future tasks, before publication."""
from argparse import ArgumentParser

from experiments.ouro_crg_full_sft.common import digest, log, read, sha, write
from experiments.peft_replication.audit import response_counts
from .baseline import entry
from .evaluate import KINDS, code_id, directory, match, source, verified
from .ledger import verify_run
from .protocol import GRID, HERE, TAGS, check, inputs, settings


def artifact(tag,n,k,mixed):
    return HERE/"evidence"/tag/f"{'lora' if mixed else 'inflora'}-{n}-{k:02}.json"


def review(tag,n,k,where,r,mixed,cal,dev):
    tasks = settings(tag)[2]
    table = []
    projections = set()
    for task,rows in zip(tasks,dev,strict=True):
        pair = []
        for kind in KINDS:
            folder = directory(where,r["step"],kind)
            src = source(tag,n,k,mixed,r,kind,task,rows)
            pair.append(verified(folder,src,rows,r["signature"]))
        (a,items),(b,again) = pair
        match(a,b)
        check(items==again and a["sha256"]==b["sha256"],"Non-identical raw answers")
        projections.add(a["projection_sha256"])
        item = entry(tag,n,task,rows,items,r["model"],r["step"])
        item.update(tokens=r["tokens"], **response_counts(items),
                    output_tokens=sum(x["generated_tokens"] for x in items),
                    primary=digest(a),replay=digest(b))
        table.append(item)
    check(len(projections)==1 and len(cal)>=k*(not mixed), "Incomplete projection or history")
    spec = read(where/"manifest.json")
    check(spec["pilot"]==sha(HERE/"preflight"/tag/(spec["method"]+".json")), "Unpublished preflight")
    return dict(tag=tag,budget=n,k=k,method=spec["method"],training=r["signature"],
                trainer=spec["trainer"],model=r["model"],step=r["step"],record=r["record"],
                merged=projections.pop(),schedule=spec["schedule"],decoder=digest(code_id()),
                examples=r["examples"],tokens=r["tokens"],microbatches=r["micro"],
                calibration=cal[:k] if not mixed else [],scores=table)


def run(tag,budget,prefix,only=None):
    mixed = prefix is not None
    where,cuts,cal = verify_run(tag,budget,prefix,tensors=True,final=not only)
    points = (only,) if only else list(cuts)
    check(points and all(item in cuts for item in points),"Not committed")
    dev = inputs(tag,"dev")
    for n,k in points:
        report = review(tag,n,k,where,cuts[n,k],mixed,cal,dev)
        dest = artifact(tag,n,k,mixed)
        if dest.is_file():
            check(report==read(dest),"Reanalysis disagrees with published result")
        else:
            write(dest,report)
        log("audited",tag=tag,budget=n,k=k,mixed=mixed,digest=sha(dest),
            rows=sum(v["rows"] for v in report["scores"]))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    ids = cli.add_mutually_exclusive_group(required=True)
    ids.add_argument("--budget",type=int,choices=GRID)
    ids.add_argument("--prefix",type=int)
    cli.add_argument("--only",type=int,nargs=2)
    args = cli.parse_args()
    run(args.tag,args.budget,args.prefix,tuple(args.only) if args.only else None)
