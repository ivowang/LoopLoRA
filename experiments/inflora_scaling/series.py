"""Execute a finite list of training and evaluation jobs, one native process per operation."""
from argparse import ArgumentParser
import fcntl
import subprocess
import sys

from experiments.ouro_crg_full_sft.common import log
from .protocol import GRID, LONG, TAGS, check, device, root, settings, stages
from .scope import TRACK


def jobs(tag,budget,prefix):
    """Original exports, including boundaries retained only for immediate scores."""
    check((budget is None)!=(prefix is None), "Choose a budget or prefix")
    if budget is not None:
        return [(budget,s) for s in stages(tag,budget)]
    check(0<prefix<len(settings(tag)[2]), "Existing full-set mixed or empty prefix")
    return [(n,prefix) for n in LONG]


def active_jobs(tag,budget,prefix):
    outputs = jobs(tag,budget,prefix)
    if tag==TRACK:
        return outputs
    check(prefix is None,"Task-count controls are limited to Ouro CRG")
    return [outputs[-1]]


def idle():
    cmd = ["nvidia-smi","-i",device(),"--format=csv,noheader,nounits"]
    result = subprocess.check_output([*cmd,"--query-compute-apps=pid"],text=True)
    check(not result.strip(),"Device in use")


def child(fd,module,tag,*args):
    command = [sys.executable,"-Bu","-m",f"{__package__}.{module}",tag,*args]
    log("child",entry=module,tag=tag,arguments=args,gpu=device())
    if module in ("train","evaluate"):
        idle()
    subprocess.run(command,check=True,stdin=subprocess.DEVNULL,pass_fds=(fd,))


def run(tag,budget,prefix,mode,only=None):
    outputs = active_jobs(tag,budget,prefix)
    args = ["--prefix",str(prefix)] if prefix is not None else ["--budget",str(budget)]
    path = root()/"devices"/(device()+".series")
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd = handle.fileno()
        if mode in ("all","train"):
            child(fd,"train",tag,*args)
        if mode!="cut":
            child(fd,"ledger",tag,*args,"--final")
        if mode=="train":
            return
        if only:
            check(only in outputs and mode=="cut","Not an exported cut")
            outputs = [only]
        for n,k in outputs:
            point = ["--budget",str(n),"--k",str(k)]
            if prefix is not None:
                point.append("--mixed")
            for kind in ("primary","replay"):
                child(fd,"evaluate",tag,*point,"--kind",kind)
            child(fd,"audit",tag,*args,"--only",str(n),str(k))
            log("verified_output",tag=tag,budget=n,k=k,mixed=prefix is not None)
    log("finished_series",tag=tag,budget=budget,prefix=prefix,mode=mode)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    ids = cli.add_mutually_exclusive_group(required=True)
    ids.add_argument("--budget",type=int,choices=GRID)
    ids.add_argument("--prefix",type=int)
    cli.add_argument("--mode",choices=["all","train","evaluate","cut"],default="all")
    cli.add_argument("--only",type=int,nargs=2,metavar=("BUDGET","K"))
    args = cli.parse_args()
    if (args.mode=="cut")!=bool(args.only):
        cli.error("Use --mode cut with --only BUDGET K for a specific committed checkpoint.")
    run(args.tag,args.budget,args.prefix,args.mode,tuple(args.only) if args.only else None)
