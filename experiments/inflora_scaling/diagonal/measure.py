"""Recover one committed stage at a time and run the frozen decoder only on its own task."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch

from experiments.ouro_crg_full_sft.common import atomic, digest, lock, log, read, sha, write
from .. import evaluate
from ..extra.recover import extract, history
from ..extra.schedule import EXTRA, EXTRA_DIR, binding, recovered_home
from ..ledger import load_weights, verify_run
from ..protocol import GRID, HERE, LONG, TAGS, check, device, home, inputs, root, settings
from ..records import responses
from ..series import idle
from ..train import model_path, record_path

DIR = HERE/"diagonal"


def folder(tag,n):
    check(tag in TAGS and n in GRID,"Unknown curriculum")
    return root()/"diagonal"/tag/str(n)


def keys(tag):
    return range(1,len(settings(tag)[2]))  # Last task is already measured at the terminal checkpoint.


def previous(tag,n,k):
    base = EXTRA_DIR if n in EXTRA else HERE
    path = base/"evidence"/tag/f"inflora-{n}-{k:02}.json"
    return read(path) if path.exists() else None


def proof(tag,n,k,r,model):
    check(k in keys(tag) and r["stage"]==k and r["closed"] is not None,"Not a proper stage")
    if r["model"]:
        check(r["model"]==model,"Changed direct export")
    return dict(tag=tag,budget=n,k=k,task=settings(tag)[2][k-1],
                step=r["step"],examples=r["examples"],tokens=r["tokens"],
                training=r["signature"],record=r["record"],model=model,
                factors=digest(r["factors"]),mode="direct" if r["model"] else "history",
                producer=sha(Path(__file__)),recovery_code=binding())


def selection(tag,n):
    if n in LONG:
        # The training ledger exposes only committed cuts. Active runs can grow safely.
        orig,cuts,_ = verify_run(tag,n,tensors=True)
        return orig,{k:r for (budget,k),r in cuts.items() if budget==n},None
    orig,stages,_ = history(tag,n,tensors=True)
    return orig,stages,load_weights(orig,stages[len(stages)],False)


def copy_file(src,dest):
    if not dest.is_file():
        with atomic(dest) as tmp:
            shutil.copyfile(src,tmp)
    check(sha(dest)==sha(src),"Changed copy")


def prepare(tag,n,requested):
    """Authenticate the boundary against its original record, with no training or optimizer."""
    out = folder(tag,n)
    orig,cuts,final = selection(tag,n)
    check(requested and set(requested)<=set(keys(tag)) and set(requested)<=cuts.keys(),
          "All requested pre-terminal stages must be committed")
    check(len(requested)==len(set(requested)),"Duplicated stage")
    todo = []
    for k in requested:
        r = cuts[k]
        g = r["step"]
        dest = model_path(out,g)
        if n in LONG:
            copy_file(model_path(orig,g),dest)
        elif not dest.exists():
            tensors = extract(final,r["factors"])
            with atomic(dest) as tmp, tmp.open("wb") as stream:
                torch.save(tensors,stream)
        key = sha(dest)
        load_weights(out,dict(r,model=key),False)
        receipt = proof(tag,n,k,r,key)
        f = out/"stages"/f"{k:02}.json"
        if f.exists():
            check(read(f)==receipt,"Different previously prepared checkpoint")
        else:
            write(f,receipt)
        data = previous(tag,n,k)
        if data is None:
            todo.append(k)
            continue
        check(all(data[name]==receipt[name] for name in
                  ("tag","budget","k","step","model","record","training","tokens","examples")),
              "Different historical source")
        source = recovered_home(tag,n) if n in EXTRA else orig
        for kind in evaluate.KINDS:
            where = evaluate.directory(source,g,kind)
            target = evaluate.directory(out,g,kind)
            for file in responses(tag,where,receipt["task"]):
                copy_file(file,target/file.relative_to(where))
    log("diagonal_ready",tag=tag,budget=n,stages=list(requested),generate=todo)
    return todo


def checkpoint(tag,n,k,mixed):
    check(k in keys(tag) and not mixed,"Only the current InfLoRA task")
    out = folder(tag,n)
    stage = read(out/"stages"/f"{k:02}.json")
    path = record_path(home(tag,n),stage["step"])
    r = dict(read(path),record=sha(path))
    check(stage==proof(tag,n,k,r,stage["model"]),"Wrong stage")
    return out,dict(r,model=stage["model"])


def decode(tag,n,k,kind):
    """Restrict the list of development sets, leaving native merge, batches and scoring intact."""
    check(k in keys(tag) and kind in evaluate.KINDS,"Invalid diagonal request")
    model,bench,tasks,depth = settings(tag)
    dev = inputs(tag,"dev")[k-1]
    def one(t):
        check(t==tag,"Unexpected model")
        return model,bench,(tasks[k-1],),depth
    def dataset(t,split):
        check(t==tag and split=="dev","Only the matched development split")
        return [dev]
    with (patch.object(evaluate,"cut",checkpoint),patch.object(evaluate,"settings",one),
          patch.object(evaluate,"inputs",dataset)):
        evaluate.evaluate(tag,n,k,False,kind)


def run(tag,n,requested):
    gpu = device()
    target = root()/"devices"/(gpu+".series")
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("a") as handle, lock(folder(tag,n)/"measure.lock"):
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo = prepare(tag,n,requested)
        for k in todo:
            for kind in evaluate.KINDS:
                idle()
                cmd = [sys.executable,"-Bu","-m",f"{__package__}.measure",tag,str(n),
                       "--stage",str(k),"--op",kind]
                subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,pass_fds=(handle.fileno(),))
            log("diagonal_done",tag=tag,budget=n,k=k,task=settings(tag)[2][k-1])
    log("finished_series",tag=tag,budget=n,stages=list(requested),mode="diagonal")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("tag",choices=TAGS)
    p.add_argument("budget",type=int,choices=GRID)
    p.add_argument("--stage",nargs="+",type=int)
    p.add_argument("--op",choices=("run","prepare",*evaluate.KINDS),default="run")
    args = p.parse_args()
    requested = args.stage or list(keys(args.tag))
    if args.op=="prepare":
        prepare(args.tag,args.budget,requested)
    elif args.op=="run":
        run(args.tag,args.budget,requested)
    else:
        check(len(requested)==1,"Run one task in each native process")
        with lock(root()/"devices"/device()):
            decode(args.tag,args.budget,requested[0],args.op)
