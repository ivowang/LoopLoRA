"""Finite native jobs for the three additional task-count curves."""
from argparse import ArgumentParser
import fcntl
import subprocess
import sys

from experiments.ouro_crg_full_sft.common import lock, log
from ..protocol import TAGS, check, device, root
from ..series import idle
from .schedule import EXTRA


def series(tag,budget,prefix,only=None):
    from .runtime import jobs
    selections = jobs(tag,budget,prefix)
    if only:
        check(only in selections,"Not a proper prefix")
        selections = [only]
    gpu = device()
    path = root()/"devices"/(gpu+".series")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def child(op,n=None,k=None):
            args = [sys.executable,"-Bu","-m",f"{__package__}.series",tag,"--op",op]
            args += ["--prefix",str(prefix)] if prefix else ["--budget",str(budget)]
            if n:
                args.extend(["--only",str(n),str(k)])
            log("child",entry=op,tag=tag,budget=n,k=k,gpu=gpu)
            if op in ("train","primary","replay"):
                idle()
            subprocess.run(args,check=True,stdin=subprocess.DEVNULL,pass_fds=(handle.fileno(),))
        if prefix and not only:
            child("train")
        child("validate")
        for n,k in selections:
            for op in ("primary","replay","audit"):
                child(op,n,k)
    log("finished_series",tag=tag,budget=budget,prefix=prefix,only=only,mode="extra")


def main():
    from . import runtime
    p = ArgumentParser()
    p.add_argument("tag",choices=TAGS)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--budget",type=int,choices=EXTRA)
    group.add_argument("--prefix",type=int)
    p.add_argument("--op",choices=("series","train","validate","primary","replay","audit"),default="series")
    p.add_argument("--only",type=int,nargs=2,metavar=("BUDGET","K"))
    a = p.parse_args()
    work = runtime.jobs(a.tag,a.budget,a.prefix)
    only = tuple(a.only) if a.only else None
    check(not only or only in work,"Invalid selected stage")
    if a.op=="series":
        series(a.tag,a.budget,a.prefix,only)
    elif a.op=="validate":
        runtime.resolve(a.tag,a.budget,a.prefix,tensors=True)
        log("validated",tag=a.tag,budget=a.budget,prefix=a.prefix)
    elif a.op=="train":
        check(a.prefix and not only,"No additional InfLoRA training")
        with lock(root()/"devices"/device()):
            runtime.fit(a.tag,a.prefix)
    else:
        check(only in work,"Expected a single point")
        if a.op=="audit":
            runtime.publish(a.tag,*only,a.prefix is not None)
        else:
            with lock(root()/"devices"/device()):
                runtime.decode(a.tag,*only,a.prefix is not None,a.op)


if __name__=="__main__":
    main()
