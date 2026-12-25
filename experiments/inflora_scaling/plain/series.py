"""A full serial LoRA run. Only predictions are restricted by the analysis scope."""
from argparse import ArgumentParser
import fcntl
import subprocess
import sys

from experiments.ouro_crg_full_sft.common import lock, log
from ..protocol import GRID, check, device, root
from ..series import idle
from .runtime import T, decode, fit, resolve


def run(n):
    gpu = device()
    path = root()/"devices"/(gpu+".series")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def child(op,k=None):
            idle()
            cmd = [sys.executable,"-Bu","-m",f"{__package__}.series",str(n),"--op",op]
            if k:
                cmd.extend(["--k",str(k)])
            log("child",gpu=gpu,budget=n,k=k,entry=op)
            subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,pass_fds=(handle.fileno(),))
        child("train")
        child("validate")
        for k in range(1,T+1):
            child("primary",k)
            child("replay",k)
            log("plain_evaluated",budget=n,k=k)
    log("finished_series",tag="ouro-crg",budget=n,mode="sequential_lora")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("budget",type=int,choices=GRID)
    p.add_argument("--op",choices=("series","train","validate","primary","replay"),default="series")
    p.add_argument("--k",type=int,choices=range(1,T+1))
    args = p.parse_args()
    check((args.k is not None)==(args.op in ("primary","replay")),"Expected one inference stage")
    if args.op=="series":
        run(args.budget)
    elif args.op=="validate":
        resolve(args.budget,tensors=True)
    else:
        with lock(root()/"devices"/device()):
            if args.op=="train":
                fit(args.budget)
            else:
                decode(args.budget,args.k,args.op)
