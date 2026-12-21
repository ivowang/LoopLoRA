"""Run native serial endpoints or evaluate committed mixed checkpoints on one GPU."""
from argparse import ArgumentParser
import fcntl
import os
import subprocess
import sys

from experiments.ouro_crg_full_sft.common import lock, log, read
from .evidence import chain, directory
from .ledger import dependencies
from .protocol import GRID, TAGS, check, root, settings
from .variant import native_ouro

MODES = ("none", "cl", "available", "both", "mixed")


def device():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(gpu in tuple("01234567") and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
          "Allocate exactly one physical GPU in PCI bus order")
    return gpu


def idle(gpu):
    base = ["nvidia-smi", "-i", gpu, "--format=csv,noheader,nounits"]
    def query(what):
        return subprocess.check_output(base + [what], text=True).strip()
    check(not query("--query-compute-apps=pid") and int(query("--query-gpu=memory.used")) <= 400,
          f"GPU {gpu} already in use")


def run_child(fd, module, label, *args):
    """Isolate the native training and generation contexts in distinct processes."""
    out = root()/"logs"/(label+".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    idle(device())
    cmd = [sys.executable, "-Bu", "-m", f"{__package__}.{module}", *args]
    log("start_child", module=module, arguments=args, output=out.name, gpu=device())
    with out.open("a") as fp:
        if module in ("trace_decode", "inkling_decode"):
            # A budget has one generation log. Keep each model load and its batches
            # contiguous even if a serial trial reaches evaluation during a mixed run.
            # The child inherits this lock through stdout.
            fcntl.flock(fp, fcntl.LOCK_EX)
        subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                       pass_fds=(fd,), check=True)


def trial(tag, n, evaluate, archived, fd):
    check(n in GRID and tag in TAGS and evaluate in MODES, "Invalid trial")
    ouro = tag == "ouro-trace"
    identity = dependencies(tag, archived=archived)
    arm = f"cl{n//1000:03d}"
    log("trial", tag=tag, arm="mixed" if evaluate == "mixed" else arm,
        examples=n, identity=identity, evaluate=evaluate)
    if evaluate == "mixed":
        check(not ouro, "Use native_decode for Ouro mixed checkpoints")
        mixed = chain(tag, "mixed", tensors=True)
        check(n in mixed, "Missing mixed checkpoint for evaluation")
        return generate(tag, n, arm, {"mixed": mixed[n]}, archived, fd)
    prior = chain(tag,arm,recovery=True,tensors=True)
    if not prior:
        if ouro:
            run_child(fd, "ouro_native", f"{tag}-{arm}", arm, *(["--archived"] if archived else []))
        else:
            run_child(fd, "inkling", f"{tag}-{arm}", tag, arm)
    result = chain(tag,arm,recovery=True,tensors=True)
    check(set(result) == {n} and result[n]["examples"] == n, "Missing completed serial endpoint")
    log("trained", tag=tag, arm=arm, examples=n, model=result[n]["model"])
    if evaluate == "none":
        return
    records = {arm:result[n]}
    if evaluate in ("available","both"):
        mixed = chain(tag,"mixed",tensors=True)
        if n in mixed:
            records["mixed"] = mixed[n]
        else:
            check(evaluate == "available", "Missing mixed checkpoint for paired evaluation")
            log("mixed_pending", tag=tag, examples=n)
    generate(tag, n, arm, records, archived, fd)


def generate(tag, n, arm, records, archived, fd):
    selection = "both" if len(records) == 2 else ("mixed" if "mixed" in records else "cl")
    for mode in ("primary","replay"):
        if tag == "ouro-trace":
            run_child(fd, "native_decode", f"decode-{tag}-{arm}", "--budget", str(n),
                      "--arm", selection, "--mode", mode, *(["--archived"] if archived else []))
            continue
        entry = "trace_decode" if tag == "inkling-trace" else "inkling_decode"
        run_child(fd, entry, f"ink-decode-{tag}-{arm}", tag, "--budget", str(n),
                  "--arm", selection, "--mode", mode)
    for name, rec in records.items():
        for task in settings(tag)[2]:
            base = root()/"eval"/tag/name/str(n)
            receipts = [read(base/kind/f"{task}.json") for kind in ("primary", "replay")]
            check(all(r["source"]["model"] == rec["model"] for r in receipts) and
                  receipts[0]["rows_sha256"] == receipts[1]["rows_sha256"], "Unpaired generation receipts")
    log("evaluated", tag=tag, examples=n, arms=list(records))


def run(tag, budgets, evaluate, archived=False):
    check(budgets and len(set(budgets)) == len(budgets) and set(budgets) <= set(GRID), "Invalid budget list")
    if tag == "ouro-trace":
        check(native_ouro(tag) and evaluate in ("none","available","both"),
              "Use native Ouro with none, available or both")
    mutex = root()/"devices"/f"{device()}.lock"
    mutex.parent.mkdir(parents=True,exist_ok=True)
    with mutex.open("a") as handle:
        # Keep the device locked while the child lives, even if its parent exits.
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n in budgets:
            # Each arm has its own optimizer, histories, locks, and resume image.
            home = (root()/"eval"/tag/"mixed"/str(n) if evaluate == "mixed"
                    else directory(tag, f"cl{n//1000:03d}"))
            with lock(home/"trial.lock"):
                trial(tag,n,evaluate,archived,handle.fileno())


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS)
    cli.add_argument("--budget", type=int, nargs="+", choices=GRID, required=True)
    cli.add_argument("--evaluate", choices=MODES, default="both",
                     help="mixed evaluates saved Inkling checkpoints without starting serial training")
    cli.add_argument("--archived", action="store_true")
    args = cli.parse_args()
    run(args.tag,args.budget,args.evaluate,args.archived)
