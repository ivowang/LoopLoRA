"""Eight finite measurements using the same per-GPU locks as the training and replay queues."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import time

from . import runner as r, throughput as t
from .protocol import ROOT, digest, read


def idle():
    listing = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                       "--format=csv,noheader"],text=True)
    busy = {line.strip() for line in listing.splitlines()}
    return {i:uuid for i,uuid in r.inventory().items() if uuid not in busy}


def launch(job, plan, queue_fd):
    for index,uuid in idle().items():
        if index not in r.GPU_IDS:
            continue
        with (r.GPU_LOCKS/f"{index}.lock").open("a") as lease:
            try:
                fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if idle().get(index) != uuid:
                continue
            if (t.ROOT/job.model/job.bench/job.arm/"complete.json").exists():
                raise ValueError("A result appeared after planning. Verify before resuming.")
            args, env = r.worker(job,uuid,False)
            args[2] = "experiments.shared_loop.throughput_runner"
            env.update(LOOPLORA_JOB_LEASE=str(lease.fileno()),LOOPLORA_THROUGHPUT=plan)
            with (t.ROOT/f"{job.tag}.log").open("a") as log:
                proc = subprocess.Popen(args,cwd=r.REPO,env=env,stdout=log,stderr=subprocess.STDOUT,
                                        pass_fds=(lease.fileno(),queue_fd))
                r.log("start",index,job.tag,proc.pid)
                code = proc.wait()
                r.log("finish",index,job.tag,code)
                if code:
                    raise RuntimeError(f"Throughput measurement failed for {job.tag}.")
                return True
    return False


def run_one(item):
    while not launch(*item):
        time.sleep(5)


def schedule():
    from . import rollback, rollback_runner, validation
    t.ROOT.mkdir(parents=True,exist_ok=True)
    r.GPU_LOCKS.mkdir(parents=True,exist_ok=True)
    with (t.ROOT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = validation.lock(rollback.ARMS)
        rollback_runner.confirm_formal(ROOT/"formal.queue.log",release,rollback.ARMS)
        queue = []
        for model in ("inkling","ouro"):
            for bench in ("trace","crg"):
                for arm in t.ARMS:
                    *_,binding,profile = t.plan(model,bench,arm)
                    if binding["release"] != release:
                        raise ValueError("Unexpected trained checkpoints.")
                    done = t.ROOT/model/bench/arm/"complete.json"
                    if done.exists():
                        record = read(done)
                        if record.pop("sha256") != digest(record) or record["profile"] != profile:
                            raise ValueError("Changed measurements, review before resuming.")
                    else:
                        queue.append((r.Job("run",model,bench,arm),digest(profile),lock.fileno()))
        with ThreadPoolExecutor(max_workers=len(r.GPU_IDS)) as pool:
            list(pool.map(run_one,queue))
        r.log("complete","throughput",len(queue))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode",choices=("queue","run"))
    cli.add_argument("model",nargs="?",choices=r.MODELS)
    cli.add_argument("bench",nargs="?",choices=r.BENCHES)
    cli.add_argument("arm",nargs="?",choices=t.ARMS)
    args = cli.parse_args()
    if args.mode == "queue":
        return schedule()
    fd = int(os.environ.get("LOOPLORA_JOB_LEASE","-1"))
    lease = Path(f"/proc/self/fd/{fd}").resolve()
    if fd < 0 or lease not in {r.GPU_LOCKS/f"{g}.lock" for g in r.GPU_IDS}:
        cli.error("Use queue to acquire the GPU lease.")
    index = int(lease.stem)
    listing = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id",
                                       "--format=csv,noheader"],text=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = r.visible_ordinal(listing,os.environ["CUDA_VISIBLE_DEVICES"],index)
    t.collect(args.model,args.bench,args.arm,index)


if __name__ == "__main__":
    main()
