"""A bounded, leased, single-card dev replay per completed trajectory."""
import argparse
import ast
import fcntl
import os
from pathlib import Path
import subprocess
import time

from . import runner as r
from .protocol import digest, read, ROOT

MODULE = "experiments.shared_loop.rollback_runner"


def jobs():
    from .rollback import ARMS
    priority = {"lag-sd-lora":9,"lag-lora":6,"lag-inflora":6,"protect-sd-lora":5,"lag":1}
    todo = [r.Job("run",m,b,a) for m,b in r.COST for a in ARMS]
    return sorted(todo,key=lambda j:priority[j.arm]*dict(inkling=5,ouro=3)[j.model],reverse=True)


def confirm_formal(path,release,arms):
    """The primary queue prints its last record after verify_finished returns."""
    lines = [ln.partition(" ")[2] for ln in path.read_text().splitlines()]
    releases = [ln for ln in lines if ln.startswith("release ")]
    if not releases or releases[-1] != f"release {release}" or not lines[-1].startswith("complete formal "):
        raise ValueError("No successful formal verification for this release.")
    try:
        selected = ast.literal_eval(lines[-1].removeprefix("complete formal "))
    except (ValueError,SyntaxError) as exc:
        raise ValueError("Malformed completion record.") from exc
    if not isinstance(selected,(list,tuple)) or sorted(selected) != sorted(arms):
        raise ValueError("Different completed arms.")


def schedule(formal_log):
    from . import rollback, validation
    from looplora import run
    root = rollback.ROOT
    logs = root / "logs"
    logs.mkdir(parents=True,exist_ok=True)
    r.GPU_LOCKS.mkdir(parents=True,exist_ok=True)
    # Inherit the same exclusive lock as the formal queue. No overlap between waves.
    lock = (ROOT/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    release = validation.lock(rollback.ARMS)
    confirm_formal(formal_log,release,rollback.ARMS)
    queue,active,failed = [],{},[]
    plans = {}
    for job in jobs():
        cfg,folder,_,rows,binding = rollback.inputs(job.model,job.bench,job.arm)
        if not (ROOT/job.model/job.bench/job.arm/"audit.json").exists() or any(
                not (ROOT/job.model/job.bench/job.arm/"evaluation"/f"stage-{i}.json").exists()
                for i in range(1,len(rows)+1)):
            raise ValueError("Wait for all formal evaluations.")
        if binding["release"] != release:
            raise ValueError("Unregistered release.")
        plans[job.tag] = digest(binding)
        if (folder/"complete.json").is_file():
            record = read(folder/"complete.json")
            if (digest(record["binding"]) != record["signature"]
                    or any(record["binding"].get(k) != v for k,v in binding.items())
                    or set(record["stages"]) != set(binding["stages"])
                    or any(run.dataset_hash(folder/f"stage-{i}.json") != sha for i,sha in record["stages"].items())):
                raise ValueError("Changed replay. Audit existing results before resuming.")
        else:
            queue.append(job)
    if any(not r.marker(b,a,i).is_file() for b,a,indices in r.replay_groups() for i in indices):
        raise ValueError("Wait for all same-engine controls.")
    manifest = root/"plans.json"
    if manifest.exists() and read(manifest) != plans:
        raise ValueError("Different generation plans.")
    run.write_json(manifest,plans)
    r.log("rollback",release,digest(plans))
    while queue or active:
        for index,(job,proc,lease) in list(active.items()):
            if proc.poll() is None:
                continue
            r.log("finish",index,job.tag,proc.returncode)
            if proc.returncode:
                failed.append(job.tag)
            lease.close()
            del active[index]
        if queue and len(active) < len(r.GPU_IDS):
            for index,uuid in r.inventory().items():
                if index in active or index not in r.GPU_IDS or not queue:
                    continue
                lease = (r.GPU_LOCKS/f"{index}.lock").open("a")
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                job = queue.pop(0)
                args,env = r.worker(job,uuid,False)
                args[2] = MODULE
                env.update(LOOPLORA_JOB_LEASE=str(lease.fileno()),LOOPLORA_ROLLBACK=plans[job.tag])
                with (logs/f"{job.tag}.log").open("a") as stream:
                    proc = subprocess.Popen(args,cwd=r.REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                            pass_fds=(lease.fileno(),lock.fileno()))
                active[index] = job,proc,lease
                r.log("start",index,job.tag,proc.pid)
        if queue or active:
            time.sleep(3)
    if failed:
        raise RuntimeError(f"Review failed replays: {failed}")
    r.log("complete","rollback",len(plans))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("queue","run"))
    parser.add_argument("model",nargs="?",choices=r.MODELS)
    parser.add_argument("bench",nargs="?",choices=r.BENCHES)
    parser.add_argument("arm",nargs="?")
    parser.add_argument("--formal-log",type=Path,default=ROOT/"formal.queue.log")
    args = parser.parse_args()
    if args.mode == "queue":
        schedule(args.formal_log)
        return
    fd = int(os.environ.get("LOOPLORA_JOB_LEASE","-1"))
    lease = Path(f"/proc/self/fd/{fd}").resolve()
    if fd < 0 or lease not in {r.GPU_LOCKS/f"{g}.lock" for g in r.GPU_IDS}:
        parser.error("Use queue to acquire the GPU lease.")
    listing = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id","--format=csv,noheader"],text=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = r.visible_ordinal(listing,os.environ["CUDA_VISIBLE_DEVICES"],int(lease.stem))
    from . import rollback
    if r.Job("run",args.model,args.bench,args.arm) not in jobs():
        parser.error("Not a registered replay.")
    rollback.collect(args.model,args.bench,args.arm)


if __name__ == "__main__":
    main()
