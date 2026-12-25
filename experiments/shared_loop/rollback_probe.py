"""Exercise the rollback writes only on preflight states and two short tuning prompts per task."""
import argparse
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from . import runner as r

MODULE = "experiments.shared_loop.rollback_probe"
ARMS = ("lag-sd-lora","lag-inflora","lag-lora","protect-sd-lora","lag")
DEST = r.ROOT/"preflight"/"branch-probe"


def run(model,arm):
    gpu = int(os.environ["LOOPLORA_PROBE_GPU"])
    fd = int(os.environ["LOOPLORA_JOB_LEASE"])
    if gpu not in r.GPU_IDS or Path(f"/proc/self/fd/{fd}").resolve() != r.GPU_LOCKS/f"{gpu}.lock":
        raise RuntimeError("No physical lease.")
    listing = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id","--format=csv,noheader"],text=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = r.visible_ordinal(listing,os.environ["CUDA_VISIBLE_DEVICES"],gpu)
    import torch
    from . import rollback as rb
    from . import protocol as p
    cfg = p.recipe(model,"trace",arm,dev=True)
    folder = Path(cfg.run_dir)
    if not folder.is_relative_to(r.ROOT/"preflight"):
        raise RuntimeError("Preflight only.")
    seal = p.signature(cfg,"trace",arm)
    train = p.read(folder/"training.json")
    if seal != train["signature"] or len(train["stages"]) != 3:
        raise RuntimeError("Incompatible preflight evidence.")
    settings = replace(cfg,max_new_tokens=0)
    tasks = {t:rb.sd.panel.rows(settings,"trace",t,part="tune")[:2] for t in ("C-STANCE","FOMC")}
    after,right = rb.checkpoint(folder,3,seal)
    before,left = rb.checkpoint(folder,2,seal)
    views = rb.variants(arm,3,3,None if arm=="lag" else before,after)
    engine = rb.engine_for(settings,3)
    runner,versions = rb.sd._runtime(engine,settings)
    _,worker = rb.attach(engine,cfg,p.treatment(arm).kind,p.RANK)
    panels = rb.sd.prepare(engine,tasks)
    hashes = dict(entry=left["folded_qv"],end=right["folded_qv"],base=rb.worker_weights(runner,model))
    signatures,outputs = {},{}
    with torch.inference_mode():
        for label,view in views.items():
            proof = rb.install(engine,runner,worker,view,hashes)
            data = {t:rb.sd._generate(engine,t,g) for t,g in panels.items()}
            if any(len(group)!=2 or any(x["finish_reason"] not in ("stop","length") or not x["token_ids"]
                                         for x in group) for group in data.values()):
                raise RuntimeError("Incomplete dev decode.")
            calls = worker.check()
            rb.verify_counts(model,arm,next(iter(panels.values())),calls)
            signatures[label] = proof | dict(output=p.digest(data),calls=calls)
            outputs[label] = data
    rb.replay_check(outputs,next(iter(views)),None,list(panels))
    files = p.sources(*[f"experiments/shared_loop/{f}.py" for f in
                        ("rollback","rollback_probe","sd_intervention","controls")],"looplora/shared_loop/vllm.py")
    row = dict(model=model,arm=arm,benchmark="trace",split="tune",preflight=seal,versions=versions,
               checkpoints=[left["sha256"],right["sha256"]],files=files,
               prompts={t:[z["prefix_sha256"] for z in g.receipts] for t,g in panels.items()},
               conditions=signatures,requests=len(outputs)*4)
    rb.run.write_json(DEST/f"{model}-{arm}.json",row)


def batch(model,gpu):
    DEST.mkdir(exist_ok=True,parents=True)
    lease = (r.GPU_LOCKS/f"{gpu}.lock").open("a")
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    uuid = r.inventory().get(gpu)
    if uuid is None:
        raise RuntimeError("Physical card occupied.")
    for arm in ARMS:
        args,env = r.worker(r.Job("probe",model,"trace",arm),uuid,True)
        env.update(LOOPLORA_JOB_LEASE=str(lease.fileno()),LOOPLORA_PROBE_GPU=str(gpu))
        cmd = [args[0],"-m",MODULE,model,"--arm",arm]
        r.log("start",gpu,model,arm)
        with (DEST/f"{model}-{arm}.log").open("a") as stream:
            subprocess.run(cmd,check=True,cwd=r.REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,
                           pass_fds=(lease.fileno(),))
        r.log("verified",gpu,model,arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=r.MODELS)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--gpu",choices=r.GPU_IDS,type=int)
    option.add_argument("--arm",choices=ARMS)
    opt = parser.parse_args()
    if opt.arm:
        run(opt.model,opt.arm)
    else:
        batch(opt.model,opt.gpu)
