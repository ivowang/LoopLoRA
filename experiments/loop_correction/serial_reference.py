"""Re-evaluate published sequential LoRA checkpoints without changing their training.

Only the source of the plain LoRA factors changes. The evaluator, merger, vLLM
settings, and item audit are the ones used by the independent candidate.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from . import archive, evaluate
from .prefix import root

TAG = "ouro-crg"
REVISION = "fc158a51d1364273f0a0faccd333750cfe97514c"
SUFFIX = "-published"


def document(revision, name):
    require(re.fullmatch("[0-9a-f]{40}",revision), "Use an immutable source commit")
    return subprocess.check_output(
        ["git","show",f"{revision}:experiments/inflora_scaling/plain/{name}"],
        cwd=Path(__file__).resolve().parent)


def batches(steps):
    require(steps and all(r["g"]==i for i,r in enumerate(steps,1)), "Unordered optimizer steps")
    return digest([[r[k] for k in ("g","batch","rows","tokens","micro")] for r in steps])


def as_plain(raw):
    keys = [f"core.{i}.{p}_proj" for i in range(24) for p in ("q","v")]
    require(list(raw)==keys, "Expected the Ouro Q/V projections in order")
    for block in raw.values():
        require(set(block)=={"all"} and set(block["all"])=={"branches"}
                and len(block["all"]["branches"])==1, "Expected one shared branch")
        pair, = block["all"]["branches"]
        require(set(pair)=={"a","b"} and pair["a"].shape==(8,2048) and pair["b"].shape==(2048,8)
                and all(w.dtype==torch.float32 and torch.isfinite(w).all() for w in pair.values()),
                "Invalid plain LoRA factors")
    return dict(keys=keys, factors=raw, c=torch.zeros(len(keys),4,8,dtype=torch.float32))


def published(n,revision):
    from experiments.inflora_scaling import protocol
    plan = protocol.plan(TAG,n)
    ev = json.loads(document(revision,f"evidence/{n}.json"))
    require(ev["method"]=="sequential_lora" and ev["tag"]==TAG and ev["budget"]==n
            and ev["schedule"]==plan.key and len(ev["stages"])==10
            and [(r["step"],r["k"]) for r in ev["stages"]]==list(plan.ends.items()),
            "Unmatched published training run")
    return ev


def loader(evidence):
    def load(method,tag,n,k):
        require(method=="plain" and tag==TAG and n in evidence and 1<=k<=10, "Unknown serial weight")
        stage = evidence[n]["stages"][k-1]
        folder = root()/"controls"/"inflora-20261222"/"sequential_lora"/tag/str(n)/"models"
        path = folder/f'{stage["step"]:06d}.pt'
        require(stage["k"]==k and sha(path)==stage["model"], "Stale serial checkpoint")
        state = torch.load(path,map_location="cpu",weights_only=True)
        return as_plain(state),stage["model"]
    return load


def audit_training(n, revision, evidence, training):
    from experiments.inflora_scaling.plain.records import check_zip
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/f"{n}.zip"
        path.write_bytes(document(revision,f"records/{n}.zip"))
        receipt = check_zip(n,path,evidence)
        with ZipFile(path) as z:
            source = f"sequential_lora/{TAG}/{n}/"
            cfg = json.loads(z.read(source+"manifest.json"))
            logs = [json.loads(z.read(key)) for key in sorted(z.namelist())
                    if key.startswith(source+"records/") and key.endswith(".json")]
    tr = training["configuration"]
    first = archive.read(root()/"prefix"/TAG/str(n)/"receipt.json")
    dependencies = digest({k:cfg["code"][k] for k in ("code","recipe","reference")})
    require(all(cfg[k]==tr[k] for k in ("budget","tag","seed","lr","rank","optimizer","schedule"))
            and cfg["steps"]==tr["total_steps"] and cfg["order"]=="serial" and cfg["calibration"] is False
            and digest(cfg)==evidence["training"] and dependencies==tr["dependencies"]==digest(first["dependencies"])
            and first["state_sha"]==tr["prefix"]
            and first["opening"]["initial"]==logs[0]["opened"]["initial"]
            and first["opening"]["parameters"]==logs[0]["opened"]["parameters"]==1572864,
            "Different optimizer, opening factors or stream")
    for a,b in zip(evidence["stages"],training["trajectory"],strict=True):
        require((a["k"],a["step"],a["examples"],a["tokens"])==
                (b["stage"],b["g"],b["examples"],b["tokens"]), "Different stage exposure")
    steps = [r for log in logs for r in log["updates"]]
    require(batches(steps)==batches(training["steps"]), "Different effective batches")
    return dict(revision=revision, source=sha(__file__), archive=receipt["sha256"],
                dependencies=dependencies,reference_signature=evidence["training"],
                signature=training["signature"],schedule=cfg["schedule"],batches=batches(steps),
                initial=first["opening"]["initial"],steps=len(steps),
                first_ce=steps[0]["ce"],candidate_ce=training["steps"][0]["ce"],
                first_norm=steps[0]["norm"],candidate_norm=training["steps"][0]["norm"],
                same_first_factors=first["factors"]==next(
                    log["factors"] for log in logs if log["step"]==evidence["stages"][0]["step"]),
                models=[r["model"] for r in evidence["stages"]])


def validate(training,laboratory,ref):
    source = ref["evidence"]
    require(all(ref[k]==laboratory[k] for k in ("tag","n","engine","names","decoders"))
            and ref["engine"]=="vllm" and ref["tag"]==TAG and len(ref["decoders"])==1
            and source["signature"]==training["signature"]
            and source["schedule"]==training["configuration"]["schedule"]
            and source["dependencies"]==training["configuration"]["dependencies"]
            and source["steps"]==len(training["steps"])
            and source["candidate_ce"]==training["steps"][0]["ce"]
            and source["candidate_norm"]==training["steps"][0]["norm"]
            and source["batches"]==batches(training["steps"]), "Unmatched serial reference")
    size = len(ref["names"])
    require(len(source["models"])==size and len(ref["entries"])==size*size
            and {(r["k"],r["j"]) for r in ref["entries"]}==
                {(k,j) for k in range(1,size+1) for j in range(1,size+1)}
            and all(r["method"]=="plain" and r["decoder"] in ref["decoders"]
                    and r["model"]==source["models"][r["k"]-1] for r in ref["entries"]),
            "Serial model, cell or decoder mismatch")
    ours = {(r["k"],r["j"]):r for r in laboratory["entries"] if r["method"]=="ours"}
    projections = {}
    for frame in ref["entries"]:
        k,j = frame["k"],frame["j"]
        require((k,j) in ours and all(frame[key]==ours[k,j][key] for key in
                ("task","ids","prompts","cap","hardware","decoder")), "Different evaluation conditions")
        require(projections.setdefault(k,frame["projection"])==frame["projection"],
                "Different serial projections within one stage")


def run(tag,engine,budgets,revision=REVISION,output=archive.RECORDS):
    require(tag==TAG and len(budgets)==len(set(budgets)), "Only published Ouro CRG trajectories")
    evidence = {n:published(n,revision) for n in budgets}
    load = loader(evidence)
    if engine=="vllm":
        with patch.object(evaluate,"checkpoint",load):
            evaluate.run(tag,engine,[f"plain/{n}" for n in budgets],["matrix"],None,None,SUFFIX)
        return
    for n in budgets:
        folder = output/archive.key_name(tag,n)
        training = archive.read_gz(folder/"training.json.gz")
        proof = audit_training(n,revision,evidence[n],training)
        for k in range(1,11):
            load("plain",tag,n,k)
        print("verified",tag,n,proof["steps"],"steps, first-stage factors equal",proof["same_first_factors"])
        if engine=="export":
            with patch.object(archive,"checkpoint",load):
                ref = archive.evaluation(tag,n,"vllm",["plain"],suffix=SUFFIX)
            ref.update(evidence=proof)
            validate(training,archive.read_gz(folder/"vllm.json.gz"),ref)
            archive.save_gz(folder/"serial.json.gz",ref)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag",choices=[TAG])
    cli.add_argument("engine",choices=["verify","vllm","export"])
    cli.add_argument("budgets",nargs="+",type=int)
    cli.add_argument("--revision",default=REVISION)
    cli.add_argument("--output",type=Path,default=archive.RECORDS)
    run(**vars(cli.parse_args()))
