"""Finite, private SwanLab mirrors of scalar journals, independent of the training environment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.working_memory.tracking import points, read, values

ROOT = Path(os.environ.get("LOOPLORA_SHARED_ROOT", "/data0/ziyi/looplora/shared-loop-seed11"))


def parameters(config):
    native = config["native_recipe"]
    params = {k: native[k] for k in ("model", "train_depth", "order", "seed", "epochs", "effective_batch",
                                     "train_cap", "auxiliary_depth_weight", "sd_amplitude_lr")}
    params.update({k: config[k] for k in ("arm", "benchmark", "shared_rank", "shared_lr", "mode",
                                          "kind", "strength", "scale", "qv", "signature")})
    if config["qv"]:
        params.update(rank=native["rank"], adapter_lr=native["learning_rate"])
    return params


def stream(directory, config):
    data, done = points(directory, config)
    for i in range(1, len(config["order"])+1):
        if f"stage-{i}" in data:
            fields = read(directory / f"stage-{i}.json")["statistics"]
            data[f"stage-{i}"].update(values("history", fields["history"]))
            for j, amplitude in enumerate(fields.get("amplitudes", [])):
                data[f"stage-{i}"][f"amplitude/{j+1}"] = amplitude
    return data, done


def finalized(points, attempt):
    """Keep the canonical train namespace restricted to sealed stages."""
    result = {}
    for key, row in points.items():
        if key.startswith("train-") and f"stage-{row['train/stage']}" not in points:
            label = f"attempt{attempt}"
            result[key.replace("train", label)] = {k.replace("train/", label+"/"): v for k, v in row.items()}
        else:
            result[key] = row
    return result


def sd_stream(stages):
    records = {}
    for stage, summary in stages.items():
        data = values("stage", summary)
        for part in ("old", "new"):
            for subset in ("cells", "paired"):
                for label, metrics in summary[part][subset].items():
                    data.update(values(f"{part}/{label}", metrics))
        records[f"sd-{stage}"] = data
    return records


def follow(path):
    import swanlab
    config = read(path)
    diagnostic = path.name == "complete.json"
    name = "-".join(path.parent.relative_to(ROOT).parts)
    disk = ROOT / "swanlab" / name
    disk.mkdir(parents=True, exist_ok=True)
    lock = (disk / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_id = "looplora_" + hashlib.sha256(config["signature"].encode()).hexdigest()[:20]
    settings = swanlab.Settings(
        interactive=False, terminal={"proxy_type": "none"},
        probe={"hardware": False, "runtime": False, "requirements": False, "conda": False, "git": False,
               "swanlab": False, "monitor": False}, integration={"webhook": {"url": ""}})
    params = ({"model": path.parent.parent.name, "bench": path.parent.name, "arm": "sd-intervention",
               "signature": config["signature"]} if diagnostic else parameters(config))
    run = swanlab.init(project="loora", group=ROOT.name, experiment_name=f"Shared QV · {name}",
                       config=params, mode="online", on_online_error="raise", logdir=str(disk),
                       public=False, id=run_id, resume="allow", settings=settings)
    meta = {"project": "loora", "name": name, "id": run.id, "url": str(run.url), "signature": config["signature"]}
    (disk / "run.json").write_text(json.dumps(meta))
    seen = set()
    try:
        while True:
            if diagnostic:
                rows, done = sd_stream(config["stages"]), True
            else:
                rows, done = stream(path.parent, config)
                rows = finalized(rows, 1+len(list(path.parent.glob("interrupted-*.jsonl"))))
            for key, data in rows.items():
                if key not in seen:
                    run.log(data, step=int(key.split("-")[-1]))
                    seen.add(key)
            if done:
                break
            time.sleep(30)
    except BaseException:
        run.finish(state="aborted")
        raise
    run.finish(state="success")
    (disk / "complete.json").write_text(json.dumps(meta | {"points": len(seen)}))


def supervise(arms, sd):
    folder = ROOT / "swanlab"
    folder.mkdir(parents=True, exist_ok=True)
    label = hashlib.sha256(json.dumps([sorted(arms), sd]).encode()).hexdigest()[:12]
    lock = (folder / f"{label}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = [ROOT / m / b / a / "config.json" for a in arms
             for m in ("ouro", "inkling") for b in ("trace", "crg")]
    if sd:
        paths += [ROOT / "sd-diagnostic" / m / b / "complete.json"
                  for m in ("ouro", "inkling") for b in ("trace", "crg")]
    children = {}
    while True:
        finished = 0
        for path in paths:
            if not path.exists():
                continue
            name = "-".join(path.parent.relative_to(ROOT).parts)
            complete = folder / name / "complete.json"
            if complete.exists() and read(complete)["signature"] == read(path)["signature"]:
                finished += 1
            elif path not in children or children[path].poll() is not None:
                with (folder / f"{name}.log").open("a") as stream:
                    children[path] = subprocess.Popen([sys.executable, "-m", __spec__.name, "--config", str(path)],
                                                      stdout=stream, stderr=subprocess.STDOUT)
        if finished == len(paths):
            return
        time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", default=["lag-sd-lora", "lag", "lag-lora", "lag-inflora", "protect-sd-lora"])
    p.add_argument("--config", type=Path)
    p.add_argument("--sd", action="store_true")
    opt = p.parse_args()
    if opt.config:
        follow(opt.config)
    else:
        supervise(opt.arms, opt.sd)
