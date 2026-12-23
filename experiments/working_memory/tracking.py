"""Mirror the formal trajectories' scalar journals to the existing private loora project."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(os.environ.get("LOOPLORA_MEMORY_ROOT", "/data0/ziyi/looplora/working-memory-seed11"))


def values(prefix, row):
    return {f"{prefix}/{key}": v for key, v in row.items() if type(v) in (float, int)}


def read(path):
    return json.loads(path.read_bytes())


def points(directory, config):
    data = {}
    journal = directory / "updates.jsonl"
    if journal.exists():
        with journal.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    record = json.loads(line)
                    step = record.get("optimizer_update", record["update"])
                    data[f"train-{step}"] = values("train", record)
    for stage in range(1, len(config["order"]) + 1):
        path = directory / f"stage-{stage}.json"
        if path.is_file():
            stats = read(path)["statistics"]
            data[f"stage-{stage}"] = {"stage/index": stage, **values("stage", stats),
                                      **values("inflora", stats.get("inflora", {}))}
    for stage, task in enumerate(config["order"], start=1):
        path = directory / "evaluation" / f"stage-{stage}.json"
        if not path.is_file():
            return data, False
        scores = read(path)["scores"]
        data[f"eval-{stage}"] = {"eval/index": stage, "eval/current": 100 * scores[task]["score"],
                                 "eval/mean": 100 * statistics.mean(v["score"] for v in scores.values()),
                                 **{f"test/{k}": 100 * v["score"] for k, v in scores.items()}}
    return data, (directory / "training.json").is_file()


def follow(path):
    import swanlab

    directory = path.parent
    name = "-".join(directory.relative_to(ROOT).parts)
    disk = ROOT / "swanlab" / name
    disk.mkdir(parents=True, exist_ok=True)
    lock = (disk / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(path)
    native = config["native_recipe"]
    params = {k: native[k] for k in ("model", "train_depth", "order", "seed", "epochs",
                                     "effective_batch", "train_cap", "auxiliary_depth_weight")}
    params.update({k: config[k] for k in ("arm", "benchmark", "controller_lr", "radius", "width", "qv")})
    if config["qv"]:
        params.update(rank=native["rank"], adapter_lr=native["learning_rate"])
    run_id = "looplora_" + hashlib.sha256(str(directory).encode()).hexdigest()[:20]
    settings = swanlab.Settings(
        interactive=False, terminal={"proxy_type": "none"},
        probe={"hardware": False, "runtime": False, "requirements": False, "conda": False, "git": False,
               "swanlab": False, "monitor": False}, integration={"webhook": {"url": ""}})
    run = swanlab.init(project="loora", group=ROOT.name, experiment_name=f"Working Memory · {name}",
                       config=params, mode="online", on_online_error="raise", logdir=str(disk), public=False,
                       id=run_id, resume="allow", settings=settings)
    meta = {"project": "loora", "name": name, "id": run.id, "url": str(run.url)}
    (disk / "run.json").write_text(json.dumps(meta))
    seen = set()
    try:
        while True:
            rows, done = points(directory, config)
            for key, data in rows.items():
                if key not in seen:
                    run.log(data, step=int(key.split("-")[-1]))
                    seen.add(key)
            if done:
                break
            time.sleep(18)
    except BaseException:
        run.finish(state="aborted")
        raise
    run.finish(state="success")
    (disk / "complete.json").write_text(json.dumps(meta | {"points": len(seen)}))


def supervise():
    folder = ROOT / "swanlab"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children = {}
    while True:
        complete = 0
        for path in sorted(ROOT.glob("*/*/wm*/config.json")):
            label = "-".join(path.parent.relative_to(ROOT).parts)
            if (folder / label / "complete.json").exists():
                complete += 1
            elif path not in children or children[path].poll() is not None:
                with (folder / (label + ".log")).open("a") as log:
                    children[path] = subprocess.Popen([sys.executable, "-m", __spec__.name, str(path)],
                                                      stdout=log, stderr=subprocess.STDOUT)
        if complete == 12:
            return
        time.sleep(45)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        supervise()
    else:
        follow(Path(sys.argv[1]))

