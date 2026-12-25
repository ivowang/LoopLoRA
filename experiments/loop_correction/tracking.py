"""Mirror committed scalar observations only. No text, model files or raw gradients."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from .prefix import root


def read(p):
    return json.loads(p.read_text())


def series(folder, first):
    if not (folder / "stage-1.json").exists():
        return {}
    rows = [dict(row, stage=1) for row in first]
    until = read(folder / "tip.json")["g"] if (folder / "tip.json").exists() else len(rows)
    path = folder / "events.jsonl"
    if path.exists():
        with path.open() as f:
            for line in f:
                if not line.endswith("\n") or len(rows) == until:
                    break
                item = json.loads(line)
                if item["g"] != len(rows)+1:
                    raise ValueError("Skipped or repeated optimizer step")
                rows.append(item)
    if len(rows) != until:
        raise ValueError("Incomplete committed optimizer log")
    boundaries = {r["g"]: r for r in map(read, folder.glob("stage-*.json")) if r["g"] <= until}
    points = {}
    previous = 0
    for i, r in enumerate(rows):
        if r["g"] != i+1:
            raise ValueError("Incorrect global step")
        if not i or r["g"]%10 == 0 or r.get("stage") != previous or r["g"] in boundaries:
            fields = {"train/"+k: r[k] for k in ("stage", "ce", "norm", "tokens", "micro",
                      "c_max", "c_rms", "radius", "span", "conflicts", "gain_fraction", "slack_min",
                      "proposal_damage", "local_error", "z_norm", "violation") if k in r}
            points[r["g"]] = fields
        previous = r["stage"]
    for rec in boundaries.values():
        fields = points[rec["g"]]
        fields.update({"boundary/"+k: v for k, v in rec.items()
                       if k in ("examples", "tokens", "stage", "rho", "audit", "conflicts", "cal_seconds")
                       and v is not None})
        if rec["calibration"]:
            for k in ("selected", "covered", "only_eos", "tokens", "ties"):
                fields["calibration/"+k] = sum(r[k] for r in rec["calibration"])
    return {f"step-{k}": v for k, v in sorted(points.items())}


def collect(method, tag, n, verify=False):
    import swanlab
    base = root()
    path = base/method/tag/str(n)
    cfg = read(path/"manifest.json")
    first = read(base/"prefix"/tag/str(n)/"receipt.json")["steps"]
    signature = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    name = f"{method}-{tag}-{n//1000}k"
    disk = base/"swanlab"/name
    disk.mkdir(exist_ok=True, parents=True)
    lock = (disk/"lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if verify:
        from experiments.shared_loop.tracking_audit import path_for, check_series
        meta = read(disk / "complete.json")
        run = swanlab.Api().run(path_for(meta, name, signature))
        keys, count = check_series(run, series(path, first))
        receipt = dict(name=name, signature=signature, project="loora", run_id=meta["id"],
                       metrics=keys, scalars=count, state=run.state)
        (disk / "verified.json").write_text(json.dumps(receipt))
        print(receipt)
        return
    if (disk/"complete.json").exists():
        raise ValueError("This run has already finished")
    settings = swanlab.Settings(interactive=False, terminal={"proxy_type": "none"},
             probe={"hardware": False, "runtime": False, "requirements": False, "conda": False,
                    "git": False, "swanlab": False, "monitor": False}, integration={"webhook": {"url": ""}})
    rid = "looplora_"+hashlib.sha256(signature.encode()).hexdigest()[:20]
    run = swanlab.init(project="loora", group="loop-correction-seed101",
                experiment_name=f"Loop correction · {name}", public=False, mode="online", id=rid,
                config={k: v for k,v in cfg.items() if k != "sources"}, settings=settings,
                on_online_error="raise", resume="allow", logdir=str(disk))
    receipt = dict(name=name, project="loora", signature=signature, id=run.id, url=str(run.url))
    (disk / "run.json").write_text(json.dumps(receipt))
    print("connected", name, rid, flush=True)
    seen = set()
    try:
        while True:
            done = (path / "complete.json").exists()
            records = series(path, first)
            for key, fields in records.items():
                if key not in seen:
                    run.log(fields, step=int(key.split("-")[-1]))
                    seen.add(key)
            if done and f'step-{cfg["total_steps"]}' in seen:
                break
            time.sleep(45)
    except BaseException:
        run.finish(state="aborted")
        raise
    run.finish(state="success")
    (disk / "complete.json").write_text(json.dumps(dict(receipt, records=len(seen))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("n", type=int)
    parser.add_argument("--method", default="ours")
    parser.add_argument("--verify", action="store_true")
    collect(**vars(parser.parse_args()))
