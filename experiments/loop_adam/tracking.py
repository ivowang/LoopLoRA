"""Mirror only sealed scalar observations to the private loora project."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

from experiments.lgr.tracking import digest, read
from experiments.shared_loop.tracking_audit import check_series, path_for

ARMS = tuple(f"{host}-{mode}" for host in ("lora", "inflora")
             for mode in ("adam", "loop", "global", "sample", "penalty"))
PARAMETERS = ("tag", "seed", "budget", "host", "mode", "arm", "optimizer", "lr", "depth",
              "rank", "clip", "objective", "history_rows", "total_steps")
TRAIN = ("stage", "ce", "norm", "tokens", "motion", "radius", "gain", "dim", "movable",
         "tangent", "change", "shift", "norm_error", "gain_error", "proposed_change",
         "proposed_shift", "proposed_norm_error", "proposed_gain_error", "split_error",
         "sum_error", "penalty_norm")
REJECTIONS = ("non_descent", "numerics", "no_space", "proxy", "constraint")
HISTORY = ("prior_energy", "exit_risk", "history_questions", "history_positions",
           "history_energy", "history_seconds", "gram_min", "gram_max", "gram_trace", "gram_median")


def scalars(row, boundary):
    fields = {"train/"+k:row[k] for k in TRAIN if k in row}
    if "accepted" in row:
        reason = row["reason"]
        if reason not in (*REJECTIONS, "accepted", "no_history") or row["accepted"] is not (reason == "accepted"):
            raise ValueError("Invalid rotation outcome")
        fields["train/accepted"] = int(row["accepted"])
        fields["train/rejected"] = int(reason in REJECTIONS)
        fields.update({"rejection/"+k:int(k == reason) for k in REJECTIONS})
    fields.update({"history/"+k.removeprefix("history_"):boundary[k] for k in HISTORY if k in boundary})
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in fields.values()):
        raise ValueError("Expected finite scalar observations")
    return fields


def series(folder, signature=None):
    """Keep stage starts and every tenth update. Check the entire journal at completion."""
    cfg = read(folder/"manifest.json")
    sig = digest(cfg)
    if signature is not None and signature != sig:
        raise ValueError("Training manifest changed")
    total = cfg["total_steps"]
    done = read(folder/"complete.json") if (folder/"complete.json").exists() else None
    if not (folder/"tip.json").exists():
        if done is not None:
            raise ValueError("Missing final checkpoint")
        return {}
    tip = read(folder/"tip.json")
    end = tip["g"]
    if tip["signature"] != sig or type(end) is not int or not 0 <= end <= total:
        raise ValueError("Unmatched training tip")
    if done is not None and (done["signature"] != sig or done["g"] != total or end != total):
        raise ValueError("Invalid completion marker")
    points, rows = {}, []
    with (folder/"events.jsonl").open() as stream:
        for g in range(1, end+1):
            row = json.loads(stream.readline())
            stage = (g-1)//1600+1
            if row["g"] != g or row["stage"] != stage:
                raise ValueError("Out-of-order training journal")
            if done is not None:
                rows.append(row)
            if g%1600 != 1 and g%10 and g != total:
                continue
            boundary = {}
            path = folder/f"boundary-{stage}.json"
            if g%1600 == 0 and total==16000 and "history_rows" in cfg and not path.exists():
                raise ValueError("Missing committed boundary")
            if g%1600 == 0 and path.exists():
                boundary = read(path)
                if boundary["signature"] != sig or boundary["stage"] != stage:
                    raise ValueError("Unmatched history boundary")
            points[f"step-{g}"] = scalars(row, boundary)
    if done is not None and done["records"] != digest(rows):
        raise ValueError("Completed journal digest mismatch")
    return points


def write(path, record):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(record, sort_keys=True)+"\n")
    tmp.replace(path)


def run(arm, verify=False):
    import swanlab
    if arm not in ARMS:
        raise ValueError("Unknown training arm")
    base = Path(os.environ["LOOP_ADAM_ROOT"])
    folder = base/arm
    cfg = read(folder/"manifest.json")
    if ((cfg["arm"], cfg["host"]+"-"+cfg["mode"]) != (arm, arm)
            or (cfg["tag"], cfg["seed"], cfg["budget"], cfg["total_steps"]) != ("ouro-crg", 101, 256000, 16000)):
        raise ValueError("Manifest does not identify the requested experiment")
    sig = digest(cfg)
    name = f"loop-adam-{arm}-256k"
    disk = base/"swanlab"/name
    disk.mkdir(parents=True, exist_ok=True)
    done = disk/"complete.json"
    with (disk/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            if not (folder/"complete.json").exists():
                raise ValueError("Training still in progress")
            meta = read(done)
            data = series(folder, sig)
            if meta["records"] != len(data):
                raise ValueError("Incomplete upload receipt")
            remote = swanlab.Api().run(path_for(meta, name, sig))
            keys, count = check_series(remote, data)
            record = dict(name=name, project="loora", signature=sig, run_id=meta["id"],
                          metrics=keys, scalars=count, state=remote.state, series=digest(data))
            write(disk/"verified.json", record)
            print(record)
            return
        if done.exists():
            raise ValueError("Already uploaded, use --verify")
        settings = swanlab.Settings(interactive=False, terminal={"proxy_type":"none"},
                    probe={k:False for k in ("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor")},
                    integration={"webhook":{"url":""}})
        rid = "looplora_"+hashlib.sha256(sig.encode()).hexdigest()[:20]
        log = swanlab.init(project="loora", group="loop-adam-ouro-crg-101", experiment_name=name,
                           mode="online", public=False, id=rid, settings=settings, logdir=str(disk),
                           config={k:cfg[k] for k in PARAMETERS if k in cfg}, on_online_error="raise", resume="allow")
        seen = {}
        try:
            receipt = dict(name=name, signature=sig, project="loora", id=log.id, url=str(log.url))
            path_for(receipt, name, sig)
            write(disk/"run.json", receipt)
            while True:
                complete = (folder/"complete.json").exists()
                data = series(folder, sig)
                if any(data.get(k) != v for k, v in seen.items()):
                    raise ValueError("Already uploaded observations changed")
                for key, fields in data.items():
                    if key not in seen:
                        log.log(fields, step=int(key.split("-")[-1]))
                seen = data
                if complete:
                    break
                time.sleep(40)
        except BaseException:
            log.finish(state="aborted")
            raise
        log.finish(state="success")
        write(done, dict(receipt, records=len(seen)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
