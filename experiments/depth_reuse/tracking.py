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

from experiments.loop_adam.tracking import scalars

PARAMETERS = ("tag", "seed", "budget", "arm", "lr", "depth", "rank", "clip", "objective",
              "extra_rank", "clock", "total_steps")


def series(folder, signature):
    cfg = read(folder/'manifest.json')
    total = cfg['total_steps']
    if digest(cfg)!=signature:
        raise ValueError('Training signature changed')
    done = read(folder/'complete.json') if (folder/'complete.json').exists() else None
    if not (folder/'tip.json').exists():
        if done:
            raise ValueError("Training tip missing")
        return {}
    tip = read(folder/'tip.json')
    g = tip['g']
    if tip['signature']!=signature or not 0<=g<=total:
        raise ValueError('Bad training tip')
    rows, result = [], {}
    with (folder/'events.jsonl').open() as f:
        for k in range(1, g+1):
            r = json.loads(f.readline())
            if r['g']!=k or r['stage']<1:
                raise ValueError('Wrong training step')
            first = not rows or rows[-1]['stage']!=r['stage']
            rows.append(r)
            if not first and k%10 and k!=total:
                continue
            result[f'step-{k}'] = scalars(r,{})
    if done and (done['signature']!=signature or done['g']!=g or g!=total or done['records']!=digest(rows)):
        raise ValueError('Incomplete training tape')
    return result


def write(path, record):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(record, sort_keys=True)+"\n")
    tmp.replace(path)


def run(tag,arm,budget=256000,verify=False):
    import swanlab
    base = Path(os.environ["DEPTH_REUSE_ROOT"])
    folder = base/tag/str(budget)/arm
    cfg = read(folder/"manifest.json")
    if (cfg["tag"],cfg["arm"],cfg["seed"],cfg["budget"])!=(tag,arm,101,budget):
        raise ValueError("Manifest does not identify this experiment")
    sig = digest(cfg)
    prefix = "depth-reuse-packed" if cfg.get("compute") == "packed" else "depth-reuse"
    name = f"{prefix}-{tag}-{arm}-{budget//1000}k"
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
        log = swanlab.init(project="loora", group="depth-reuse-ouro-101", experiment_name=name,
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
    parser.add_argument("tag",choices=["ouro-trace","ouro-crg"])
    parser.add_argument("arm")
    parser.add_argument("--budget",type=int,default=256000)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
