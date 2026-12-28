"""Upload only task-aggregate scores and verify a private loora series by step."""
import argparse
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path

from experiments.long_training_retention.catalog import read_csv, require, sha
from experiments.loop_adam.tracking import check_series, digest, path_for, read, write
from . import policy as p

NAME = "depth-mix-lora-adam-256k"


def series(stages, scores, cells):
    index = {(int(r["k"]), r["label"]): r for r in stages}
    require(len(stages) == len(index) == 171 and set(index) == set(p.jobs()) - {(1, "NNNN")},
            "Incomplete or duplicated switch")
    require(len(scores) == 19 and {r["label"] for r in scores} == set(p.POLICIES), "Wrong strategy table")
    require(len(cells) == 1720 and {(int(r["k"]), r["label"], int(r["i"])) for r in cells}
            == {(k, s, i) for k, s in p.jobs() for i in range(1, 11)}, "Incomplete timing table")
    points = {}
    for k in range(2, 11):
        row = {}
        for label in p.POLICIES:
            r = index[k, label]
            for name, key in (("new","A"), ("old","R"), ("previous","previous"),
                              ("kept","kept"), ("rescued","rescued"), ("broken","old_broken")):
                row[name+"/"+label] = float(r[key])
        points[f"step-{1600*k}"] = row
    final = points["step-16000"]
    for r in scores:
        for metric in ("A","R","final","final_old"):
            final[metric+"/"+r["label"]] = float(r[metric])
    final.update({"panel/answers": len(cells)*256, "panel/cells": len(cells),
                  "panel/seconds": sum(float(r["seconds"]) for r in cells),
                  "panel/tokens": sum(int(r["tokens"]) for r in cells)})
    require(all(math.isfinite(v) for row in points.values() for v in row.values()), "Nonfinite summary")
    return points


def add_rank(points, stages, summary, cells):
    require(len(stages) == 9 and {int(x["k"]) for x in stages} == set(range(2,11)) and len(cells) == 90 and
            {(int(r["k"]), int(r["i"])) for r in cells} == {(k,i) for k in range(2,11) for i in range(1,11)},
            "Incomplete separate rank sensitivity study")
    focus, = [r for r in summary if r["label"] == "U75-r8"]
    for row in stages:
        fields = points[f'step-{1600*int(row["k"])}']
        for name, key in (("new","A"), ("old","R"), ("gained","seen_gained"), ("lost","seen_lost")):
            fields["rank8/"+name] = float(row[key])
    last = points["step-16000"]
    for key in ("A","R","final","final_old"):
        last["rank8/"+key] = float(focus[key])
    last["rank8/answers"] = 256*len(cells)
    last["rank8/seconds"] = sum(float(r["seconds"]) for r in cells)
    require(all(math.isfinite(v) for row in points.values() for v in row.values()), "Nonfinite rank sensitivity")


def archived():
    report = p.HERE / "report"
    manifest = read(report / "verified.json")
    require(manifest["reference"] == p.ORIGINAL and manifest["qv_matched"] == 172, "Unverified report")
    for key, expected in manifest["sha256"].items():
        require(sha(p.HERE / key) == expected, "Sealed files changed")
    points = series(*(read_csv(report/(key+".csv")) for key in ("stages","summary","cells")))
    add_rank(points, *(read_csv(report/"rank"/(key+".csv")) for key in ("stages","summary","cells")))
    config = dict(arm=p.ARM, budget=256000, depth=4, seed=101, rank=8, kind="offline-evaluation",
                  separate_sensitivity="U75-r8", rank_evidence=manifest["sha256"]["records/rank8.json.gz"],
                  model="Ouro-1.4B", bench="CRG", placements=list(p.POLICIES), reference=p.ORIGINAL,
                  evidence=manifest["sha256"]["records/answers.json.gz"], series=digest(points))
    return config, points


def run(verify=False):
    import swanlab
    config, data = archived()
    signature = digest(config)
    folder = Path(os.environ["DEPTH_MIX_ROOT"]) / "swanlab" / NAME
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            info = read(done)
            remote = swanlab.Api().run(path_for(info, NAME, signature))
            n, total = check_series(remote, data)
            receipt = dict(project="loora", name=NAME, run_id=info["id"], state=remote.state, metrics=n,
                           scalars=total, signature=signature, series=config["series"])
            write(folder/"verified.json", receipt)
            write(p.HERE/"records"/"swanlab.json", receipt)
            print(NAME, remote.state, n, total)
            return
        require(not done.exists(), "Already logged. Verify the original.")
        settings = swanlab.Settings(interactive=False, terminal={"proxy_type":"none"},
            probe={k: False for k in ("hardware","runtime","requirements","conda","git","swanlab","monitor")},
            integration={"webhook":{"url":""}})
        identifier = "looplora_" + sha256(signature.encode()).hexdigest()[:20]
        log = swanlab.init(project="loora", group="adjacent-ouro-crg-101", experiment_name=NAME,
                mode="online", public=False, id=identifier, settings=settings, logdir=str(folder),
                config=config, on_online_error="raise", resume="allow")
        try:
            info = dict(project="loora", name=NAME, id=log.id, url=str(log.url), signature=signature)
            path_for(info, NAME, signature)
            for key, fields in data.items():
                log.log(fields, step=int(key.rsplit("-",1)[-1]))
        except BaseException:
            log.finish(state="aborted")
            raise
        log.finish(state="success")
        write(done, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
