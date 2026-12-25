"""Private, post-verification logging of aggregate dev intervention scalars in loora."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

from .tracking_audit import REPORT, ROOT, path_for, check_series

EXCLUDED = {"model","bench","arm","stage","trained","part","removal"}
ARMS = {"lag","lag-lora","lag-inflora","lag-sd-lora","protect-sd-lora"}
METRICS = {"entry","end","net","host","shared","interaction","remove_host_update",
           "remove_shared_update","old_amplitude","new_direction","shared_three","sd_interaction",
           "full","removed","loss","lower","upper","old","last","text_changed"}


def points(switches,ends,n):
    data = {}
    for prefix,rows in (("switch",switches),("end",ends)):
        for row in rows:
            stage = int(row.get("stage",n))
            part = row.get("part") or row["removal"]
            label = f"{row['arm'].replace('-','_')}/{part}"
            target = data.setdefault(f"{prefix}-{stage}",{})
            for k,x in row.items():
                if k in EXCLUDED or x in ("",None):
                    continue
                key = f"{label}/{k}"
                if k not in METRICS or key in target or not math.isfinite(float(x)):
                    raise ValueError("Invalid intervention series.")
                target[key] = float(x)
    return data


def verify_keys(data,n):
    common = {"entry","end","net","host","remove_host_update"}
    shared = {"shared","interaction","remove_shared_update"}
    sd = {"old_amplitude","new_direction"}
    terminal = {"full","removed","loss","lower","upper","old","last","text_changed"}
    step_keys,final_keys = set(),set()
    for arm in ARMS:
        name = arm.replace("-","_")
        if arm != "lag":
            metrics = common | (sd | {"sd_interaction"} if arm=="protect-sd-lora" else shared)
            if arm == "lag-sd-lora":
                metrics |= sd | {"shared_three"}
            step_keys.update(f"{name}/{part}/{k}" for part in ("earlier","current") for k in metrics)
        if arm != "protect-sd-lora":
            ops = ["no_previous"] if arm == "lag" else ["no_host","no_shared","no_previous"]
            final_keys.update(f"{name}/{op}/{k}" for op in ops for k in terminal)
    expected = {f"switch-{i}":step_keys for i in range(2,n+1)} | {f"end-{n}":final_keys}
    if expected != {key:set(v) for key,v in data.items()}:
        raise ValueError("Missing or misplaced intervention scalars.")


def inputs(m,b):
    def select(name):
        with (REPORT/f"rollback-{name}.csv").open() as stream:
            return [r for r in csv.DictReader(stream) if r["model"]==m and r["bench"]==b]
    runs = [r for r in json.loads((REPORT/"rollback-receipts.json").read_text())["runs"]
            if r["model"]==m and r["bench"]==b]
    n = 8 if b=="trace" else 10
    switches,ends = select("switches"),select("endpoints")
    data = points(switches,ends,n)
    verify_keys(data,n)
    if (len(runs)!=5 or {r["arm"] for r in runs}!=ARMS or len(switches)!=8*(n-1) or len(ends)!=10):
        raise ValueError("Missing interventions for logging.")
    combined = {k:{} for k in range(2,n+1)}
    for key,row in data.items():
        step = int(key.split("-")[-1])
        if combined[step].keys() & row.keys():
            raise ValueError("Would overwrite a metric.")
        combined[step].update(row)
    series = {f"stage-{i}":row for i,row in combined.items()}
    signature = sha256(json.dumps([runs,series],sort_keys=True,allow_nan=False).encode()).hexdigest()
    return f"rollback-{m}-{b}",signature,series


def upload(m,b,tag,signature,series,dest,analysis):
    import swanlab
    dest.mkdir(exist_ok=True,parents=True)
    rid = "looplora_" + sha256(signature.encode()).hexdigest()[:20]
    settings = swanlab.Settings(
        interactive=False,terminal={"proxy_type":"none"},
        probe={"hardware":False,"runtime":False,"requirements":False,"conda":False,"git":False,
               "swanlab":False,"monitor":False},integration={"webhook":{"url":""}})
    cfg = dict(model=m,bench=b,analysis=analysis,signature=signature)
    session = swanlab.init(project="loora",group=ROOT.name,experiment_name=f"Shared QV · {tag}",config=cfg,
                           mode="online",on_online_error="raise",public=False,id=rid,resume="allow",
                           settings=settings,logdir=str(dest))
    local = dict(project="loora",name=tag,id=session.id,url=str(session.url),signature=signature)
    try:
        for key,row in series.items():
            session.log(row,step=int(key.split("-")[-1]))
    except BaseException:
        session.finish(state="aborted")
        raise
    session.finish(state="success")
    (dest/"complete.json").write_text(json.dumps(local))


def mirror(source,analysis,prefix):
    import swanlab
    cli = argparse.ArgumentParser()
    cli.add_argument("--upload",action="store_true")
    options = cli.parse_args()
    api = None if options.upload else swanlab.Api()
    receipts = []
    for m in ("ouro","inkling"):
        for b in ("trace","crg"):
            name,signature,series = source(m,b)
            dest = ROOT/"swanlab"/name
            f = dest/"complete.json"
            if options.upload and not f.exists():
                upload(m,b,name,signature,series,dest,analysis)
            ref = json.loads(f.read_text())
            path = path_for(ref,name,signature)
            if api:
                remote = api.run(path)
                keys,count = check_series(remote,series)
                receipts.append(dict(model=m,benchmark=b,project="loora",run_id=ref["id"],state=remote.state,
                                     stages=len(series),keys=keys,scalars=count))
                print(name,remote.state,count,flush=True)
    if receipts:
        with (REPORT/f"{prefix}-swanlab.csv").open("w",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=list(receipts[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(receipts)


def main():
    mirror(inputs,"dev-branch-rollback","rollback")


if __name__ == "__main__":
    main()
