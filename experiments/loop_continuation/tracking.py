"""Log sealed, aggregate-only continuation diagnostics to the private loora project."""
import argparse
import csv
import fcntl
from hashlib import sha256
import math

from experiments.loop_adam.tracking import check_series, digest, path_for, read, write
from . import generate


def series(arm,coverage,anchors,summaries,metrics,cost):
    if arm not in generate.ARMS:
        raise ValueError("Unknown calibration")
    rows={f"step-{i*1600}":{} for i in range(1,11)}

    def fetch(group,split,i,**filters):
        items=[r for r in group if r.get("arm",arm)==arm and r["split"]==split and
               (i is None or int(r["i"])==i) and all(r[k]==v for k,v in filters.items())]
        if len(items)!=1:
            raise ValueError(f"Missing or duplicate {split} row at {i}")
        return items[0]

    def add(i,cat,r,keys):
        for name in keys.split():
            if r[name]=="":
                if cat.endswith("_forecast") and name in ("dll_on","dap_on","ll_base","ll_on"):
                    continue
                raise ValueError("Missing measurement")
            x=float(r[name])
            if not math.isfinite(x):
                raise ValueError("Non-finite summary")
            rows[f"step-{i*1600}"][cat+"/"+name]=x

    for split,n in (("train",1600),("dev",256)):
        total=0
        outcome="learned lost covered at_repair return_c at_pick pick_return_c"
        final={k:0 for k in outcome.split()}
        for i in range(1,10):
            a=fetch(anchors,split,i)
            b=fetch(coverage,split,i,when="final")
            p=fetch(cost,split,i)
            total+=int(a["chosen"])
            if int(a["questions"])!=n or p["selected"]!=int(a["chosen"]):
                raise ValueError("Selection and measured gradients do not align")
            add(i,split+"_exit",a,"chosen repairs")
            for k in final:
                final[k]+=int(b[k])
            add(i,split+"_cost",p,"elapsed vjp_seconds backward")
            if total:
                s=fetch(summaries,split,i,scope="history",k=str(i+1))
                if total!=int(s["n"]):
                    raise ValueError("Wrong number of examples in history")
                # This displacement exists only after the next task has finished.
                add(i+1,split+"_history",s,"actual_tail approx_tail upper hashed lowrank")
        add(10,split+"_final",final,outcome)
        m=fetch(metrics,split,None,level="overall",subset="all")
        add(10,split+"_forecast",m,"scored_n scored_events dll_on dap_on ll_base ll_on")
    return rows


def check_files(root,hashes,names):
    for name in names:
        if name not in hashes or sha256((root/name).read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError("Recompute and verify report before logging")


def add_controls(data,fetch,precision):
    """Supplementary estimates and elapsed times are offline summaries of this trajectory."""
    final=data["step-16000"]
    def one(name,**keys):
        matching=[r for r in fetch(name) if all(r[k]==v for k,v in keys.items())]
        if len(matching)!=1:
            raise ValueError("Missing or duplicate offline control")
        return matching[0]
    def add(prefix,row,names):
        for k in names.split():
            v=float(row[k])
            if not math.isfinite(v):
                raise ValueError("Invalid control")
            final[prefix+"/"+k]=v
    add("dev_switch",one("summary/calls",i="",when="final",subset="all"),
        "n restored_1 restored_2 restored_4 restored_8 min1 min2 min3 min4 nonmonotone single_delta phi_delta")
    w=one("summary/within",split="dev")
    add("dev_within",w,"matched unmatched"+(" drank dll" if w["status"]=="ok" else ""))
    for mode in ("bf16","fp32_rounded","fp32"):
        add("step_"+mode,one("approximation/precision",i="",mode=mode),"n rmse_ratio true_zero")
    cost=one("summary/cost")
    add("offline",cost,"train_elapsed train_backward switch_seconds gradient_check_seconds step_seconds")
    add("offline",dict(precision_seconds=precision["elapsed"],
                       all_seconds=float(cost["with_switches_seconds"])+float(precision["elapsed"])),
        "precision_seconds all_seconds")


def archived(arm,root=generate.HERE):
    proof=read(root/"report"/"verified.json")
    if proof["bootstrap_draws"]!=2000 or proof["arms"]!=list(generate.ARMS):
        raise ValueError("Incomplete or unverified study")
    check_files(root,proof["sha256"],[
        f"records/{arm}-probe.json",f"records/{arm}-calibration.json","records/dev-prompts.json",
        "report/observed/coverage.csv","report/observed/anchors.csv","report/approximation/risk.csv",
        "report/forecast/metrics.csv","report/summary/cost.csv","report/summary/calls.csv",
        "report/summary/within.csv","report/approximation/precision.csv",
        *[f"records/{arm}-{kind}.{suffix}" for kind in ("precision","calls") for suffix in ("json","npz")]])
    rec=root/"records"
    obs=read(rec/f"{arm}-probe.json")
    cal=read(rec/f"{arm}-calibration.json")
    if (obs["arm"]!=arm or cal["arm"]!=arm or obs["files"]!=cal["probe"] or
            tuple(obs["train"]["dev"])!=generate.LOST_WON[arm]):
        raise ValueError("Unverified observations")
    for kind,files in (("probe",obs["files"]),("calibration",cal["files"])):
        for split in ("train","dev"):
            if sha256((rec/f"{arm}-{split}-{kind}.npz").read_bytes()).hexdigest()!=files[split]:
                raise ValueError("Inconsistent record hash")
    def csv_rows(table):
        with (root/"report"/(table+".csv")).open() as fp:
            return [r for r in csv.DictReader(fp) if r["arm"]==arm]
    data=series(arm,csv_rows("observed/coverage"),csv_rows("observed/anchors"),
                csv_rows("approximation/risk"),csv_rows("forecast/metrics"),cal["panels"])
    add_controls(data,csv_rows,read(rec/f"{arm}-precision.json"))
    for split in ("train","dev"):
        lost=sum(fields.get(split+"_final/lost",0) for fields in data.values())
        if int(lost)!=obs["train"][split][0]:
            raise ValueError("Final losses disagree with vLLM")
    config=dict(arm=arm,seed=101,budget=256000,depth=4,name="Ouro-CRG-continuation",
                kind="offline-diagnostic",alpha=.1,buckets=32,rank=8,
                probes=obs["files"],calibration=cal["files"],series=digest(data))
    return config,data


def additive_series(root=generate.HERE):
    """One separate terminal receipt across four frozen arms. Never amend the primary uploads."""
    proof=read(root/"report"/"verified.json")
    paths=["report/summary/addition.csv","report/summary/addition-cost.csv"]
    if proof["arms"]!=list(generate.ARMS):
        raise ValueError("Different study")
    check_files(root,proof["sha256"],paths)
    with (root/paths[0]).open() as fp:
        counts=[r for r in csv.DictReader(fp) if not r["i"]]
    with (root/paths[1]).open() as fp:
        costs=list(csv.DictReader(fp))
    values={}
    for arm in generate.ARMS:
        prefix=arm.replace("-","_")+"/"
        timing,=[r for r in costs if r["arm"]==arm]
        for key in ("elapsed","pairs","full","last"):
            values[prefix+key]=float(timing[key])
        for when in ("first","final"):
            for subset in ("all","both","both_stable_wrong3"):
                r,=[r for r in counts if r["arm"]==arm and r["when"]==when and r["subset"]==subset]
                if sum(int(r[k]) for k in ("correct","same","other","tie"))!=int(r["n"]):
                    raise ValueError("Inconsistent addition outcomes")
                for k in ("n","correct","same","other","tie","fixed_positive"):
                    values[prefix+f"{when}_{subset}_{k}"]=int(r[k])
    if not all(math.isfinite(x) and x>=0 for x in values.values()):
        raise ValueError("Invalid measured value")
    data={"step-16000":values}
    return dict(name="Ouro-CRG-additive",kind="offline-diagnostic",arms=list(generate.ARMS),
                seed=101,budget=256000,depth=4,series=digest(data)),data


def run(arm,verify=False):
    import swanlab
    cfg,data=additive_series() if arm=="addition" else archived(arm)
    sig=digest(cfg)
    name=f"continuation-{arm}-256k"
    folder=generate.root()/"swanlab"/name
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"complete.json"
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            receipt=read(done)
            remote=swanlab.Api().run(path_for(receipt,name,sig))
            n,total=check_series(remote,data)
            result=dict(project="loora",name=name,run_id=receipt["id"],state=remote.state,
                        metrics=n,scalars=total,signature=sig,series=cfg["series"])
            write(folder/"verified.json",result)
            write(generate.HERE/"records"/f"{arm}-swanlab.json",result)
            print(name,remote.state,n,total)
            return
        if done.exists():
            raise ValueError("Already logged. Verify the original upload.")
        opts=swanlab.Settings(interactive=False,terminal={"proxy_type":"none"},
              probe={k:False for k in ("hardware","runtime","requirements","conda","git","swanlab","monitor")},
              integration={"webhook":{"url":""}})
        rid="looplora_"+sha256(sig.encode()).hexdigest()[:20]
        log=swanlab.init(project="loora",group="continuation-ouro-crg-101",experiment_name=name,
                mode="online",public=False,id=rid,settings=opts,logdir=str(folder),config=cfg,
                on_online_error="raise",resume="allow")
        try:
            rec=dict(project="loora",name=name,id=log.id,url=str(log.url),signature=sig)
            path_for(rec,name,sig)
            for key,fields in data.items():
                log.log(fields,step=int(key.rsplit("-",1)[-1]))
        except BaseException:
            log.finish(state="aborted")
            raise
        log.finish(state="success")
        write(done,rec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=(*generate.ARMS,"addition"))
    p.add_argument("--verify",action="store_true")
    run(**vars(p.parse_args()))
