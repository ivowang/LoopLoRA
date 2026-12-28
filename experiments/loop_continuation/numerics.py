"""Reproduce the dev-only paired single-step precision control from numeric files."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import evidence as ev, generate, estimate
from .evidence import check
from .measure import save,REPORT


def check_values(d,ref):
    n=len(ref["q"])
    check(set(d)=={"q","pos","pre","control","delta","slope"} and
          all(np.array_equal(d[k],ref[k]) for k in ("q","pos")),
          "Changed selection in the single-step control")
    check(all(d[k].shape==(3,n) and np.isfinite(d[k]).all() for k in
              ("pre","control","delta","slope")) and np.array_equal(d["pre"],d["control"]),
          "Non-finite measurement or nonzero control")


def analyze(arm,folder,meta,*,raw_path=None):
    c=folder/f"{arm}-calibration.json"
    check(arm==meta["arm"] and ev.sha(c)==meta["calibration"] and
          meta["driver"]==ev.sha(generate.HERE/"precision.py") and meta["matmul"]=="highest",
          "Precision probe provenance mismatch")
    _,cal=ev.load(arm,"dev",True,folder)
    data=ev.unpack(raw_path or folder/f"{arm}-precision.npz",meta["file"])
    active=[]
    for i in data:
        empty=dict(q=np.array([],int),pos=np.array([],int))
        check_values(data[i],cal[i] if "q" in cal[i] else empty)
        if len(data[i]["q"]):
            active.append(i)
    original=np.hstack([cal[i]["local"] for i in active])
    stats=meta["stats"]
    modes=["bf16","fp32_rounded","fp32"]
    check([s["mode"] for s in stats]==modes and
          len({(s["batches"],s["tokens"],s["rows"]) for s in stats})==1 and
          all(s["rows"]==original.shape[1] and 0<s["batches"]==s["backward"] and
              s["forwards"]==3*s["batches"] and s["elapsed"]>0 and s["motion"]>0 for s in stats)
          and stats[0]["motion"]==stats[1]["motion"],"Inconsistent precision controls")
    result=[]
    for i in [*active,None]:
        tasks=[i] if i else active
        x,p=[np.hstack([data[j][k] for j in tasks]).astype(float) for k in ("delta","slope")]
        orig=cal[i]["local"] if i else original
        for d,mode in enumerate(modes):
            values=estimate.changes(x[d],p[d])
            result.append(dict(arm=arm,split="dev",i=i,mode=mode,
                  deployment_equal=int((x[d]==orig[0]).sum()) if not d else None,
                  deployment_delta_mae=float(np.mean(np.abs(x[d]-orig[0]))) if not d else None,
                  deployment_slope_mae=float(np.mean(np.abs(p[d]-orig[5]))) if not d else None,
                  **{k:v for k,v in values.items() if k not in
                     ("true_tie","pred_tie","true_unsafe","pred_unsafe","tp","fp","fn","tn")}))
    return result


def pack(arm):
    source=generate.root()/"precision"/arm
    meta=ev.read(source/"complete.json")
    folder=ev.RECORDS
    results=analyze(arm,folder,meta,raw_path=source/"precision.npz")
    with NamedTemporaryFile(dir=folder,delete=False) as temp:
        temp.write((source/"precision.npz").read_bytes())
    tmp=Path(temp.name)
    try:
        check(ev.sha(tmp)==meta["file"],"Precision records changed")
        tmp.replace(folder/f"{arm}-precision.npz")
    finally:
        tmp.unlink(missing_ok=True)
    ev.write(folder/f"{arm}-precision.json",meta)
    for r in results:
        if not r["i"]:
            print(arm,r["mode"],r["n"],r["rmse_ratio"],r["deployment_equal"])


def run(out=REPORT,folder=ev.RECORDS):
    tables,costs=[],[]
    for arm in generate.ARMS:
        meta=ev.read(folder/f"{arm}-precision.json")
        tables.extend(analyze(arm,folder,meta))
        for s in meta["stats"]:
            costs.append(dict(arm=arm,**s))
    save(out/"approximation"/"precision.csv",tables)
    save(out/"approximation"/"precision-cost.csv",costs)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack",choices=generate.ARMS)
    args=cli.parse_args()
    if args.pack:
        pack(args.pack)
    else:
        run()
