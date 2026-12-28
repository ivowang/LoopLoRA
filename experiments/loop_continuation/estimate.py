"""Compare intervention margins, first-order estimates, moment bounds and compressed scores."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import generate, evidence, risk
from .measure import REPORT, save


def divide(a,b):
    return float(a/b) if b else None


def arrays(actual, pred):
    a,b=np.asarray(actual,float),np.asarray(pred,float)
    if a.shape!=b.shape or a.ndim!=1 or not len(a) or not np.isfinite([a,b]).all():
        raise ValueError("Expected nonempty paired finite vectors")
    return a,b


def corr(a,b):
    if not np.ptp(a) or not np.ptp(b):
        return None
    a,b=a-a.mean(),b-b.mean()
    return divide(a@b, np.sqrt((a@a)*(b@b)))


def cells(actual,pred):
    return dict(tp=int((actual & pred).sum()),fp=int((~actual & pred).sum()),
                fn=int((actual & ~pred).sum()),tn=int((~actual & ~pred).sum()))


def changes(actual,pred,old=None):
    """Deltas in logit units. A tie with c counts as losing the strict advantage."""
    a,b=arrays(actual,pred)
    z=(a!=0)&(b!=0)
    err=a-b
    out=dict(n=len(a),true_zero=int((a==0).sum()),pred_zero=int((b==0).sum()),
             nonzero_pair=int(z.sum()),same_sign=int((z&(np.sign(a)==np.sign(b))).sum()),
             true_positive=int((a>0).sum()),pred_positive=int((b>0).sum()),
             pearson=corr(a,b),mean_true=float(a.mean()),mean_pred=float(b.mean()),
             mean_abs_true=float(np.abs(a).mean()),mean_abs_pred=float(np.abs(b).mean()),
             mae=float(np.abs(err).mean()),rms_true=float(np.sqrt((a*a).mean())),
             rmse=float(np.sqrt((err*err).mean())),rmse_ratio=divide(np.linalg.norm(err),np.linalg.norm(a)))
    if old is None:
        return dict(**out,**dict.fromkeys(["true_tie","pred_tie","true_unsafe","pred_unsafe",
                                           "tp","fp","fn","tn"]))
    _,m=arrays(a,old)
    if np.any(m<=0):
        raise ValueError("Original margin must be positive")
    below=a<=-m
    alert=b<=-m
    return dict(**out,true_tie=int((a==-m).sum()),pred_tie=int((b==-m).sum()),
                true_unsafe=int(below.sum()),pred_unsafe=int(alert.sum()),**cells(below,alert))


def calls(by_call):
    """Descriptive signed contractions in logit units with the realized displacement."""
    if by_call.ndim!=2 or len(by_call)!=4 or not by_call.shape[1]:
        raise ValueError("Four nonempty calls required")
    diag=np.square(by_call).sum(0)
    total=by_call.sum(0)
    last=by_call[-1]
    cross=np.square(total)-diag
    return dict(n=len(diag),cross_negative=int((cross<0).sum()),cross_positive=int((cross>0).sum()),
                opposite=int((total*last<0).sum()),both_nonzero=int(((total!=0)&(last!=0)).sum()),
                energy_ratio=divide(total@total,diag.sum()),last_share=divide(last@last,diag.sum()),
                mean_cross=float(cross.mean()),mean_diag=float(diag.mean()),mean_net=float((total**2).mean()),
                **{f"rms_d{j}":float(np.mean(x*x)**.5) for j,x in enumerate(by_call,1)})


@dataclass
class Point:
    by_call: np.ndarray
    old: np.ndarray
    linear: np.ndarray
    measured: np.ndarray | None    # normalized erosion in full and last-only interventions
    delta: np.ndarray | None       # raw on-device margin changes, no division by m_i


def point(d,c,i,k):
    """k=None denotes a pure, held-out rank-eight displacement using probe minus zero."""
    m=d["oo"].astype(float)
    if not len(m) or not np.array_equal(c["denom"],m):
        raise ValueError("Need identical, nonempty exit anchors")
    raw=c["raw"]
    if k is None:
        by=raw[:,:,12]-raw[:,:,13]
        return Point(by,m,-np.stack((by.sum(0),by[-1]))/m,None,None)
    if not 1<=i<k<=10:
        raise ValueError("A later endpoint is required")
    by=raw[:,:,k-1]-raw[:,:,i-1]
    delta=np.stack([d[n][k-i-1].astype(float)-m for n in ("nn","on")])
    return Point(by,m,c["erosion"][:,:,k-1],-delta/m,delta)


def local_paths(c):
    """The fourth-call target depends on which model supplied its prefix."""
    y=c["local"]
    step=c["raw"][:,:,11]-c["raw"][:,:,10]
    return dict(exit_full=(y[0],step.sum(0)),exit_last=(y[1],step[-1]),
                fresh_full=(y[0],y[3]),fresh_last=(y[2],y[4]),
                rounded_full=(y[0],y[5]),rounded_last=(y[2],y[6]))


def risk_row(points,c,k,merged):
    """Task-uniform weights, then equal mass on selected questions of each task."""
    def estimate(name):
        v=c[("merged_" if merged else "")+name]
        scores=v[:,:,12]-v[:,:,13] if k is None else v[:,:,k-1]
        return float(risk.row_upper(scores))

    if not points or (not merged and len(points)!=1):
        raise ValueError("One task or a nonempty history is required")
    w=np.concatenate([np.full(len(x.old),1./len(x.old)) for x in points])/len(points)
    linear=np.concatenate([x.linear for x in points],axis=1)
    r=risk.risks(*linear,w)
    # Inspect how much of the squared erosion is concentrated on one selected question.
    masses=w*np.square(linear).sum(0)
    out=dict(tasks=len(points),n=len(w),max_energy_share=divide(masses.max(),masses.sum()),
             min_margin=float(min(x.old.min() for x in points)),
             full_tail=risk.tail(linear[0],w),last_tail=risk.tail(linear[1],w),
             approx_tail=r["tail"],approx_unsafe=r["unsafe"],upper=r["upper"],
             marginal=r["marginal"],hashed=estimate("hashed"),lowrank=estimate("lowrank"))
    if k is None:
        return dict(**out,**dict.fromkeys(["actual_tail","actual_unsafe","actual_full_tail",
                                           "actual_last_tail","actual_full_unsafe","actual_last_unsafe"]))
    a=np.concatenate([x.measured for x in points],axis=1)
    actual=risk.risks(*a,w)
    return dict(**out,actual_tail=actual["tail"],actual_unsafe=actual["unsafe"],
                actual_full_tail=risk.tail(a[0],w),actual_last_tail=risk.tail(a[1],w),
                actual_full_unsafe=actual["all_unsafe"],actual_last_unsafe=actual["last_unsafe"])


def trigger(actual, pred):
    """The positive-part penalty is active strictly above one, unlike a per-word tie."""
    a,b=arrays(actual,pred)
    # Guard only against floating-point error in reductions of a score exactly at one.
    tol=1.e-12
    pos=(a-1)>tol
    fire=(b-1)>tol
    counts=cells(pos,fire)
    return dict(n=len(a),positive=int(pos.sum()),fired=int(fire.sum()),**counts,
                near_ref=int((np.abs(a-1)<=tol).sum()),near_est=int((np.abs(b-1)<=tol).sum()),
                false_positive_rate=divide(counts["fp"],(~pos).sum()),
                false_negative_rate=divide(counts["fn"],pos.sum()),
                false_among_fired=divide(counts["fp"],fire.sum()),
                mean_true=float(a.mean()),mean_pred=float(b.mean()),pearson=corr(a,b),
                mae=float(np.abs(a-b).mean()),rmse_ratio=divide(np.linalg.norm(a-b),np.linalg.norm(a)))


def tables(panels,values,arm,split,tasknames):
    """All eligible positions selected at exit, irrespective of language-model pass/fail."""
    out={name:[] for name in ("changes","calls","risk","triggers","local")}
    base=dict(arm=arm,split=split)
    nonempty=[]
    pool={"next":[],"final":[],"all":[]}
    steps={}
    history={k:[] for k in [None,*range(2,11)]}

    def describe(key,points):
        old=np.concatenate([x.old for x in points])
        by=np.concatenate([x.by_call for x in points],axis=1)
        out["calls"].append(dict(**key,**calls(by)))
        delta=np.concatenate([x.delta for x in points],axis=1)
        pred=np.stack((by.sum(0),by[-1]))
        for j,name in enumerate(("full","last")):
            out["changes"].append(dict(**key,path=name,**changes(delta[j],pred[j],old)))

    def risk_diagnostic(i,k,xs,merged):
        scope=("history" if merged else "task")+("_probe" if k is None else "")
        row=risk_row(xs,values[i],k,merged)
        out["risk"].append(dict(**base,scope=scope,i=i,k=k,task=tasknames[i-1],**row))

    for i in range(1,10):
        d,c=panels[i],values[i]
        active=len(d["oo"])>0
        if active:
            nonempty.append(i)
        if not nonempty:
            continue
        key=dict(**base,level="cell",i=i,task=tasknames[i-1])
        # i denotes the boundary that has just been summarized. Never include task k.
        for k in [None,*range(i+1,11)]:
            if active:
                obs=point(d,c,i,k)
                risk_diagnostic(i,k,[obs],False)
                history[k].append(obs)
                if k is not None:
                    describe(dict(**key,k=k),[obs])
                    pool["all"].append(obs)
                    if k==i+1:
                        pool["next"].append(obs)
                    if k==10:
                        pool["final"].append(obs)
            risk_diagnostic(i,k,history[k],True)
        if active and split=="dev":
            for path, pair in local_paths(c).items():
                out["local"].append(dict(**key,path=path,**changes(*pair)))
                steps.setdefault(path,[]).append(pair)
    for level,points in pool.items():
        if points:
            describe(dict(**base,level=level,i=None,task=None,k=None),points)
    for path,seq in steps.items():
        pair=[np.concatenate(x) for x in zip(*seq,strict=True)]
        out["local"].append(dict(**base,level="all",i=None,task=None,path=path,**changes(*pair)))

    # Decompose the decision error rather than comparing every variant to its own threshold.
    pairs=[("approx_tail","upper"),("approx_tail","marginal"),("approx_tail","hashed"),
           ("approx_tail","lowrank"),("upper","hashed"),
           ("hashed","lowrank"),("upper","lowrank")]
    for scope in ("task","history","task_probe","history_probe"):
        rows=[r for r in out["risk"] if r["scope"]==scope]
        groups={"all":rows}
        checks=list(pairs)
        if not scope.endswith("_probe"):
            groups.update(next=[r for r in rows if r["k"]==r["i"]+1],
                          final=[r for r in rows if r["k"]==10])
            checks.extend(("actual_tail",q) for q in ("approx_tail","upper","marginal","hashed","lowrank"))
        for level,group in groups.items():
            if not group:
                continue
            for ref,est in checks:
                metrics=trigger([r[ref] for r in group],[r[est] for r in group])
                out["triggers"].append(dict(**base,scope=scope,level=level,ref=ref,est=est,**metrics))
    return out


def run(out=REPORT, folder=evidence.RECORDS, arms=generate.ARMS):
    rows={}
    for arm in arms:
        names=generate.archive(arm)["tasks"]
        for split in evidence.SPLITS:
            d,cg=evidence.load(arm,split,True,folder)
            result=tables(d,cg,arm,split,names)
            for name,data in result.items():
                rows.setdefault(name,[]).extend(data)
            for r in result["changes"]:
                if r["level"]=="final":
                    print(arm,split,r["path"],"n",r["n"],"RMSE/no change",r["rmse_ratio"],
                          "crossings",r["true_unsafe"],"TP",r["tp"],"FP",r["fp"])
    for name,data in rows.items():
        save(out/"approximation"/(name+".csv"),data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=REPORT)
    cli.add_argument("--folder",type=Path,default=evidence.RECORDS)
    cli.add_argument("--arms",nargs="+",choices=generate.ARMS,default=generate.ARMS)
    run(**vars(cli.parse_args()))
