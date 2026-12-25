"""Exploratory comparison with direct relative drift on frozen input witnesses."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import math
import multiprocessing as mp
from statistics import fmean, median

import torch

from . import fixed_inputs as fi, optimization as opt
from .local_sources import snapshots

METHODS = ("joint","block","training")


def ratios(old,change,training):
    """Entry has separate marginal energies. Change includes the cross term."""
    entry = old["U"] + old["V"]
    if not all(math.isfinite(v) and v>0 for v in
               (entry,old["block"],change["E"],change["joint"],change["block"],training)):
        raise ValueError("Nonpositive energy. Review the affected projection before reporting ratios.")
    direct = change["E"]/entry
    result = dict(marginal=entry,marginal_hat=old["block"],true_relative=direct,
                  numerator=change["joint"]/change["E"],denominator=old["block"]/entry)
    for method in METHODS:
        estimate = training if method=="training" else change[method]/old["block"]
        ratio = estimate/direct
        result[method+"_relative"] = estimate
        result[method+"_ratio"] = ratio
        result[method+"_log_error"] = abs(math.log2(ratio))
    if not math.isclose(result["joint_ratio"],result["numerator"]/result["denominator"],rel_tol=1e-12):
        raise ValueError("Wrong relative scale.")
    return result


def summarize(rows):
    fields = ["numerator","denominator","true_relative"] + [
        m+suffix for m in METHODS for suffix in ("_ratio","_log_error")]
    values = {k:median(r[k] for r in rows) for k in fields}
    for m in METHODS:
        values["rho_"+m] = fi.spearman([r["true_relative"] for r in rows],[r[m+"_relative"] for r in rows])
        if values["rho_"+m] is None:
            raise ValueError("A constant column requires explicit handling.")
    return values


def index(model,bench,which):
    store = {}
    with gzip.open(fi.OUTPUT/f"{which}-projections.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            if (r["model"],r.get("bench",r.get("benchmark"))) != (model,bench):
                continue
            key = (r.get("arm",r.get("method")),int(r["stage"]),r["projection"])
            if key in store:
                raise ValueError("Duplicate reference projection.")
            store[key] = r
    return store


def projection(x,entry,end,name,host,fixed,trained):
    delta = fi.difference(entry,end,name,host)
    a,b = (delta.current or delta.host)[0]
    shape = (b.shape[0],a.shape[1])
    initial = fi._dense(entry,name,host,shape)
    diff = tuple(y.sub_(z) for y,z in zip(fi._dense(end,name,host,shape),initial,strict=True))
    history = entry["shared"]["moments"][name]
    old = fi.measure(x,initial,history)
    change = fi.measure(x,diff,history)
    term = opt.projection(entry,name,host,change)
    for r,reference,fields in [(change,fixed,("E","joint","block","g00","g01","g11")),
                               (term,trained,("joint","denominator","now","lag","cross"))]:
        if any(not math.isclose(r[k],float(reference[k]),rel_tol=1e-10,abs_tol=1e-15) for k in fields):
            raise ValueError("Recomputed drift disagrees with locked inputs or stage-end protection.")
    return ratios(old,change,term["joint"])


@torch.no_grad()
def collect(model,bench,release,evidence):
    archive = fi.read(fi.OUTPUT/"preflight.json")
    fi.verify_preflight(archive,release)
    x,identity = fi.witness(model,bench,archive)
    identity["batch_order"] = fi.check_batch_order(model,bench,release)
    if identity != evidence["inputs"][f"{model}-{bench}"]:
        raise ValueError("Need the original unadapted activations.")
    tasks = identity["order"]
    fixed,trained = [index(model,bench,which) for which in ("fixed","optimization")]
    records,switches,groups = [],[],[]
    for arm in fi.ARMS:
        header = dict(model=model,bench=bench,arm=arm)
        host = fi.treatment(arm).host
        states = snapshots(model,bench,arm,tasks,release,evidence)
        before = next(states)
        stats = []
        for stage,(after,task) in enumerate(zip(states,tasks[1:],strict=True),2):
            rows = []
            tag = header | dict(stage=stage,task=task)
            for j,name in enumerate(identity["projection_order"]):
                key = (arm,stage,name)
                a,b = fixed.pop(key),trained.pop(key)
                if a["task"] != task or b["task"] != task:
                    raise ValueError("Inconsistent training order.")
                r = projection(fi.old_prompts(x,stage,j),before,after,name,host,a,b)
                rows.append(r)
                records.append(tag | dict(projection=name) | r)
            before = after
            stats.append(summarize(rows))
            switches.append(tag | stats[-1])
        groups.append(header | {k:fmean(s[k] for s in stats) for k in stats[0]})
        print(model,bench,arm,len(stats),flush=True)
    if fixed or trained:
        raise ValueError("Unused reference entries.")
    return records,switches,groups


def main():
    archive = f"release-{fi.digest(sorted(fi.ARMS))[:16]}.json"
    release = fi.read(fi.ROOT/archive)
    evidence = fi.read(fi.OUTPUT/"fixed-sources.json")
    if release != fi.read(fi.OUTPUT/archive) or fi.digest(release) != evidence["release"]:
        raise ValueError("Mismatched artifacts.")
    rows,steps,groups = [],[],[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(collect,m,b,release,evidence) for m in fi.MODELS for b in fi.BENCHES]
        for job in jobs:
            a,b,c = job.result()
            rows.extend(a)
            steps.extend(b)
            groups.extend(c)
    if (len(rows),len(steps),len(groups)) != (5760,160,20):
        raise ValueError("Missing calibrated projections.")
    (fi.OUTPUT/"calibration-projections.csv.gz").write_bytes(fi.compressed_csv(rows))
    fi.csv_file(fi.OUTPUT/"calibration-switches.csv",steps)
    fi.csv_file(fi.OUTPUT/"calibration.csv",groups)
    lines = ["# 归一化后的局部变化估计",
             "[口径与公式](../../../docs/studies/cross-loop-operators/fixed-inputs.md#相对变化的校准) · [逐投影](calibration-projections.csv.gz) · [逐次切换](calibration-switches.csv) · [汇总](calibration.csv)",
             "探索性分析。分子、分母为同批冻结输入的估计与直接测量之比。相对量先逐投影相除，之后才在每次切换内取中位数，最后对切换等权平均。两列汇总值相除不能得到汇总的相对量。",
             "同输入联合、同输入分块、训练项三列是对直接相对变化量的估计倍数，1 表示一致。前两列不含阻尼。训练项是从段末已提交权重用 FP64 按训练公式重建的逐投影历史项，包含标定统计与阻尼，未乘外部系数。附表是逐投影绝对对数误差和切换内秩相关。此处没有估计生成分数或遗忘。"]
    for m in fi.MODELS:
        for b in fi.BENCHES:
            sub = [r for r in groups if (r["model"],r["bench"])==(m,b)]
            lines.append(f"## {m.title()} · {b.upper()}")
            for labels,keys in [
                (["分子","分母","直接相对变化","同输入联合","同输入分块","训练项"],
                 ["numerator","denominator","true_relative",*[k+"_ratio" for k in METHODS]]),
                (["联合误差","分块误差","训练误差","ρ 联合","ρ 分块","ρ 训练"],
                 [*[k+"_log_error" for k in METHODS],*["rho_"+k for k in METHODS]])]:
                lines.append(fi.table(["方法",*labels],[[fi.LABEL[r["arm"]],*[f"{r[k]:.4f}" for k in keys]]
                                                       for r in sub]))
    (fi.OUTPUT/"calibration.md").write_text("\n\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
