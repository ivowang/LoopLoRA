"""Explore the sources of the local Q/V change on current and earlier dev prompts.

Requires the fixed-input run. No generated text, task scores or calibration
activations enter the computations. SD direction amplitudes are taken at commit.
"""
import csv
import gzip
from importlib import import_module
import math
from statistics import fmean, median

import torch

from . import fixed_inputs as fi
from .protocol import reference
from .sd_intervention import amplitudes

LABELS = {"sd-lora":"SD-LoRA", **{k:fi.LABEL[k] for k in
          ("protect-sd-lora","lag-sd-lora","lag-lora","lag-inflora")}}
SD = ("sd-lora","protect-sd-lora","lag-sd-lora")
RATIOS = {
    "shared_share": ("E_shared","E_host","E_shared"),
    "interaction": ("C_host_shared","E_host","E_shared"),
    "new_share": ("E_new","E_amp","E_new"),
    "sd_interaction": ("C_amp_new","E_amp","E_new"),
}


def panels(x, stage, index):
    earlier = fi.old_prompts(x, stage, index)
    return earlier, x[len(earlier):len(earlier)+8,index]


def ratio(row, keys):
    num,a,b = (row[k] for k in keys)
    return num/(a+b) if num is not None and a+b > 0 else None


def energies(x, delta, *, sd, maps):
    """Compute physical outputs first, without dividing a near-cancelled net change."""
    if x.ndim != 3 or not x.numel() or (sd and len(delta.host) < 2):
        raise ValueError("Expected prompts by pass by input channel and adjacent SD stages.")
    x = x.double()
    prev = torch.zeros_like(x)
    prev[:,1:] = x[:,:-1]
    terms = delta.host + delta.current + delta.previous
    width = terms[0][1].shape[0] if terms else 1

    def apply(z, parts):
        if not parts:
            return z.new_zeros(*z.shape[:2],width)
        a,b = fi._stack(parts)
        if a.shape[1] != z.shape[2] or b.shape != (width,a.shape[0]):
            raise ValueError("Inconsistent physical projection dimensions.")
        return (z @ a.T) @ b.T

    original, current, lag = maps
    if any(w.dtype != torch.double or w.shape != (width,x.shape[-1]) for w in maps):
        raise ValueError("Expected compatible dense FP64 endpoint differences.")
    # A change of low-rank coordinates alone must not turn zero physical
    # displacement into a nonzero denominator. Keep genuine tiny changes.
    h = x @ original.T
    s = x @ current.T + prev @ lag.T
    for direct,factored in ((h,apply(x,delta.host)),
                            (s,apply(x,delta.current) + apply(prev,delta.previous))):
        if not torch.allclose(direct,factored,rtol=1e-9,atol=1e-12):
            raise ValueError("Low-rank and dense output changes disagree.")
    dot = fi._dot
    row = dict(E=dot(h+s,h+s), E_host=dot(h,h), E_shared=dot(s,s),
               C_host_shared=2*dot(h,s), E_amp=None, E_new=None, C_amp_new=None)
    if sd:
        a = apply(x,delta.host[:-1])
        n = apply(x,delta.host[-1:])
        row.update(E_amp=dot(a,a),E_new=dot(n,n),C_amp_new=2*dot(a,n))
        if abs(row["E_host"] - row["E_amp"] - row["E_new"] - row["C_amp_new"]) > (
                1e-11 * max(row["E_amp"]+row["E_new"],1.e-15)):
            raise ValueError("Inconsistent SD-LoRA internal changes.")
    row.update({key:ratio(row,keys) for key,keys in RATIOS.items()})
    if (any(x is not None and not math.isfinite(x) for x in row.values())
            or abs(row["E"]-row["E_host"]-row["E_shared"]-row["C_host_shared"])
            > 1e-11*max(row["E_host"]+row["E_shared"],1.e-15)):
        raise ValueError("Invalid energy or cross term.")
    return row


def compare(row, dense):
    for key in ("E","E_host","E_shared","C_host_shared"):
        if not math.isclose(row[key],float(dense[key]),rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError(f"Fixed-input energy mismatch in {key}.")


def confirm_earlier(row, baseline, inputs, task):
    if (baseline["task"] != task or int(baseline["old_prompts"]) != len(inputs)
            or int(baseline["passes"]) != inputs.shape[1]
            or (baseline["host_fraction"] == "") != (row["shared_share"] is None)):
        raise ValueError("Different earlier-input panel or undefined fraction.")
    compare(row,baseline)
    if (row["shared_share"] is not None and not math.isclose(
            1. - float(baseline["host_fraction"]),row["shared_share"],rel_tol=0.,abs_tol=1e-12)):
        raise ValueError("Different physical branch share.")


def summarize(rows):
    if not rows:
        raise ValueError("No projections.")
    result = {"projections":len(rows)}
    for name,keys in RATIOS.items():
        n = sum(r[name] is not None for r in rows)
        result[name] = fi._aggregate(rows,name,median)
        result["n_"+name] = n
        result["pooled_"+name] = ratio({k:math.fsum(r[k] for r in rows) for k in keys},keys) if n else None
    return result


def aggregate(rows):
    if not rows:
        raise ValueError("No switches.")
    result = {"switches":len(rows)}
    for key in RATIOS:
        result["n_"+key] = sum(r[key] is not None for r in rows)
        for k in (key,"pooled_"+key):
            result[k] = fi._aggregate(rows,k,fmean)
    return result


def snapshots(model, bench, arm, tasks, release, evidence):
    tag = f"{model}-{bench}-{arm}"
    if arm == "sd-lora":
        archive = import_module("experiments.loop-interventions-seed11.inputs")
        item = reference(model,bench,"sd_lora")[1]
        locked = release["references"][tag]
        if fi.digest(item) != locked["archive"] or locked["order"] != tasks:
            raise ValueError("Different archived SD-LoRA record.")
        for i in range(1,len(tasks)+1):
            if archive.checkpoint(model,bench,arm,i)[1] != item["artifacts"]["checkpoints"][str(i)]["sha256"]:
                raise ValueError("Archived weight does not match the release.")
            bank = archive.bank(model,bench,arm,i)
            if set(bank) != set(fi.names(model)) or len(amplitudes(bank)) != i:
                raise ValueError("Incorrect archived directions.")
            yield {"bank":bank, "shared":{"count":i,"layers":{}}}
        return
    folder = fi.ROOT/model/bench/arm
    run = fi.read(folder/"training.json")
    seal = fi.signature(fi.recipe(model,bench,arm),bench,arm)
    if (run["signature"] != seal or release["plans"][tag]["signature"] != seal
            or len(evidence["weights"][tag]) != len(tasks)):
        raise ValueError("Mismatched formal and fixed-input runs.")
    for i,task in enumerate(tasks,1):
        stats = run["stages"][str(i)]
        state,sha = fi.read_stage(folder,seal,i,stats)
        fi.validate_state(state,model,arm,i,stats)
        if evidence["weights"][tag][i-1] != sha or stats["task"] != task:
            raise ValueError("Changed weight or task.")
        yield state


def fixed_index(model,bench):
    rows = {}
    with gzip.open(fi.OUTPUT/"fixed-projections.csv.gz","rt") as handle:
        for row in csv.DictReader(handle):
            if (row["model"],row["bench"]) != (model,bench) or row["arm"] not in LABELS:
                continue
            key = row["arm"],int(row["stage"]),row["projection"]
            if key in rows:
                raise ValueError("Duplicate old-task value.")
            rows[key] = row
    return rows


@torch.no_grad()
def collect(model,bench,release,evidence):
    archive = fi.read(fi.OUTPUT/"preflight.json")
    fi.verify_preflight(archive,release)
    x,identity = fi.witness(model,bench,archive)
    key = f"{model}-{bench}"
    identity["batch_order"] = fi.check_batch_order(model,bench,release)
    if identity != evidence["inputs"][key]:
        raise ValueError("New and earlier local changes require the exact same witness.")
    tasks = identity["order"]
    previous = fixed_index(model,bench)
    records,steps,groups = [],[],[]
    for arm in LABELS:
        host = "sd_lora" if arm in SD else fi.treatment(arm).host
        header = dict(model=model,bench=bench,arm=arm)
        per_task = {"earlier":[],"current":[]}
        states = snapshots(model,bench,arm,tasks,release,evidence)
        before = next(states)
        for i,(task,after) in enumerate(zip(tasks[1:],states,strict=True),2):
            out = {k:[] for k in per_task}
            for j,name in enumerate(identity["projection_order"]):
                delta = fi.difference(before,after,name,host)
                maps = fi.check_dense(before,after,name,host,delta)
                for panel,inputs in zip(per_task,panels(x,i,j),strict=True):
                    row = energies(inputs,delta,sd=arm in SD,maps=maps)
                    if arm != "sd-lora" and panel == "earlier":
                        baseline = previous.pop((arm,i,name))
                        confirm_earlier(row,baseline,inputs,task)
                    info = header | dict(stage=i,task=task,panel=panel,prompts=len(inputs))
                    records.append(info | {"projection":name} | row)
                    out[panel].append(row)
            for panel,values in out.items():
                step = header | dict(stage=i,task=task,panel=panel) | summarize(values)
                per_task[panel].append(step)
                steps.append(step)
            before = after
        for panel,rows in per_task.items():
            groups.append(header | {"panel":panel} | aggregate(rows))
    if previous:
        raise ValueError("Unmatched earlier-input entries.")
    return records,steps,groups


def publish(records,steps,groups):
    keys = ("model","bench","arm","panel","stage","projection")
    if (len(records) != 11520 or len(steps) != 320 or len(groups) != 40
            or len({tuple(r[k] for k in keys) for r in records}) != len(records)):
        raise ValueError("Incomplete or duplicated observations.")
    (fi.OUTPUT/"local-projections.csv.gz").write_bytes(fi.compressed_csv(records))
    fi.csv_file(fi.OUTPUT/"local-switches.csv",steps)
    fi.csv_file(fi.OUTPUT/"local-sources.csv",groups)
    lines = ["# 同一投影在旧任务和当期任务上的变化",
             "[统计定义](../../../docs/studies/cross-loop-operators/fixed-inputs.md#扩展到当期任务的分支变化) · "
             "[汇总](local-sources.csv) · [逐次切换](local-switches.csv) · "
             "[逐投影，gzip](local-projections.csv.gz) · [旧题主检验](fixed-inputs.md)",
             "探索性分析。使用冻结底座的提示末位置输入，每项 8 条开发提示，所有轮次。旧侧为此前全部任务，"
             "当期侧为这次刚训练的任务。每格依次为旧侧与当期侧，1 表示 100%。每次切换在投影间取中位数，"
             "再对切换等权。能量汇总列先将各投影的分子和分母分别求和再相除，仍对切换等权。",
             "共享占比是共享模块的变化能量除以它与原方法各自变化能量之和。SD 内部新方向占比仅以新增方向和"
             "旧幅度变化两者各自能量之和为分母。交叉列为相应的两倍内积除以同一分母，负数表示变化相消。"
             "分母为零或不适用时记缺失，逐切换 CSV 给出有效投影数。"
             "这两种比例不能互相直接换算。没有传播后续层的变化，不能作为生成分数的归因。"]
    def fmt(value):
        return "—" if value is None else f"{value:.4f}"
    for model in fi.MODELS:
        for bench in fi.BENCHES:
            body = []
            for arm,label in LABELS.items():
                v = {r["panel"]:r for r in groups if (r["model"],r["bench"],r["arm"]) == (model,bench,arm)}
                fields = ("shared_share","pooled_shared_share","interaction","new_share","pooled_new_share","sd_interaction")
                body.append([label,*[" / ".join(fmt(v[k][field]) for k in ("earlier","current")) for field in fields]])
            lines.append(f"## {model.capitalize()} · {bench.upper()}")
            lines.append(fi.table(["方法","共享占比","能量汇总","组合交叉","SD 内部新方向占比","SD 能量汇总","SD 内部交叉"],body))
    (fi.OUTPUT/"local-sources.md").write_text("\n\n".join(lines)+"\n")


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    filename = f"release-{fi.digest(sorted(fi.ARMS))[:16]}.json"
    release = fi.read(fi.ROOT/filename)
    evidence = fi.read(fi.OUTPUT/"fixed-sources.json")
    if release != fi.read(fi.OUTPUT/filename) or fi.digest(release) != evidence["release"]:
        raise ValueError("Require the approved wave and fixed-input evidence.")
    records,steps,groups = [],[],[]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(collect,m,b,release,evidence) for m in fi.MODELS for b in fi.BENCHES]
        for job in jobs:
            a,b,c = job.result()
            records.extend(a)
            steps.extend(b)
            groups.extend(c)
    publish(records,steps,groups)


if __name__ == "__main__":
    main()
