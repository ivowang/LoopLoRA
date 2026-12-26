"""Recompute the paper tables from archived numerical outcomes only."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean

from experiments.long_training_retention.catalog import require, digest
from looplora.scoring import task_metric
from .archive import RECORDS, read_gz, validate_pair, ordered_evidence
from .evaluate import select
from .metrics import (summarize, pairs, diagnostic, influence, operation, margin_signs, step_usage, scale_differences,
                      choice_counts, choice_sensitivity, format_sensitivity, regrade_readout)

DISPLAY = dict(ours="分轮校正", inflora="InfLoRA", fisher="多深度 Fisher", mixed="Mixed LoRA",
               base="底座",plain="顺序 LoRA")
SERIAL = ("ours", "inflora", "fisher")
ALL = ["base", *SERIAL, "mixed"]
MODELS = {"ouro-trace":"Ouro × TRACE", "ouro-crg":"Ouro × CRG",
          "inkling-trace":"Inkling × TRACE", "inkling-crg":"Inkling × CRG"}


def coverage(count, methods, native=False):
    panels = ["readouts"] if native else ["study"]
    return {(m,k,j) for m in methods for k,j in select(count,m,panels,None)}


def aggregate(source, required):
    observed = {}
    per_task = {}
    for frame in source["entries"]:
        m,k,j = (frame[x] for x in ("method","k","j"))
        require(frame["task"] == source["names"][j-1] and (m,k,j) not in observed, "Duplicate or stale cell")
        values = frame["values"]
        require(values and abs(frame["score"]-fmean(x["value"] for x in values)) < 1e-8, "Wrong score")
        info = (frame.get("ids"),frame.get("prompts"),[x["cluster"] for x in values])
        require(info == per_task.setdefault(j, info), "Different eval IDs, prompts or duplicates")
        observed[m,k,j] = values
    require(set(observed) == required, "Incomplete or extraneous evaluation panel")
    return observed


def compare_engines(vllm,native):
    validate_pair(vllm,native)
    index = {(f["method"],f["k"],f["j"]):f for f in vllm["entries"]}
    for y in native["entries"]:
        m,k,j = (y[field] for field in ("method","k","j"))
        x = index[m,k,j]
        xy = list(zip(x["values"],y["values"],strict=True))
        yield dict(method=m, stage=k, position=j, task=y["task"], count=len(xy),
                   changed_tokens=sum(a["hash"] != b["hash"] for a,b in xy),
                   changed_score=sum(a["value"] != b["value"] for a,b in xy),
                   vllm=x["score"], native=y["score"], vllm_minus_native=x["score"]-y["score"])


def operation_rows(panel,names,engine):
    for (m,k,j),rows in sorted(panel.items()):
        task = names[j-1]
        if task not in ("binary_matrix","rotate_matrix") or k<j:
            continue
        ref = None if m=="mixed" else panel[m,j,j]
        yield dict(engine=engine,method=m,stage=k,task=task,position=j,**operation(rows,ref))


def matrix_table(rows,size,title):
    fields,by_task = [],{}
    for r in rows:
        if r["stage"]!=size:
            continue
        by_task.setdefault(r["task"],{})[r["engine"],r["method"]] = r
        fields.append([r["task"],DISPLAY[r["method"]]+" · "+r["engine"],
                       f'{r["solved_identity"]} / {r["identity"]}',r["require_change"],
                       r.get("acquired_change","—"),r["solved_change"],r["copies_wrong"],r["invalid_change"]])
    summary = []
    for task,pool in by_task.items():
        require(len({r["require_change"] for r in pool.values()})==1,"Different nonidentity denominators")
        def count(m,engine="vllm"):
            r = pool.get((engine,m))
            return f'{r["acquired_change"]} → {r["solved_change"]}' if r else "—"
        m = pool["vllm","mixed"]
        summary.append([title,task,m["require_change"],*[count(method) for method in SERIAL],
                        m["solved_change"],count("ours","native")])
    lines = ["### 按标准答案是否改变输入矩阵分组", "",
             "事后分析。用原判分器对原样返回输入矩阵打分。能够得分的为恒等题，其余为需要变换的题。后四项计数只针对需要变换的子集。原样输出按数值矩阵比较，包含刚学完时没有答对的题。两种解码器分列。", ""]
    lines += table(["任务","方法","终点恒等题正确 / 题数","需变换题数","刚学完正确","终点正确","终点原样输出","终点无效"],fields)
    lines += ["[各阶段及刚学完答对题的变化](matrix-operations.csv)", ""]
    return summary,"\n".join(lines)


def timing(steps, seen):
    """A step that spans two data passes counts as fresh if it includes any unseen row."""
    hits = [i for i,s in enumerate(steps,1) if s.get("conflicts",0)>0]
    require(len(steps)==len(seen) and
            all(0 <= n <= s["rows"] for s,n in zip(steps,seen)), "Wrong first appearances")
    fresh = sum(n>0 for n in seen)
    active = sum(seen[i-1]>0 for i in hits)
    return dict(unique=sum(seen),fresh=fresh,fresh_active=active,
                repeat=len(seen)-fresh,repeat_active=len(hits)-active,
                first_active=hits[0] if hits else None,last_active=hits[-1] if hits else None)


def trajectory_rows(training):
    steps = training["steps"]
    require(not training["partial"] and training["signature"] == digest(training["configuration"])
            and training["step_hash"] == digest(steps), "Wrong training digest")
    start = 0
    for r in training["trajectory"]:
        k = r["stage"]
        portion = steps[start:r["g"]]
        active = [x for x in portion if x.get("conflicts",0) > 0]
        require(len(active) == r["conflicts"], "Unverified conflicting step")
        cal = r["calibration"]
        shared = sum(x["gain_shared"] for x in active)
        extra = sum(x["gain_joint"]-x["gain_shared"] for x in active)
        yield dict(stage=k, task=r["task"], end=r["g"], steps=len(portion),
                   **timing(portion,r["first_seen"]),
                   examples=sum(x["rows"] for x in portion), tokens=sum(x["tokens"] for x in portion),
                   micro=sum(x["micro"] for x in portion), elapsed=portion[-1]["elapsed"],
                   peak_gib=r["peak_bytes"]/2**30, cal_seconds=r["cal_seconds"],
                   correction_seconds=sum(x.get("correction_seconds",0.) for x in portion),
                   active=len(active), fraction=len(active)*100/len(portion), row_count=len(r["b"]),
                   selected=sum(x["selected"] for x in cal), covered=sum(x["covered"] for x in cal),
                   eos=sum(x["selected_eos"] for x in cal), only_eos=sum(x["only_eos"] for x in cal),
                   shared=shared, extra=extra, extra_pct=100*extra/shared if shared else None,
                   nonzero=sum(x["z_norm"]>0 for x in active), c_rms=r["rms"], c_max=r["max_abs"],
                   max_violation=max(x.get("violation",0) for x in portion),
                   min_slack=min(x.get("slack_min",0) for x in portion), audit=r["recomputed"]["error"])
        start = r["g"]
    require(start == len(steps), "Uncommitted updates")


def fmt(value, places=2):
    return "—" if value is None else f"{value:.{places}f}"


def table(header,rows):
    out = ["| "+" | ".join(header)+" |", "|---|"+"---:|"*(len(header)-1)]
    for row in rows:
        require(len(row)==len(header), "Table layout")
        out.append("| "+" | ".join(map(str,row))+" |")
    out.append("")
    return out


def save_csv(dest,rows):
    names = dict.fromkeys(k for r in rows for k in r)
    with dest.open("w",encoding="utf-8",newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=names,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def stage_matrix(data,names,method):
    axis = range(1,len(names)+1)
    def row(k):
        scores = [fmt(fmean(x["value"] for x in data[method,k,j])) for j in axis]
        scores[k-1] = "**"+scores[k-1]+"**"
        return [str(k)+" "+names[k-1],*scores]
    return table([DISPLAY[method],*map(str,axis)],[row(k) for k in axis])


def choice_diagnostics(data,names,totals,meta,datasets,title):
    size = len(names)
    require(names[:2]==["C-STANCE","FOMC"] and size==8, "Expected the fixed TRACE order")
    cells,summary,details = {},[],[]
    for (m,k,j),items in sorted(data.items()):
        if j>2 or m=="base":
            continue
        prior = data[m,j,j] if k>j and m!="mixed" else None
        counts = choice_counts(items,prior)
        cells[m,k,j] = counts
        datasets["label-cells"].append(dict(meta,method=m,stage=k,position=j,task=names[j-1],**counts))
    columns = ("count","valid","exact","first_right","stopped","lost","lost_right","lost_wrong","lost_other")
    for m in (*SERIAL,"mixed"):
        end = [cells[m,size,j] for j in (1,2)]
        start = [cells[m,j,j] for j in (1,2)] if m!="mixed" else None
        result = choice_sensitivity(totals[m],size,end,start)
        result.update(format_sensitivity(data,names,m))
        counts = {k:sum(r[k] for r in end) if end[0][k] is not None else None for k in end[0]}
        datasets["label-sensitivity"].append(dict(meta,method=m,**counts,**result,
                                                  **{k:totals[m].get(k) for k in ("A","P","F_old")}))
        summary.append([title,DISPLAY[m],f'{counts["exact"]} / {counts["count"]}',
                        counts["first_right"],counts["stopped"],
                        f'{counts["lost_right"]} / {counts["lost"]}' if start else "—",
                        fmt(totals[m]["P"]),fmt(result["first_P"]),fmt(result["adjusted_P"]),
                        fmt(result["adjusted_F_old"])])
        for name,r in zip(names[:2],end,strict=True):
            details.append([name,DISPLAY[m],*[r[k] if r[k] is not None else "—" for k in columns]])
    lines = ["## TRACE 标签选择与停止位置","",
             "以下为事后诊断。按原始生成 token 检查首位是否为 A、B 或 C，不跳过空白，也不在后文搜索。"
             "“即停”要求标签后的下一位就是 EOS。终点的失答以刚学完时整串答对为前提，分为首位仍对但继续生成、选择其他标签、首位并非标签。"
             "三列相加等于失答题数。各项均为题数。",""]
    lines += table(["任务","方法","题数","首位为标签","整串对","首位对","即停","失答","仍对但继续","其他标签","非标签"],details)
    keys = ("exact","first_right","stopped")
    lines += ["### 分轮校正逐阶段复核","",
              "每格依次给出整串正确、首个 token 正确和任一标签后立即停止的题数。三项可以重叠。",""]
    lines += table(["刚学完",*names[:2]],[[names[k-1],*[
        " / ".join(str(cells["ours",k,j][s]) for s in keys) for j in (1,2)]] for k in range(1,size+1)])
    lines += ["### 数值题的首尾空白","",
              "仅去除 NumGLUE 两项输出的首尾空白，再用原判分器整串匹配。其他字符原样保留。",""]
    numbers = []
    for j in (6,7):
        for m in (*SERIAL,"mixed"):
            def score(k,key):
                return sum(x[key]==100 for x in data[m,k,j]) if (m,k,j) in data else "—"
            numbers.append([names[j-1],DISPLAY[m],len(data[m,size,j]),score(j,"value"),score(j,"trim"),
                            score(size,"value"),score(size,"trim")])
    lines += table(["任务","方法","题数","即时对","即时去空白后对","终点对","终点去空白后对"],numbers)
    lines += ["[各阶段统计](label-cells.csv) · [八项均分的敏感性](label-sensitivity.csv)",""]
    return summary,"\n".join(lines)


def choice_overview(rows):
    return ["在 Ouro 64k 的终点分数出现后，另查 C-STANCE 与 FOMC 的首个生成 token。"
            "前四个计数列合并两项开发题。即停统计任一合法标签后立即生成 EOS 的题数。"
            "“仍对 / 失答”给出从整串答对转为答错的题中，首个 token 仍为正确标签的题数及分母。"
            "两项检查仅将上述两项改为首个 token 命中。四项检查另对 NumGLUE-cm 和 NumGLUE-ds 的输出去除首尾空白，其他四项原样。"
            "P 按八项等权，旧项 F 按七项等权。正式分数沿用原判分器。",""] + table(
        ["组别","方法","整串对 / 题数","首位对","即停","仍对 / 失答","原 P","两项检查 P","四项检查 P","四项检查旧项 F"],rows)


def format_means(rows):
    return ["对推理时保留或置零分轮系数的同一批输出，也按上述四项检查重算八任务均分。两列分差均为原样复测减去置零。",""] + table(
        ["组别","原评分差","检查后复测 P","检查后置零 P","检查后分差"],
        [[MODELS[r["tag"]]+" "+str(r["budget"]//1000)+"k",fmt(r["delta"],3),fmt(r["adjusted_repeat"]),
          fmt(r["adjusted_zero"]),fmt(r["adjusted_delta"],3)] for r in rows])


def cell_rows(meta,observations):
    return [dict(meta,**{k:v for k,v in f.items() if k!="values"},
                 rows=len(f["values"]),generated_tokens=sum(r["tokens"] for r in f["values"]))
            for f in observations]


def serial_comparison(ev,tr,ref,datasets,title):
    from .serial_reference import validate
    validate(tr,ev,ref)
    cfg = ref["evidence"]
    raw = dict(ev,entries=ev["entries"]+ref["entries"])
    names = ev["names"]
    data = aggregate(raw,coverage(len(names),[*ALL,"plain"]))
    totals,tasks = summarize(data,names,["ours","plain"])
    paired,individual = pairs(data,names,"plain")
    meta = dict(tag=ev["tag"],budget=ev["n"])
    datasets["budgets"].append(dict(meta,method="plain",**totals["plain"]))
    datasets["tasks"] += [dict(meta,method="plain",**r) for r in tasks["plain"]]
    datasets["pairs"].append(dict(meta,ref="plain",**paired))
    datasets["pair-tasks"] += [dict(meta,ref="plain",**r) for r in individual]
    datasets["cells"] += cell_rows(meta,ref["entries"])
    datasets["serial-source"].append(dict(meta,**{k:v for k,v in cfg.items() if k!="models"}))
    revision = cfg["revision"]
    url = f'https://github.com/ivowang/LoopLoRA/blob/{revision}/experiments/inflora_scaling/plain/evidence/{ev["n"]}.json'
    same = "相同" if cfg["same_first_factors"] else "不同"
    intro = ["## 另一个训练环境中的普通顺序 LoRA","",
             f'按[训练记录]({url})核验另一台训练机上对应的十个阶段权重，在本机按相同的 vLLM 设置重新生成。'
             f'初始参数摘要相同，{cfg["steps"]:,} 步的样本次序、批大小、微批数和监督 token 数逐步一致。'
             f'分轮校正、顺序 LoRA 的首批 CE 分别为 {cfg["candidate_ce"]:.6f}、{cfg["first_ce"]:.6f}，'
             f'梯度范数分别为 {cfg["candidate_norm"]:.6f}、{cfg["first_norm"]:.6f}。'
             f'首段均未使用历史约束，退出首段时两套因子的摘要{same}。分差包含跨环境训练的数值差异。',""]
    intro += stage_matrix(data,names,"plain")
    intro += ["表中分差均为分轮校正减顺序 LoRA。ΔF 为正表示分轮校正净遗忘更多。",""]
    fields = ("A","P","F")
    intro += table(["任务","顺序 LoRA A","顺序 LoRA P","顺序 LoRA F","ΔA","ΔP","ΔF"],
                   [[r["task"],*[fmt(r[k]) for k in fields],*[f'{d[k]:+.2f}' for k in fields]]
                    for r,d in zip(tasks["plain"],individual,strict=True)])
    summary = [title,*[" / ".join(fmt(totals[m][k]) for k in ("A","P","F_old")) for m in ("ours","plain")],
               *[f'{paired[k]:+.2f}' for k in ("learning","A","F_old","P")],same]
    return summary,"\n".join(intro)


def serial_table(rows):
    return ["普通顺序 LoRA 的权重来自另一台训练机。逐步核对训练批次和监督 token 数，再在本机按相同的 vLLM 队列重测完整矩阵。"
            "初始化一致，首段两者都只训练共享因子。末列比较首段训练结束后的因子摘要。该比较包含训练环境差异。"
            "分差为分轮校正减顺序 LoRA。", ""] + table(
        ["组别","分轮校正 A / P / 旧项 F","顺序 LoRA A / P / 旧项 F","Δ(A − U)","ΔA","旧项 ΔF","ΔP","首段因子"],rows)


def displays(title, totals, tasks, data, names, comparisons, tracks, stages, oracle, generation,
             transitions, endpoints):
    size = len(names)
    lines = ["# "+title+" · 历史冲突下的分轮校正", "",
             "[全组比较和口径](README.md) · [方法及复现](../README.md) · [逐任务 CSV](tasks.csv) · [阶段统计](training.csv)", "",
             "## 同预算、同一 vLLM 调度", "",
             "每项等权。U 是本项训练前，A 是本项刚学完，P 是全部训练后，F = A − P。旧任务不含最后一项。Mixed 只测终点。单位为百分点。", ""]
    metrics = ("U","learning","A","P","F","F_old","loss_old","gain_old")
    lines += table(["方法","U","A − U","A","P","F","旧项 F","旧项失分","旧项得分"],
                   [[DISPLAY[m],*(fmt(totals[m].get(k)) for k in metrics)] for m in (*SERIAL,"mixed")])
    lines += ["### 同一题目的配对分差", "",
              "分轮校正减去表中对照。正的 ΔF 表示净遗忘更多。方括号为按任务内重复提示成组重采样的逐项 95% 区间，固定训练结果。", ""]
    def interval(r,k):
        return f'{r[k]:+.2f} [{r[k+"_lo"]:+.2f}, {r[k+"_hi"]:+.2f}]'
    lines += table(["对照","ΔA","ΔP","旧项 ΔF","ΔA − ΔU"],
                   [[DISPLAY[m],*(interval(v,k) for k in ("A","P","F_old","learning"))]
                    for m,v in comparisons.items()])
    lines += ["旧二值任务中，两种方法均在学完时答对的题按任务合并计数。不同对照的共同题集可不同。", ""]
    lines += table(["对照","共同答对","分轮校正失答","对照失答","逐一去掉一项的 ΔP 范围"],
                   [[DISPLAY[m],v["common"],v["ours_lost"],v["ref_lost"],
                     f'{v["P_loo_low"]:+.2f} 至 {v["P_loo_high"]:+.2f}'] for m,v in comparisons.items()])
    lines += ["## 训练阶段 × 评测任务", "",
              "行表示刚训练完的任务，列按同一顺序编号。每格使用该行对应权重在该列全部开发题上的自由生成。对角线为 A，末行为 P，对角线上方一格为下一项的 U。", ""]
    lines += stage_matrix(data,names,"ours")
    lines += ["## 逐任务分数", "",
              "每个顺序方法一行三项，依次为进入前、刚学完、最终。Mixed 给出终点。", ""]
    lines += table(["任务","题数",*(DISPLAY[m]+" U / A / P" for m in SERIAL),"Mixed"],
                   [[name,tasks["ours"][j]["count"],
                     *[" / ".join(fmt(tasks[m][j][key]) for key in ("U","A","P")) for m in SERIAL],
                     fmt(tasks["mixed"][j]["P"])] for j,name in enumerate(names)])
    for m in SERIAL:
        lines += ["### "+DISPLAY[m]+("的" if m=="ours" else " 的")+"学习与保留", "",
                  "失分和得分分别取逐题下降与上升的绝对值，再除以全部题数。二值任务另列由对转错和由错转对的题数。连续任务不将小幅波动计作对错翻转。", ""]
        lines += table(["任务","A − U","F","失分","得分","对转错","错转对","P − Mixed"],
                       [[r["task"], *(fmt(r[k]) for k in ("learning","F","loss","gain")),
                         *(v if v is not None else "—" for v in (r["lost"],r["new"])),
                         fmt(r["P_minus_M"])] for r in tasks[m]])
    lines += ["### 分轮校正的二值任务逐题轨迹", "",
              "只观察各阶段结束后的生成。“恢复”指即时答对、中途答错、最终又答对。“后续才对”指即时没答对，后续至少一次答对。末项没有后继训练。", ""]
    lines += table(["任务","即时对","始终对","恢复","最终失答","后续才对","其中最终失答","始终未对"],
                   [[r["task"],*(r[k] for k in ("initial","initial_retained_always","initial_recovered",
                                                 "initial_lost","late","late_lost","never"))] for r in tracks])
    lines += ["### 哪个后续阶段的下降最大", "",
              "对每项旧任务，从后续相邻阶段中取分数下降最多的一段，同分取最早的一段。只列出有下降的任务。这一项用于定位模型变化，终点分和刚学完的分数均按原先定义计算。", ""]
    drops = [max((r for r in transitions if r["position"]==j),key=lambda r:r["F"])
             for j in range(1,size)]
    lines += table(["评测任务","训练了哪一项","训练前","训练后","净下降","逐题失分","逐题得分"],
                   [[r["task"],r["trained"],*(fmt(r[k]) for k in ("before","after","F","loss","gain"))]
                    for r in drops if r["F"]>1e-8])
    if endpoints[0]["lost_valid"] is not None:
        lines += ["### CRG 从刚学完到终点丢失的正确答案", "",
                  "在刚学完时答对且最终答错的题中，按终点判分器能否解析分成两类。解析失败包括矩阵尺寸不符等情况。达到长度上限是单独统计的重叠集合。每个方法的分母是该任务全部开发题。", ""]
        lines += table(["任务","方法","题数","对转错","格式无效","格式有效但答错","对转错中触顶","错转对"],
                       [[r["task"],DISPLAY[r["method"]],*[r[k] for k in
                         ("count","lost","lost_invalid","lost_valid","lost_length","new")]]
                        for r in endpoints])
    lines += ["[全部相邻阶段的逐任务变化](transitions.csv) · [三个顺序方法从刚学完到终点的变化](endpoint-loss.csv)", "",
              "## 训练中校正何时发生", "",
              "触发步为原始 AdamW 提议使至少一条历史行的可用余量小于零的更新。局部增量是触发步分轮解的一阶收益之和相对同一状态共享解的增加比例。系数 RMS 取该阶段末实际存储的值。历史行数和所选位置均在退出任务时统计，最后一项结束后不再标定。", ""]
    lines += table(["任务","更新","触发","占比 %","非零校正步","局部增量 %","系数 RMS","历史行数","所选位置","其中 EOS"],
                   [[r["task"],r["steps"],r["active"],fmt(r["fraction"]),r["nonzero"],
                     fmt(r["extra_pct"],4),fmt(r["c_rms"],6),r["row_count"],r["selected"],r["eos"]] for r in stages])
    lines += ["### 首次出现和重复暴露时的触发", "",
              "有新样本表示该有效批中至少一个训练行号此前从未出现。全为重复表示整批行号在该阶段之前的更新中均已出现。分子为触发步数，分母为该类更新总数。最后触发步从本阶段第 1 步开始数。首段没有历史。", ""]
    lines += table(["任务","不同训练行","有新样本","全为重复","最后触发步","阶段步数"],
                   [[r["task"],r["unique"],f'{r["fresh_active"]} / {r["fresh"]}',
                     f'{r["repeat_active"]} / {r["repeat"]}' if r["repeat"] else "—",
                     r["last_active"] or "—",r["steps"]] for r in stages])
    if oracle:
        lines += ["### 固定标定位置上的间隔变化", "",
                  "以下为离线重算，使用训练片原有的参考前缀和选中位置。按每组内各题等权后再对有效组等权。预测等于共享因子项加轮次系数项。固定竞争者沿用退出时的次选 token，当前竞争者取新权重下最高的非目标 token。失去领先包含并列。", ""]
        lines += table(["旧任务","读到第几项","预测","其中系数项","固定竞争者","当前竞争者","失去领先 / 非 EOS","失去领先 / EOS"],
                       [[r["task"],r["after"],fmt(r["predicted"],3),fmt(r["depth"],3),fmt(r["fixed_delta"],3),
                         fmt(r["actual_delta"],3),f'{r["lost"]-r["lost_eos"]} / {r["selected"]-r["eos"]}',
                         f'{r["lost_eos"]} / {r["eos"]}'] for r in oracle])
        lines += ["[各组原始统计](margin-groups.csv) · [间隔误差分解](margins.csv)", ""]
    if generation:
        lines += ["## 同一权重的原生解码器复核", "",
                  "两端逐格核对权重、提示 token、题目顺序和长度上限。原生解码沿用动机实验的分批方式。题次包含各任务即时分和末阶段各任务，最后一项只计一次。", ""]
        lines += table(["方法","总题次","生成 token 序列不同","得分不同","原生 A","原生 P","原生全项 F","vLLM P − 原生 P"],
                       [[DISPLAY[g["method"]],g["count"],g["changed_tokens"],g["changed_score"],fmt(g["A"]),fmt(g["P"]),
                         fmt(g["F"]),fmt(g["gap"])] for g in generation])
        lines += ["[逐格跨引擎比较](decoders.csv)", ""]
    return "\n".join(lines)


def constraint_table(rows):
    text = ("每个有覆盖的标定组对应一条历史约束。按该组退出任务时选中的相同位置，分别在下一任务结束和整条任务流终点复算。"
            "仅在预测变化非负的行中统计实测下降。若沿用原竞争者时已下降，计入倒数第二列。"
            "若仅在重选竞争者后下降，计入末列。两列之和等于实测下降行数。"
            "对倒数第二个任务，两次读数来自同一权重。")
    return [text, ""] + table(
        ["组别","复算时点","有效行","预测非负","其中实测下降","固定时已下降","仅重选后下降"],
        [[MODELS[r["tag"]]+" "+str(r["budget"]//1000)+"k","下一项" if r["horizon"]=="next" else "终点",
          r["rows"],r["nonnegative"],r["missed"],r["fixed_decline"],r["new_rival_only"]] for r in rows])


def margins_panel(obj):
    groups = defaultdict(list)
    for row in obj["rows"]:
        groups[row["origin"],row["after"]].append(row)
    for (i,k), rows in sorted(groups.items()):
        valid = [r for r in rows if r["covered"]]
        require(len(rows) == 4 and len(valid) > 0, "Missing margin group")
        out = dict(task=rows[0]["task"],origin=i,after=k,
                   **{key:sum(r[key] for r in rows) for key in
                      ("selected","eos","lost","lost_eos","covered","answers_down","changed_competitor")})
        for key in ("reference","predicted","depth","shared","fixed_delta","actual_delta"):
            out[key] = fmean(r[key] for r in valid)
        out["linearization"] = out["predicted"]-out["fixed_delta"]
        out["competitor"] = out["fixed_delta"]-out["actual_delta"]
        yield out


def readout_tables(raw, frames, trajectory):
    k = raw["stage"]
    seq = raw["sizes"]
    rows = raw["rows"]
    require(1 <= k <= len(trajectory) and raw["key"] == trajectory[k-1]["weights"] and
            [r["sha"] for r in seq] == [r["weights"] for r in trajectory[:k]],
            "Different adapter for the coefficient intervention")
    ref = [f for f in frames if f["method"] == "ours" and f["k"] == k]
    for cell, r in zip(ref,rows,strict=True):
        require(cell["task"] == r["task"] and cell["model"] == raw["key"]
                and cell["rows"] == r["count"] and cell["projection"] == raw["projection"]["repeat"]
                and abs(cell["score"]-r["deployed"]) < 1e-8, "Wrong deployed frame")
    means = {u:fmean(r[u] for r in rows) for u in
             ("deployed","repeat","zero","deployed_minus_zero","repeat_minus_zero")}
    counts = {u:sum(r[u] for r in rows) for u in
              ("count","repeat_changed_tokens","repeat_changed_score","zero_changed_tokens","zero_changed_score")}
    return [dict(stage=k,**r) for r in rows], dict(stage=k,relative_pct=100*seq[-1]["relative"],**means,**counts)


def viewer_row(title, names, totals, tasks, cells, margins, training, paired):
    """Include sufficient statistics for a local viewer, excluding all prompt data."""
    scores = {(c["k"],c["j"]): c["score"] for c in cells if c["method"] == "ours"}
    axis = range(1,len(names)+1)
    out = dict(title=title, names=names, totals=totals, tasks=tasks, margins=margins,
               paired=paired, stages=training,
               matrix=[[scores[i,j] for j in axis] for i in axis])
    for j, values in enumerate(tasks["ours"]):
        require(abs(values["A"]-out["matrix"][j][j]) < 1e-7 and
                abs(values["P"]-out["matrix"][-1][j]) < 1e-7, "Viewer misaligned")
    return out


def write_viewer(output, rows):
    text = Path(__file__).with_name("trajectory-view.html").read_text(encoding="utf-8")
    placeholder = "%%TRAJECTORY_DATA%%"
    require(text.count(placeholder) == 1, "Missing viewer data slot")
    data = json.dumps(rows, allow_nan=False, ensure_ascii=False, separators=(",",":")).replace("<", r"\u003c")
    (output/"trajectories.html").write_text(text.replace(placeholder,data),encoding="utf-8")


def paper_section(previous, text):
    opening,closing = "<!-- correction-results -->","<!-- /correction-results -->"
    require(previous.count(opening)==previous.count(closing)==1 and
            previous.index(opening)<previous.index(closing), "Missing or duplicated paper markers")
    return previous.partition(opening)[0]+opening+"\n"+text.rstrip()+"\n"+closing+previous.partition(closing)[2]


def run(records=RECORDS, output=None, paper=None):
    output = output or records.parent
    output.mkdir(exist_ok=True,parents=True)
    datasets = defaultdict(list)
    viewer = []
    overview = ["# 历史冲突下的分轮校正 · 开发集结果", "",
                "[逐任务交互图](trajectories.html) · [论文 §4.16](../../../paper.md#416-历史冲突下的分轮校正) · [方法与复现](../README.md) · [数值归档](records) · [旧版原生解码曲线](../../long_training_retention/report/overview.md)", "",
                "交互图下载后可直接用浏览器打开。点击任务行可查看每一阶段的分数，并对照退出该任务时保留的历史统计。", "",
                "固定种子 101。每个预算独立完成 TRACE 8 项或 CRG 10 项训练。1k 为 1,000 次样本暴露，重复出现也计数。以下各列按同一预算、同一底座和相同 vLLM 设置比较。跨引擎复测在分组页另列。", "",
                "## 刚学完的分数 A、最终分 P 和旧任务净遗忘", "",
                "顺序训练列与论文 §4.16 同序。A 和 P 取全部任务的均值，净遗忘取旧任务的 A − P 均值。Mixed 只列 P。点击组名查看该预算的完整训练阶段 × 评测任务矩阵、逐题变化和历史间隔检查。", ""]
    scores_header = ["底座、基准与预算",*(DISPLAY[m]+" A / P / 旧项 F" for m in SERIAL),"Mixed P"]
    main, retention, comparisons, effects, repeats = [], [], [], [], []
    results, calibration, decoders, matrices, serial, labels = [], [], [], [], [], []
    sources = [x for x in records.iterdir() if x.is_dir() and (x/"vllm.json.gz").exists()]
    require(sources, "No complete vLLM trajectory found")
    sources.sort(key=lambda p: (list(MODELS).index(p.name.rsplit("-",1)[0]),
                                int(p.name.rsplit("-",1)[1][:-1])))
    for path in sources:
        ev, tr = read_gz(path/"vllm.json.gz"), read_gz(path/"training.json.gz")
        tag,n,names = ev["tag"],ev["n"],ev["names"]
        cfg = tr["configuration"]
        size = len(names)
        require(cfg["tag"] == tag and cfg["budget"] == n and cfg["method"] == "ours"
                and ev["engine"] == "vllm" and size == (8 if tag.endswith("trace") else 10)
                and path.name == f"{tag}-{n//1000}k" and names == [s["task"] for s in tr["trajectory"]],
                "Inconsistent training and evaluation files")
        for r in ev["entries"]:
            if r["method"] == "ours":
                require(r["model"] == tr["trajectory"][r["k"]-1]["weights"], "Wrong trained model")
        panel = aggregate(ev,coverage(size,ALL))
        matrix_rows = list(operation_rows(panel,names,"vllm"))
        totals, tasks = summarize(panel,names,SERIAL)
        transitions, endpoints = influence(panel,names,SERIAL)
        training = list(trajectory_rows(tr))
        paired = {}
        paths = [dict(position=j, task=name, **diagnostic(panel,"ours",j,size))
                 for j,name in enumerate(names[:-1],1) if task_metric(name) == "accuracy"]
        meta = dict(tag=tag,budget=n)
        if (path/"cloud.json.gz").exists():
            receipt = read_gz(path/"cloud.json.gz")
            require(receipt["signature"]==tr["signature"] and receipt["name"]=="ours-"+path.name
                    and receipt["state"]=="FINISHED","Unverified tracking receipt")
            datasets["swanlab"].append(dict(meta,**receipt))
        if "execution" in tr:
            execution = tr["execution"]
            require(execution==ordered_evidence(tr["steps"],execution["source"]),"Wrong execution log")
            for interval in execution["runs"]:
                checks = [g for g in execution["checks"] if interval["start"]<=g<=interval["end"]]
                datasets["replicas"].append(dict(meta,**interval,source=execution["source"],
                                                 checks=" ".join(map(str,checks))))
        cells = cell_rows(meta,ev["entries"])
        datasets["cells"] += cells
        datasets["transitions"] += [dict(meta,**r) for r in transitions]
        datasets["endpoint-loss"] += [dict(meta,**r) for r in endpoints]
        datasets["training"] += [dict(meta,**r) for r in training]
        length, stages = step_usage(tr)
        datasets["step-usage"].append(dict(meta,**length))
        datasets["step-lengths"] += [dict(meta,**r) for r in stages]
        datasets["paths"] += [dict(meta,**r) for r in paths]
        for m in [*SERIAL,"mixed"]:
            datasets["budgets"].append(dict(meta,method=m,**totals[m]))
            datasets["tasks"] += [dict(meta,method=m,**r) for r in tasks[m]]
        for m in SERIAL[1:]:
            result, per_task = pairs(panel,names,m)
            paired[m] = result
            datasets["pairs"].append(dict(meta,ref=m,**result))
            datasets["pair-tasks"] += [dict(meta,ref=m,**r) for r in per_task]
        margins, alternate, probes = [], [], []
        if (path/"margins.json.gz").exists():
            raw = read_gz(path/"margins.json.gz")
            require(raw["signature"] == tr["signature"] and len(raw["rows"]) == 4*(2*size-3),
                    "Incomplete margin probes")
            margins = list(margins_panel(raw))
            datasets["margin-groups"] += [dict(meta,**r) for r in raw["rows"]]
            datasets["margins"] += [dict(meta,**r) for r in margins]
            datasets["constraint-signs"] += [dict(meta,**r) for r in margin_signs(raw["rows"],size)]
        if (path/"native.json.gz").exists():
            native = read_gz(path/"native.json.gz")
            methods = sorted({f["method"] for f in native["entries"]})
            extra = native.get("probes",[])
            require(all(1<=j<k<size for k,j in extra) and len(set(map(tuple,extra)))==len(extra),
                    "Invalid supplemental observations")
            keys = {("ours",k,j) for k,j in extra}
            npanel = aggregate(native,coverage(size,methods,native=True)|keys)
            matrix_rows.extend(operation_rows(npanel,names,"native"))
            comparisons_native = []
            for c in compare_engines(ev,native):
                target = probes if (c["method"],c["stage"],c["position"]) in keys else comparisons_native
                target.append(c)
            if probes:
                datasets["probes"] += [dict(meta,**r) for r in probes]
            datasets["decoders"] += [dict(meta,**r) for r in comparisons_native]
            for m in methods:
                group = [r for r in comparisons_native if r["method"] == m]
                p = fmean(r["native"] for r in group if r["stage"] == size)
                a = fmean(r["native"] for r in group if r["stage"] == r["position"])
                measures = dict(method=m, A=a, P=p, F=a-p, gap=totals[m]["P"]-p,
                                **{k:sum(r[k] for r in group) for k in ("count","changed_tokens","changed_score")})
                alternate.append(measures)
                datasets["native"].append(dict(meta,**measures))
        title = MODELS[tag]+" "+str(n//1000)+"k"
        viewer.append(viewer_row(title,names,totals,tasks,cells,margins,training,paired))
        page = displays(title, totals, tasks, panel, names, paired, paths, training, margins, alternate,
                        transitions, endpoints)
        if tag.endswith("-trace"):
            grouped,breakdown = choice_diagnostics(panel,names,totals,meta,datasets,title)
            labels.extend(grouped)
            page += "\n"+breakdown
        if matrix_rows:
            datasets["matrix-operations"] += [dict(meta,**r) for r in matrix_rows]
            description,details = matrix_table(matrix_rows,size,title)
            matrices.extend(description)
            page += "\n"+details
        if probes:
            page += "\n"+"\n".join(["### 中间阶段的事后复测", "",
                "看到相邻阶段的分差后，用相同权重、题目和提示另做原生解码。下面的观测单列，不进入上表的即时或终点统计。", "",
                *table(["训练阶段","评测任务","题数","vLLM","原生","逐题分数不同"],
                       [[c["stage"],c["task"],c["count"],fmt(c["vllm"]),fmt(c["native"]),c["changed_score"]]
                        for c in probes]),"[逐格数据](probes.csv)",""])
        lines = []
        for file in sorted(path.glob("readout-*.json.gz"),key=lambda f:int(f.name.split("-")[1].split(".")[0])):
            record = read_gz(file)
            require(record["tag"] == tag and record["n"] == n, "Intervention on a different trajectory")
            detail, row = readout_tables(record,cells,tr["trajectory"])
            datasets["readout-tasks"] += [dict(meta,**r) for r in detail]
            datasets["readout"].append(dict(meta,**row))
            lines.append([row["stage"],fmt(row["relative_pct"],3),fmt(row["deployed"]),fmt(row["repeat"]),
                          fmt(row["zero"]),fmt(row["repeat_minus_zero"]),row["repeat_changed_score"],
                          row["zero_changed_score"],row["count"]])
        if lines:
            page += "\n"+"\n".join(["## 只在推理时关闭轮次系数", "",
                "在同一训练阶段冻结共享因子。在新进程中先按原队列复测，再将轮次系数设为零。相对幅度为各轮校正增量相对共享增量的合并 Frobenius 范数比，按合入 BF16 前计算。得分覆盖全部任务，含未训练任务。重复改分比较原结果与复测，置零改分比较复测和置零。该干预保留了校正对训练轨迹的影响。", "",
                *table(["阶段","相对幅度 %","原结果","复测","置零","复测 − 置零","重复改分","置零改分","题数"],lines),
                "[逐任务干预](readout-tasks.csv) · [汇总](readout.csv)",""])
        if (path/"formats.json.gz").exists():
            detail,alt = regrade_readout(read_gz(path/"readout-8.json.gz"),read_gz(path/"formats.json.gz"))
            datasets["format-intervention"] += [dict(meta,**r) for r in detail]
            datasets["format-means"].append(dict(meta,**alt))
            page += "\n"+"\n".join(["### 分轮系数与输出格式","",
                "以下为上表的同一批重放和置零回答，列出原评分与四项检查下答对的题数。末列为两种回答在检查后判分不同的题数。"
                "两项标签题仅检查首个 token，两项数值题仅去除首尾空白。","",
                *table(["任务","题数","复测对","置零对","复测检查后对","置零检查后对","检查后改分"],
                       [[r[k] for k in ("task","count","repeat","zero","adjusted_repeat","adjusted_zero","changed_adjusted")]
                        for r in detail]),
                f'八任务等权。复测减置零按原评分为 {alt["delta"]:+.3f} 分，'
                f'四项检查后为 {alt["adjusted_delta"]:+.3f} 分。',""])
        if (path/"serial.json.gz").exists():
            brief,detail = serial_comparison(ev,tr,read_gz(path/"serial.json.gz"),datasets,title)
            serial.append(brief)
            page += "\n"+detail
        (output/(path.name+".md")).write_text(page,encoding="utf-8")
        label = f"[{title}]({path.name}.md)"
        scores = [" / ".join(fmt(totals[m][k]) for k in ("A","P","F_old")) for m in SERIAL]
        scores.append(fmt(totals["mixed"]["P"]))
        main.append([label,*scores])
        retention.append([label,*[fmt(totals[m]["F_old"]) for m in SERIAL],
                          *[fmt(totals[m]["loss_old"])+" / "+fmt(totals[m]["gain_old"]) for m in SERIAL]])
        for ref,res in paired.items():
            comparisons.append([label,DISPLAY[ref],*(f'{res[k]:+.2f}' for k in
                               ("U","learning","A","F_old","P"))])
        count = sum(x["steps"] for x in training[1:])
        active = sum(x["active"] for x in training)
        fresh, first, repeat, later = [sum(x[key] for x in training[1:]) for key in
                                       ("fresh","fresh_active","repeat","repeat_active")]
        require(fresh+repeat == count and first+later == active, "Conflict counts do not close")
        repeats.append([label,f"{first:,} / {fresh:,}",fmt(100*first/fresh),
                        f"{later:,} / {repeat:,}" if repeat else "—",
                        fmt(100*later/repeat if repeat else None)])
        gap = sum(x["extra"] for x in training)
        denom = sum(x["shared"] for x in training)
        end = [r for r in margins if r["after"] == size]
        ref = f"[{title}](experiments/loop_correction/report/{path.name}.md)"
        results.append([ref,*scores])
        calibration.append([title,fmt(first*100/fresh),fmt(later*100/repeat if repeat else None),
                            fmt(gap*100/denom if denom else None,4),
                            *[fmt(fmean(r[k] for r in end) if end else None,3)
                              for k in ("predicted","fixed_delta","actual_delta")],
                            f'{sum(r["actual_delta"]<0 for r in end)} / {size-1}' if end else "—"])
        terminal = [r for r in datasets.get("readout",[]) if r["tag"]==tag and r["budget"]==n and r["stage"]==size]
        native = [g for g in alternate if g["method"]=="ours"]
        if native or terminal:
            g = native[0] if native else {}
            h = terminal[0] if terminal else {}
            decoders.append([title,fmt(g.get("A")),fmt(g.get("P")),fmt(totals["ours"]["P"]),
                             fmt(h.get("repeat")),fmt(h.get("zero")),fmt(h.get("repeat_minus_zero"),3)])
        effects.append([label,f"{active:,} / {count:,}",fmt(active*100/count),
                        fmt(gap*100/denom if denom else None,4),fmt(training[-1]["c_rms"],5),
                        *[fmt(fmean(r[f] for r in end) if end else None,3)
                          for f in ("predicted","fixed_delta","actual_delta")]])
        print(title,"P",*(fmt(totals[m]["P"]) for m in [*SERIAL,"mixed"]))
    overview += table(scores_header,main)
    scales, contributions = scale_differences(datasets["tasks"],datasets["cells"])
    if scales:
        datasets["scale-deltas"],datasets["scale-tasks"] = scales,contributions
        overview += ["## 增加样本暴露量后的分差","",
                     "固定同一底座、任务顺序、开发题和解码设置，以各方法的 64k 为参照。每个预算独立训练。"
                     "ΔP = ΔA + 保留项，其中保留项等于旧任务净遗忘增量的相反数乘以旧任务占比。"
                     "末列为该方法相对同预算 Mixed 的差距变化，正数表示相对分差上升。"
                     "各项对 ΔP 的贡献见[逐任务分解](scale-tasks.csv)。",""]
        overview += table(["任务流","方法","预算","ΔA","旧项 ΔF","保留项","ΔP","ΔMixed","Δ(P − Mixed)"],
                          [[MODELS[r["tag"]],DISPLAY[r["method"]],str(r["budget"]//1000)+"k",
                            *[f'{r[k]:+.2f}' for k in ("delta_A","delta_F_old","retention_contribution",
                                                       "delta_P","delta_M","delta_gap")]] for r in scales])
    overview += ["## 旧任务净遗忘和双向变化", "",
                 "净遗忘 F = A − P，正数表示下降，负数表示净提升。各任务按题均分，任务间再作等权平均。末项不参与本表。失分与得分列分别表示所有题中下降与上升部分的均值，二者之差为 F。", ""]
    overview += table(["组别",*(DISPLAY[m]+" F" for m in SERIAL),
                       *(DISPLAY[m]+" 失分 / 得分" for m in SERIAL)],retention)
    overview += ["## 进入任务前、当前学习和后续变化", "",
                 "以下均为分轮校正减去同一行的对照。U 是当前任务开训前的分数，A − U 是该任务本段变化。两者之和等于 A。ΔP 等于 ΔA 减去旧项 ΔF 乘以旧项数占比。", ""]
    overview += table(["组别","对照","ΔU","Δ(A − U)","ΔA","旧项 ΔF","ΔP"],comparisons)
    if serial:
        overview += ["## 普通顺序 LoRA 的同预算复测",""] + serial_table(serial)
    overview += ["## 校正使用量与标定间隔", "",
                 "更新次数不含没有历史的首段。局部增量按触发步累计一阶收益计算。终点间隔取每个旧任务的有效标定组平均，再对旧任务等权。正值表示所选历史位置相对刚学完时的平均间隔增加。位置选择和标定过程只用训练片。", ""]
    overview += table(["组别","触发 / 有历史步数","触发 %","局部增量 %","系数 RMS","预测","固定竞争者","当前竞争者"],effects)
    overview += ["### 按样本是否重复统计触发", "",
                 "只计有历史的阶段。依照原始训练行号，按有效批区分至少有一条初次出现的样本，或整批样本都在之前的更新中出现过。每列分别列出触发步数、总步数和比例。", ""]
    overview += table(["组别","有新样本","触发 %","全为重复","触发 %"],repeats)
    overview += ["### 按步长统计校正触发","",
                 "事后检查。排除首段，按训练度量下实际写入的步长加权。前三列的分母为步长之和。第四列仅在全为重复的更新中计算触发比例。末列把轮次系数部分的步长平方和除以全部步长平方和。各列单位为 %。未触发的更新仍沿用既有系数。该统计不度量输出变化或遗忘的因果贡献。",""]
    overview += table(["组别","触发","全为重复","重复且未触发","重复中触发","系数平方占比"],
                      [[MODELS[r["tag"]]+" "+str(r["budget"]//1000)+"k",
                        *[fmt(r[k]) for k in ("active_pct","repeat_pct","repeat_inactive_pct",
                                             "active_within_repeat_pct")],fmt(r["depth_squared_pct"],4)]
                       for r in datasets["step-usage"]])
    if datasets.get("constraint-signs"):
        overview += ["### 逐行核对预测与实测方向", ""] + constraint_table(datasets["constraint-signs"])
    if labels:
        overview += ["## TRACE 的标签选择与停止位置",""] + choice_overview(labels)
    if datasets.get("format-means"):
        overview += format_means(datasets["format-means"])
    if matrices:
        overview += ["## CRG 中需要改变输入矩阵的题", "",
                     "事后分组，按原判分器先排除原样输出即可答对的题。数值为这个固定子集上刚学完 → 终点的正确题数。Mixed 只测终点，最后一列另给原生解码器下的分轮校正。", ""]
        overview += table(["组别","任务","题数","分轮校正","InfLoRA","多深度 Fisher","Mixed","原生分轮校正"],matrices)
    if datasets.get("swanlab"):
        overview += ["## 训练日志", "",
                     "SwanLab 私有项目 loora。每条记录按训练签名、步号、指标名与标量值回读核验。", ""]
        overview += table(["组别","状态","步号数","指标序列","已核验标量"],
                          [[f'[{r["name"]}]({r["url"]})',r["state"],r["records"],r["metrics"],r["scalars"]]
                           for r in datasets["swanlab"]])
    if datasets.get("replicas"):
        overview += ["## 微批并行复核", "",
                     "下列区间使用第二张卡计算后半部分微批，主卡逐个合入。列出的抽查步在同一权重下另做一次单卡重算，检查有效批 CE 和全部梯度的位表示。其余步骤沿用同一执行程序。", ""]
        overview += table(["任务流","预算","首步","末步","第二张卡微批数","抽查步"],
                          [[r[k] for k in ("tag","budget","start","end","micro","checks")]
                           for r in datasets["replicas"]])
    overview += ["## 统计范围", "",
                 "- 同题误差使用任务内规范化提示文本分组，成组重采样 4,000 次，每次保留组内所有重复行，方法和阶段使用相同索引。区间为逐个比较的 2.5% 和 97.5% 分位数，不覆盖随机种子、任务顺序或其他数据集的变化。",
                 "- TRACE 的 MeetingBank、Py150、20Minuten 使用连续指标，其他五项和 CRG 用二值计分。额外列出 TRACE 空白字符敏感性、长度上限命中率和同一提示等权的分数。正式成绩使用原始文本。", "",
                 "## 数据文件", "",
                 " · ".join(f"[{f}.csv]({f}.csv)" for f in datasets),""]
    for name,rows in datasets.items():
        save_csv(output/(name+".csv"),rows)
    write_viewer(output,viewer)
    (output/"README.md").write_text("\n".join(overview),encoding="utf-8")
    if paper:
        lines = ["**即时分、终点分与旧任务净遗忘。** 每个顺序训练单元格依次给出 $A$、$P$ 和旧任务上的 $A_i-P_i$，单位为百分点。末项计入前两列均值。预算按监督样本的暴露次数计，重复样本计入总量。链接对应各组完整的分轮校正训练阶段 × 评测任务矩阵。", ""]
        lines += table(scores_header,results)
        if serial:
            lines += ["**普通顺序 LoRA 的同预算复测。**",""] + serial_table(serial)
        lines += ["**历史约束的触发与间隔复测。** 排除首段。有效批中有此前没出现过的训练行时记入“有新样本”，否则记入“全为重复”。前两列分别计算这两类更新的触发比例。局部增量为触发步骤中分轮解相对共享解的一阶目标收益增幅，分子分母分别求和。后三个间隔列按旧任务等权，使用训练标定位置上的目标 logit 减竞争者 logit，取终点相对退出任务时的变化。固定竞争者沿用退出时的次选，当前竞争者在终点重新取最强非目标。末列统计实际间隔下降的旧任务数。", ""]
        lines += table(["组别","有新样本 %","全为重复 %","局部增量 %","线性预测","固定竞争者","当前竞争者","下降 / 旧任务"],calibration)
        if datasets.get("constraint-signs"):
            lines += ["**历史约束的逐行复核。**", ""] + constraint_table(datasets["constraint-signs"])
        if decoders:
            lines += ["**解码器复测与轮次系数干预。** 原生解码和 vLLM 使用同一套已合并的 Q/V 投影及相同提示。另在独立 vLLM 进程中固定训练终点的共享因子，先原样复测，再将全部轮次系数置零。两次生成的差值只度量推理时系数的直接作用，保留先前训练中共享因子已发生的变化。", ""]
            lines += table(["组别","原生 A","原生 P","vLLM P","原样复测","置零","复测 − 置零"],decoders)
        if labels:
            lines += ["**TRACE 标签题的事后诊断。**",""] + choice_overview(labels)
        if datasets.get("format-means"):
            lines += format_means(datasets["format-means"])
        if matrices:
            lines += ["**CRG 矩阵题的事后分组。** 观察到 Ouro 64k 的阶段分差后，对两个矩阵任务统一按输入输出关系分组。用每道题的输入矩阵作为回答，保留原判分器判错的题。表内为该固定子集上刚学完与终点的答对题数。Mixed 只列终点。末列另列原生解码复测。", ""]
            lines += table(["组别","任务","题数","分轮校正","InfLoRA","多深度 Fisher","Mixed","原生分轮校正"],matrices)
        paper.write_text(paper_section(paper.read_text(encoding="utf-8"),"\n".join(lines)),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paper", type=Path, help="Update the marked table section in the main writing entry")
    run(**vars(parser.parse_args()))
