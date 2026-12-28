"""Summarize the sealed measures, including task-specific counts, contrasts and offline costs."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import math
from pathlib import Path
import statistics

from . import evidence,generate,tail,transitions,within
from .estimate import divide
from .measure import REPORT,save,SUBSETS

LABELS={"lora-adam":"LoRA","lora-penalty":"LoRA + 历史响应",
        "inflora-adam":"InfLoRA","inflora-penalty":"InfLoRA + 历史响应"}
SPLITS={"dev":"开发集","train":"训练池"}
TASKS=("进制转换","二进制交替","二进制矩阵","凯撒移位","算式填字","同构字符串","水壶",
       "矩阵旋转","字符串操作")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def select(table,**filters):
    return [r for r in table if all(str(r[k])==str(v) for k,v in filters.items())]


def one(table,**filters):
    match=select(table,**filters)
    if len(match)!=1:
        raise ValueError(f"Expected exactly one row {filters}")
    return match[0]


def counts(table,names):
    return {name:sum(int(r[name]) for r in table) for name in names.split()}


def average_fraction(table,x,n):
    a=[float(r[x])/float(r[n]) for r in table if float(r[n])>0]
    return statistics.fmean(a) if a else None


def contrast(group):
    """For a fixed endpoint (one observation per task), report pooled and task-balanced means."""
    ans=counts(group,"n hidden reverse hidden_any reverse_any")
    for f in ("d_on","d_no","interaction","d_nn","abs_d_on","abs_d_no","abs_interaction","abs_d_nn"):
        ans[f]=divide(sum(float(r[f])*int(r["n"]) for r in group if int(r["n"])),ans["n"])
        values=[float(r[f]) for r in group if int(r["n"])]
        ans["macro_"+f]=statistics.fmean(values) if values else None
    return ans


def cost(arm,probe,cal):
    replay=cal["replay"]
    extra=cal["audit"]
    gen=probe["train"]
    check=evidence.check
    check(len(gen["cells"])==54 and sum(c["n"] for c in gen["cells"])==86400 and
          sum(p["calls_checked"] for p in probe["records"])==180,"Incomplete intervention or decoding")
    evidence.validate_audit(cal["panels"],extra["results"])
    out=dict(arm=arm,total_seconds=sum(r["elapsed"] for r in (gen,probe,replay,cal,extra)),
             generation_seconds=gen["elapsed"],probe_seconds=probe["elapsed"],
             replay_seconds=replay["elapsed"],step_seconds=replay["step_seconds"],
             gradient_check_seconds=extra["elapsed"],control_vjp=len(extra["results"]),
             control_questions=sum(r["questions"] for r in extra["results"]),
             control_max_relative=max((r["relative"] for r in extra["results"]),default=None),
             calibration_run_seconds=cal["elapsed"])
    for split,n in evidence.SPLITS.items():
        panels=select(cal["panels"],split=split)
        check(sorted(p["i"] for p in panels)==list(range(1,10)) and all(
              p["rows"]==n and 0<=p["backward"]<=p["batches"] and
              p["extra_dev_vjp"]==(p["backward"] if split=="dev" else 0) for p in panels),
              "Unexpected VJP count")
        for name in ("rows","selected","batches","backward","extra_dev_vjp","elapsed",
                     "forward_seconds","vjp_seconds","statistics_and_oracle_seconds",
                     "compression_seconds","evaluation_seconds","audit_seconds"):
            out[split+"_"+name]=sum(p[name] for p in panels)
        out[split+"_peak_bytes"]=max(p["peak"] for p in panels)
        out[split+"_probe_storage_bytes"]=max(p["with_probes"]-p["baseline"] for p in panels)
        out[split+"_peak_over_probes_bytes"]=max(p["extraction_peak"]-p["with_probes"] for p in panels)
    return out


def switch_cost(record,switches):
    """Add the separate, retrospective 16-configuration measurement."""
    steps=switches["steps"]
    evidence.check(record["arm"]==switches["arm"] and [s["i"] for s in steps]==list(range(1,10))
                   and all(16*s["rows"]==s["examples"] and 16*s["batches"]==s["full_forwards"]
                           and 4*s["pairs"]==s["control_scores"] for s in steps),
                   "Wrong source or count for the equal-call experiment")
    totals=counts(steps,"pairs control_scores batches rows full_forwards examples")
    return dict(record,**{"switch_"+k:v for k,v in totals.items()},
                switch_seconds=switches["elapsed"],switch_peak_bytes=switches["peak"],
                with_switches_seconds=record["total_seconds"]+switches["elapsed"])


def benefit(group):
    """Count extra threshold events when using the paired maximum instead of full only."""
    sizes=dict(both=0,full_only=0,last_only=0,joint_only=0,neither=0)
    deltas=[]
    for r in group:
        a,b,c,pa,pc=[float(r["actual_"+s]) for s in
                     ("full_tail","last_tail","tail","full_unsafe","unsafe")]
        evidence.check(c+1.e-10>=max(a,b) and 0<=pa<=pc+1.e-12 and pc<=1+1.e-12,
                       "Joint risk below its full or last-call component")
        f,l,j=[v-1>1.e-12 for v in (a,b,c)]
        evidence.check(j or not (f or l),"Tail threshold inconsistent")
        key=("both" if f and l else "full_only" if f else "last_only" if l else
             "joint_only" if j else "neither")
        sizes[key]+=1
        deltas.append(pc-pa)
    return dict(n=len(group),**sizes,additional=sizes["joint_only"]+sizes["last_only"],
                delta_unsafe=statistics.fmean(deltas))


def activation_groups(risks):
    groups=defaultdict(list)
    for r in risks:
        if r["scope"] not in ("task","history"):
            continue
        key=(r["arm"],r["split"],r["scope"])
        groups[(*key,"all")].append(r)
        if int(r["k"])==int(r["i"])+1:
            groups[(*key,"next")].append(r)
        if int(r["k"])==10:
            groups[(*key,"final")].append(r)
    return [dict(arm=a,split=s,scope=k,level=l,**benefit(g)) for (a,s,k,l),g in groups.items()]


def decompose(predictions,metrics,fits,model="on"):
    """Secondary breakdown. Freeze all forecasts, no new parameters or exclusions."""
    table={(r["arm"],r["split"],r["k"],r["fold"]):r for r in fits}
    values=defaultdict(list)
    for r in predictions:
        if r["status"]!="ok":
            continue
        fit=table[r["arm"],r["split"],r["k"],r["fold"]]
        evidence.check(fit["status"]=="ok" and int(fit["train_max_k"])<int(r["k"]),
                       "Bad prediction history")
        p=float(fit["train_events"])/int(fit["train_n"])
        y=int(r["y"])
        s=(y,-math.log(p if y else 1-p),float(r["ll_base"])-float(r["ll_"+model]))
        for i,k in (("",""),(r["i"],""),("",r["k"])):
            values[r["arm"],r["split"],i,k].append(s)
    out=[]
    for m in metrics:
        if m["subset"]!="all" or m["level"]=="cell":
            continue
        row={k:m[k] for k in ("arm","split","level","i","k","status","scored_n","scored_events")}
        points=values[m["arm"],m["split"],m["i"],m["k"]]
        n=len(points)
        evidence.check(int(m["scored_n"])==n and int(m["scored_events"])==sum(y for y,_,_ in points),
                       "Mismatched scored risk set")
        row.update(ll_prior=None,dll_event=None,dll_survivor=None)
        if m["status"]=="ok":
            row.update(ll_prior=statistics.fmean(s for _,s,_ in points),
                       dll_event=math.fsum(d for y,_,d in points if y)/n,
                       dll_survivor=math.fsum(d for y,_,d in points if not y)/n)
            evidence.check(abs(row["dll_event"]+row["dll_survivor"]-float(m["dll_"+model]))<1.e-10,
                           "Prediction gain decomposition did not close")
        out.append(row)
    return out


def omit_stage(predictions,model="on"):
    """Exploratory influence analysis. Omit each scored transition from evaluation only."""
    by=defaultdict(list)
    for r in predictions:
        if r["status"]=="ok":
            by[r["arm"],r["split"]].append((r["group"],int(r["k"]),int(r["y"]),
                                             float(r["ll_base"])-float(r["ll_"+model])))
    out=[]
    for (arm,split),data in by.items():
        for k in sorted({t for _,t,_,_ in data}):
            keep=[p for p in data if p[1]!=k]
            a,b=[len({g for g,_,y,_ in keep if y==j}) for j in (1,0)]
            out.append(dict(arm=arm,split=split,omit_k=k,scored_n=len(keep),
                       scored_events=sum(y for _,_,y,_ in keep),positive_groups=a,negative_groups=b,
                       **{"dll_"+model:statistics.fmean(d for _,_,_,d in keep) if min(a,b)>=5 else None}))
    return out


def arrival(predictions):
    """Keep the rolling predictions. Split on whether k is the first possible origin for i."""
    by=defaultdict(list)
    for r in predictions:
        if r["status"]=="ok":
            window="first" if int(r["k"])==int(r["i"])+1 else "later"
            by[r["arm"],r["split"],window].append(r)
    result=[]
    methods=("base","on","no","both","flex","flex_on")
    for (arm,split,window),group in sorted(by.items()):
        a,b=[len({r["group"] for r in group if int(r["y"])==j}) for j in (1,0)]
        ok=min(a,b)>=5
        ll={m:statistics.fmean(float(r["ll_"+m]) for r in group) if ok else None for m in methods}
        gains={"dll_"+m:ll["flex" if m=="flex_on" else "base"]-ll[m] if ok else None
               for m in ("on","no","both","flex_on")}
        result.append(dict(arm=arm,split=split,window=window,scored_n=len(group),
                           scored_events=sum(int(r["y"]) for r in group),positive_groups=a,
                           negative_groups=b,ll_base=ll["base"],ll_on=ll["on"],**gains))
    return result


def aggregate(t,arm,split,when):
    key=dict(arm=arm,split=split,when=when)
    part=dict(arm=arm,split=split)
    c=select(t["coverage"],**key)
    m=select(t["matched"],**key)
    a=select(t["anchors"],**part)
    op=select(t["opportunities"],**part)
    b=select(t["backend"],**part)
    evidence.check(all(len(g)==9 for g in (c,m,a,op)) and len(b)==54,"Incomplete observation tables")
    out=dict(**key,**counts(c," ".join(k for k in c[0] if k not in {*key,"i","task"})))
    for field in ("covered","at_repair","at_pick","return_c","pick_return_c"):
        out["macro_"+field]=average_fraction(c,field,"lost")
    out["tasks_with_loss"]=sum(int(r["lost"])>0 for r in c)
    out["match_mass"]=sum(int(r["mass"]) for r in m)
    for field in ("repair","stable","repair_word","stable_word"):
        out["rate_"+field]=divide(sum(float(r[field+"_hits"]) for r in m),out["match_mass"])
    out.update(counts(a,"questions repairs tokens stable chosen selected_emitted tie3 tie4 chosen_eos tiny"))
    out.update({"risk_"+k:v for k,v in counts(op,"candidates events at_pick at_pick_events reached reached_events").items()})
    out.update({"backend_"+k:v for k,v in counts(b,"n unambiguous truncated disagree accepted_other rejected_exact").items()})
    return out


def combined_restorations(group):
    names="lost at natural observable unambiguous comparable"
    s=counts(group,names+" prefix_only last_only each_alone neither tie_on tie_no prefix_restores last_restores")
    funnel=[s[k] for k in names.split()]
    evidence.check(len(group)==9 and funnel==sorted(funnel,reverse=True)
                   and s["prefix_restores"]==s["prefix_only"]+s["each_alone"]
                   and s["last_restores"]==s["last_only"]+s["each_alone"]
                   and s["comparable"]==sum(s[k] for k in ("prefix_only","last_only","each_alone","neither")),
                   "Restoration categories overlap or omit errors")
    return s


def task_page(t,arms,split):
    pages=[f"# 旧任务逐项核对　{SPLITS[split]}", "",
           "[汇总与定义](README.md) · [全量覆盖](observed/coverage.csv) · [匹配](observed/matched.csv) · "
           "[预测](forecast/metrics.csv) · [一阶近似](approximation/changes.csv)","",
           "退出和终点均按 vLLM 自由生成的整题判分。首失答计入之后又答对的题。终点失答只比较退出与第十阶段。"
           "“原位置”表示失答时与参考答案首次偏离恰好落在原纠错位置。“原错词”还要求真实输出第三轮首选。"
           "前两项覆盖所有候选，后两项只用退出时抽中的一个。第十项之后没有旧题转移。",""]
    for arm in arms:
        sel=dict(arm=arm,split=split)
        pages += [f"## {LABELS[arm]}","",f"每格为通过数，每个旧任务 {evidence.SPLITS[split]:,} 题。"
                  "行表示刚完成的训练阶段，列表示旧任务。尚未训练的格不计入本次诊断。","",
                  "| 阶段 | "+" | ".join(TASKS)+" |","|---|"+"---:|"*9]
        for k in range(1,11):
            row=[one(t["retention"],**sel,i=i,k=k)["correct"] if i<=k else "—" for i in range(1,10)]
            pages.append(f"| {k} | "+" | ".join(row)+" |")
        pages += ["","[逐阶段得失、首次失答与恢复](observed/retention.csv)","",
                 "| 旧任务 | 抽中题 | 退出答对 | 首失答 | 终点失答 | 有候选 | 原位置 | 原错词 | 抽中位置 | 抽中且原错词 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for i,title in enumerate(TASKS,1):
            z=dict(**sel,i=i)
            a=one(t["anchors"],**z)
            f=one(t["coverage"],**z,when="first")
            x=one(t["coverage"],**z,when="final")
            pages.append(f'| {i} {title} | {a["chosen"]} | {x["learned"]} | {f["lost"]} | {x["lost"]} | '
                         f'{x["covered"]} | {x["at_repair"]} | {x["return_c"]} | {x["at_pick"]} | {x["pick_return_c"]} |')
        pages+=["","下表每行是一项旧任务的所有后续预警机会，转移起点为 $i<k<10$。分数差为基础损失减加入续算后的损失，正值代表改善。"
                "区间按提示成组配对重采样。任一类别不足 5 个不同提示时只列计数。","",
                "| 旧任务 | 剔除重合后机会 | 有预测 | 其中失答 | ΔLL [95%] | ΔAP |",
                "|---|---:|---:|---:|---:|---:|"]
        for i,title in enumerate(TASKS[:-1],1):
            m=one(t["metrics"],**sel,subset="all",level="task",i=i)
            ll=(f'{float(m["dll_on"]):+.5f} [{float(m["dll_on_lo"]):+.5f}, {float(m["dll_on_hi"]):+.5f}]'
                if m["dll_on"] else "—")
            ap=f'{float(m["dap_on"]):+.4f}' if m["dap_on"] else "—"
            pages.append(f'| {i} {title} | {m["n"]} | {m["scored_n"]} | {m["scored_events"]} | {ll} | {ap} |')
        pages+=["","从退出到终点，同一题的参考位置和对手固定。下表覆盖抽中位置的所有题，含自然生成未通过的题。"
                "“越界”表示真实优势不再严格大于零。相对误差为一阶预测的 RMSE 除以始终预测不变的 RMSE。","",
                "| 旧任务 | 题数 | 完整越界 | 续算越界 | 完整相对误差 | 续算相对误差 |",
                "|---|---:|---:|---:|---:|---:|"]
        for i,title in enumerate(TASKS,1):
            rows_i=select(t["changes"],**sel,level="cell",i=i,k=10)
            if not rows_i:
                pages.append(f"| {i} {title} | 0 | — | — | — | — |")
                continue
            full,last=[one(rows_i,path=path) for path in ("full","last")]
            rmse=[f'{float(r["rmse_ratio"]):.3f}' if r["rmse_ratio"] else "—" for r in (full,last)]
            pages.append(f'| {i} {title} | {full["n"]} | {full["true_unsafe"]} | {last["true_unsafe"]} | '
                         f'{rmse[0]} | {rmse[1]} |')
        pages+=[""]
    return "\n".join(pages).rstrip()+"\n"


def run(out=REPORT,folder=evidence.RECORDS,arms=generate.ARMS):
    t={name:rows(out/"observed"/(name+".csv")) for name in
       ("coverage","anchors","matched","opportunities","backend","effects","retention","restorations")}
    t.update(metrics=rows(out/"forecast"/"metrics.csv"),changes=rows(out/"approximation"/"changes.csv"))
    summary,interventions,costs,restored=[],[],[],[]
    for arm in arms:
        main=cost(arm,evidence.read(folder/f"{arm}-probe.json"),evidence.read(folder/f"{arm}-calibration.json"))
        costs.append(switch_cost(main,evidence.read(folder/f"{arm}-calls.json")))
        for split in SPLITS:
            for when in ("first","final"):
                summary.append(aggregate(t,arm,split,when))
                for subset in ("all","repair","pick","stable"):
                    key=dict(arm=arm,split=split,when=when,subset=subset)
                    combined=combined_restorations(select(t["restorations"],**key))
                    restored.append(dict(**key,**combined))
            for subset in SUBSETS:
                key=dict(arm=arm,split=split,subset=subset)
                block=select(t["effects"],**key)
                for level in ("next","final"):
                    sub=[r for r in block if int(r["k"])==(10 if level=="final" else int(r["i"])+1)]
                    evidence.check(len(sub)==9,"Incomplete endpoints")
                    interventions.append(dict(**key,level=level,**contrast(sub)))
    save(out/"summary"/"cost.csv",costs)
    save(out/"summary"/"same-error.csv",[x for arm in arms for x in transitions.analyze(arm,folder)])
    risks=rows(out/"approximation"/"risk.csv")
    save(out/"summary"/"activation.csv",activation_groups(risks))
    parts=[]
    for arm in arms:
        for split in SPLITS:
            panels,_=evidence.load(arm,split,False,folder)
            parts.extend(tail.explain(arm,split,panels,risks))
    save(out/"summary"/"history-tail.csv",parts)
    save(out/"summary"/"coverage.csv",summary)
    save(out/"summary"/"interventions.csv",interventions)
    save(out/"summary"/"restorations.csv",restored)
    with gzip.open(out/"forecast"/"predictions.csv.gz","rt",newline="") as fp:
        predictions=list(csv.DictReader(fp))
    fits=rows(out/"forecast"/"fits.csv")
    save(out/"summary"/"arrival.csv",arrival(predictions))
    for name,model in (("","on"),("prefix-","no")):
        breakdown=decompose(predictions,t["metrics"],fits,model)
        save(out/"summary"/(name+"prediction-loss.csv"),breakdown)
        save(out/"summary"/(name+"omit-stage.csv"),omit_stage(predictions,model))
        save(out/"summary"/(name+"within.csv"),within.compare(predictions,model))
    for split in SPLITS:
        (out/f"tasks-{split}.md").write_text(task_page(t,arms,split),encoding="utf-8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=REPORT)
    cli.add_argument("--folder",type=Path,default=evidence.RECORDS)
    cli.add_argument("--arms",nargs="+",choices=generate.ARMS,default=generate.ARMS)
    run(**vars(cli.parse_args()))
