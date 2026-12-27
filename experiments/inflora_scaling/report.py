"""Join validated scores. Each (suite, complete budget, k) has exactly one comparison."""
from argparse import ArgumentParser
from collections import defaultdict
from statistics import fmean

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha
from .protocol import DOC, GRID, HERE, LONG, REPO, TAGS, check, csv_file, read_csv, settings
from .extra.schedule import EXTRA, EXTRA_DIR, PANEL, binding
from .scope import TRACK, budgets, stages
from .observations import SERIAL, add_scores, complete_mean, extend, immediate
from .paired_answers import paired_hits

REPORT = REPO/"docs/motivation"
TITLES = {"ouro":"Ouro-1.4B Base", "inkling":"Inkling 2 Mini Base"}


def fmt(x,delta=False):
    if x is None or x=="":
        return "—"
    x = float(x)
    return (f"{x:+.2f}" if delta else f"{x:.2f}").replace("-","−")


def planned(tag):
    total = len(settings(tag)[2])
    result = {}
    for r in read_csv(DOC/"budgets.csv"):
        if r["tag"]==tag:
            n = int(r["budget"])
            result[n,total] = (n,int(r["steps"]),int(r["target_tokens"]))
    for r in read_csv(DOC/"prefixes.csv")+read_csv(DOC/"prefixes-extra.csv"):
        if r["tag"]==tag==TRACK:
            key = int(r["budget"]),int(r["k"])
            spec = int(r["actual_examples"]),int(r["updates"]),int(r["target_tokens"])
            if key in result:
                check(result[key]==spec,"Different full-set budgets")
            result[key] = spec
    check(set(result)=={(n,k) for n in GRID for k in stages(tag,n)},"Missing planned endpoint")
    return result


def controls(tag):
    t = len(settings(tag)[2])
    data = defaultdict(list)
    for r in read_csv(HERE/"controls"/(tag+".csv")):
        n = int(r["budget"])
        data[n,t,"lora"].append(r)
    check(set(data)=={(n,t,"lora") for n in GRID},"Missing controls")
    return data


def check_scores(tag,n,rows,spec):
    _,bench,tasks,_ = settings(tag)
    exposures,steps,tokens = spec
    dev = {v["task"]:v for v in read_csv(DOC.parent/"peft-scaling-replication/splits.csv")
           if v["benchmark"]==bench}
    check([r["task"] for r in rows]==list(tasks) and len({r["model"] for r in rows})==1,
          "Incomplete stage or mixed checkpoints")
    for r in rows:
        task = r["task"]
        check(r["tag"]==tag and (int(r["budget"]),int(r["step"]),int(r["tokens"]))==(n,steps,tokens)
              and r["ids"]==dev[task]["dev_ids_sha256"] and int(r["rows"])==int(dev[task]["dev_rows"])
              and 0<=float(r["score"])<=100 and len(r["model"])==64, "Unmatched evaluation row")


def decoder():
    sources = read(HERE/"preflight/decoder.json")
    check(all(sha(REPO/file)==key for file,key in sources.items()),"Changed decoder source")
    return digest(sources)


def check_trajectories(tag,records):
    """Bind all stops within each mixed trajectory and all stages of each serial run."""
    runs = {(r["method"],int(r["budget"] or r["prefix"])):r for r in read_csv(DOC/"trials.csv")
            if r["tag"]==tag}
    short = {int(r["prefix"]):r for r in read_csv(DOC/"trials-extra.csv") if r["tag"]==tag}
    recovered = {(int(r["budget"]),int(r["k"])):r for r in read_csv(EXTRA_DIR/"recovered.csv")
                 if r["tag"]==tag}
    endpoints = {r["budget"]:r for r in records if r["method"]=="inflora"
                 and r["k"]==len(settings(tag)[2])}
    extension = binding()
    stages_by_key = {(int(r["budget"]),int(r["stage"])):r for r in read_csv(DOC/"stages.csv")
                     if r["tag"]==tag}
    trainer,version = sha(HERE/"train.py"),decoder()
    seen = {}
    for r in records:
        n,k,arm = r["budget"],r["k"],r["method"]
        is_cl = arm=="inflora"
        extra = n in EXTRA and k<len(settings(tag)[2])
        if extra:
            check(r.get("extension")==extension,"Unexpected supplemental producer")
            if is_cl:
                proof = recovered[n,k]
                check({name:str(v) for name,v in r["recovery"].items()}==proof and
                      all(str(r[name])==proof[name] for name in
                          ("tag","budget","k","step","record","training","model")) and
                      n in endpoints and proof["final_model"]==endpoints[n]["model"],
                      "Wrong series A source for the recovered stage")
        else:
            check("extension" not in r and "recovery" not in r,"Wrong evidence family")
        key = ("short" if extra and not is_cl else arm,n if is_cl else k)
        run = short[k] if extra and not is_cl else runs[key]
        check(r["trainer"]==trainer and r["decoder"]==version and r["schedule"]==run["schedule_sha256"]
              and seen.setdefault(key,r["training"])==r["training"],"Changed trainer, schedule or trajectory")
        if (is_cl and k==len(settings(tag)[2])) or (not is_cl and n in (EXTRA[-1],LONG[-1])):
            check(r["microbatches"]==int(run["train_microbatches"]), "Wrong total number of microbatches")
        for j,c in enumerate(r["calibration"],1):
            ref = stages_by_key[n,j]
            check((c["stage"],c["task"],c["indices"],c["rows"])==
                  (j,ref["task"],ref["calibration_sha256"],int(ref["rows_per_calibration"])),
                  "Wrong calibration prefix")
    check(len(set(seen.values()))==len(seen),"Shared training manifest across independent runs")


def gather(tag):
    expected = planned(tag)
    arms = controls(tag)
    t = len(settings(tag)[2])
    records = []
    paths = [p for base in (HERE,EXTRA_DIR) for p in (base/"evidence"/tag).glob("*.json")]
    for f in sorted(paths):
        r = read(f)
        n,k,arm = r["budget"],r["k"],r["method"]
        if tag!=TRACK and k<t:
            continue
        check((f.parents[2]==EXTRA_DIR)==(n in EXTRA and k<t),"Evidence in the wrong experiment")
        check(arm in ("inflora","lora") and r["tag"]==tag and (n,k,arm) not in arms and
              f.name==f"{arm}-{n}-{k:02}.json" and
              (r["examples"],r["step"],r["tokens"])==expected[n,k] and
              (arm=="inflora" or k<t) and len(r["calibration"])==(k if arm=="inflora" else 0)
              and all(x["model"]==r["model"] for x in r["scores"]), "Invalid checkpoint evidence")
        arms[n,k,arm] = r["scores"]
        records.append(r)
    check_trajectories(tag,records)
    for (n,k,_),rows in arms.items():
        check_scores(tag,n,rows,expected[n,k])
    add_scores(tag,arms,decoder())
    return expected,arms


def summarize(tag,n,k,spec,left,right):
    tasks = settings(tag)[2]
    examples,steps,tokens = spec
    common = dict(tag=tag,budget=n,k=k,examples=examples,steps=steps,target_tokens=tokens)
    detail = []
    for i,(task,l,r) in enumerate(zip(tasks,left,right,strict=True),1):
        check(l["ids"]==r["ids"] and l["metric"]==r["metric"] and l["task"]==r["task"]==task,
              "Unmatched tasks")
        a,b = float(l["score"]),float(r["score"])
        detail.append(dict(**common,task=task,position=i,seen=int(i<=k),metric=l["metric"],
                           rows=int(l["rows"]),mixed=a,inflora=b,delta_pp=b-a,
                           mixed_model=l["model"],inflora_model=r["model"]))
    summary = dict(**common,last_task=tasks[k-1])
    for name,rows in (("seen",detail[:k]),("old",detail[:k-1]),("new",[detail[k-1]]),
                      ("future",detail[k:]),("all",detail)):
        for key in ("mixed","inflora","delta_pp"):
            summary[name+"_"+key] = fmean(x[key] for x in rows) if rows else None
    return summary,detail


def paired(tag):
    expected,arms = gather(tag)
    overview,detail = [],[]
    for (n,k),spec in sorted(expected.items()):
        if (n,k,"lora") not in arms or (n,k,"inflora") not in arms:
            continue
        summary,items = summarize(tag,n,k,spec,arms[n,k,"lora"],arms[n,k,"inflora"])
        extend(arms,len(settings(tag)[2]),summary,items)
        overview.append(summary)
        detail.extend(items)
    return expected,arms,overview,detail


def save_text(path,lines):
    with atomic(path) as tmp:
        tmp.write_text("\n".join(lines).strip()+"\n",encoding="utf-8")


def table(lines,headers,rows):
    lines.append("| "+" | ".join(headers)+" |")
    lines.append("|"+" ---: |"*len(headers))
    for row in rows:
        check(len(row)==len(headers),"Markdown column mismatch")
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def methods(tag):
    return ("plain","inflora") if tag==TRACK else ("inflora",)


LABEL = {"plain":"串行原始 LoRA","inflora":"串行 InfLoRA"}
LEGEND = ("**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。"
          "混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。")


def budget(n):
    return f"{int(n)//1000}k"


def task_link(n):
    return f"immediate.md#总暴露量-{budget(n)}"


def endpoint_table(lines,rows,arm):
    delta = "all_delta_pp" if arm=="inflora" else "all_plain_delta_pp"
    data = []
    for r in rows:
        n = r["budget"]
        data.append([f"[{budget(n)}]({task_link(n)})",fmt(r["all_mixed"]),
                     fmt(r["all_"+arm+"_immediate"]),fmt(r["all_"+arm+"_final"]),
                     fmt(r[delta],True),fmt(r["all_"+arm+"_change_pp"],True)])
    table(lines,["总暴露量","混合终点","串行即时","串行最终","最终 − 混合","最终 − 即时"],data)


def boundary_table(lines,rows,arm):
    key = "seen_"+arm
    delta = "seen_delta_pp" if arm=="inflora" else "seen_plain_delta_pp"
    data = []
    for r in rows:
        data.append([r["k"],r["last_task"],f'{int(r["examples"]):,}',fmt(r["seen_mixed"]),
                     fmt(r[key+"_immediate"]),fmt(r[key]),fmt(r[key+"_final"]),fmt(r[delta],True)])
    table(lines,["k","新增任务","累计暴露","混合","串行即时","串行当前","串行最终","当前 − 混合"],data)


def answer_changes(lines,arms,dest):
    rows,summary = [],[]
    for n in GRID:
        for arm in methods(TRACK):
            group = paired_hits(arms,n,arm)
            if not group:
                continue
            rows.extend(group)
            summary.append([f"{n//1000}k",LABEL[arm]]+
                           [sum(x[key] for x in group[:-1])
                            for key in ("immediate","final","both","lost","gained","neither","lost_invalid")])
    path = dest/"changes.csv"
    if not rows:
        path.unlink(missing_ok=True)
        return
    csv_file(path,rows)
    lines.extend(["## 前九项中同一道题的答对情况","",
                  "在同一条训练轨迹内，按开发题 ID 对齐各项刚学完时和十项全部学完后的回答。"
                  "末项 ab 的两次计分共用同一份回答，因此下表只合计前九项的 2,304 题。"
                  "由错变对的题数减去由对变错的题数，等于最终命中数减去即时命中数。"
                  "最后一列是由对变错的题中，终点回答未通过 CRG 格式检查的题数。只列已核齐的训练。","",
                  f"[逐项计数与模型摘要，含末项](../../tables/{TRACK}/changes.csv)",""])
    table(lines,["总暴露量","方法","即时命中","最终命中","两次均对","对变错","错变对","两次均错",
                 "对变错中格式无效"],summary)


def task_pairs(tag,detail,arms):
    """Publish one row per (budget, task) including the exact immediate evaluation position."""
    model,bench,tasks,_ = settings(tag)
    dest = REPORT/"tables"/tag
    rows = []
    refs = {(int(r["budget"]),int(r["k"])):r for r in read_csv(DOC/"active-stages.csv") if r["tag"]==tag}
    for r in detail:
        if r["k"]!=len(tasks):
            continue
        ref = refs[r["budget"],r["position"]]
        x = {key:r[key] for key in ("tag","budget","position","task","metric","rows","mixed","mixed_model")}
        x.update(immediate_examples=int(ref["examples"]),immediate_step=int(ref["updates"]),
                 immediate_tokens=int(ref["target_tokens"]),final_examples=r["examples"],
                 final_step=r["steps"],final_tokens=r["target_tokens"])
        for arm in methods(tag):
            for col in ("immediate","final","change_pp","immediate_model","final_model"):
                x[arm+"_"+col] = r[arm+"_"+col]
        rows.append(x)
    page = REPORT/"exposure"/tag/"immediate.md"
    if not rows:
        for path in (page,dest/"immediate.csv",dest/"changes.csv"):
            path.unlink(missing_ok=True)
        return False
    csv_file(dest/"immediate.csv",rows)
    jumps = " · ".join(f"[{budget(n)}](#总暴露量-{budget(n)})" for n in GRID if any(x["budget"]==n for x in rows))
    lines = [f"# {TITLES[model]} × {bench.upper()} 逐任务得分","",
             "[动机实验](../../README.md) › [增加数据量](../README.md) › [均分与曲线](README.md)","",
             LEGEND+" **串行即时暴露**是学完该项时的累计样本数。变化为最终减即时。"
             +("表中 LoRA 指不带持续学习机制的串行原始 LoRA。" if tag==TRACK else ""),"",
             jumps,"",f"[下载分数、暴露量和模型摘要](../../tables/{tag}/immediate.csv)",""]
    headers = ["任务","串行即时暴露","混合终点"]
    for arm in methods(tag):
        name = "LoRA" if arm=="plain" else "InfLoRA"
        headers += [name+" 即时",name+" 最终","变化"]
    for n in GRID:
        group = [x for x in rows if x["budget"]==n]
        if not group:
            continue
        lines += [f"## 总暴露量 {n//1000}k",""]
        keys = ["mixed"]+[a+"_"+s for a in methods(tag) for s in ("immediate","final","change_pp")]
        data = [[x["task"],f'{x["immediate_examples"]:,}']+
                [fmt(x[key],key.endswith("_pp")) for key in keys] for x in group]
        data.append(["**宏平均**",""]+[fmt(complete_mean(group,key),key.endswith("_pp")) for key in keys])
        table(lines,headers,data)
    if tag==TRACK:
        answer_changes(lines,arms,dest)
    save_text(page,lines)
    return True


def serial_stages(tag,expected,arms,series):
    """One matrix per original trajectory. Do not treat isolated diagonal entries as full stages."""
    model,bench,tasks,_ = settings(tag)
    dest = REPORT/"tables"/tag
    rows = []
    for arm in methods(tag):
        for (n,k),(examples,steps,tokens) in sorted(expected.items()):
            if n not in budgets(tag) or (n,k,arm) not in arms:
                continue
            results = arms[n,k,arm]
            scores = {v["task"]:float(v["score"]) for v in results}
            check(list(scores)==list(tasks),"Unexpected evaluation order")
            final = arms.get((n,len(tasks),arm))
            row = dict(tag=tag,method=arm,budget=n,k=k,examples=examples,steps=steps,target_tokens=tokens,
                       last_task=tasks[k-1],model=results[0]["model"],immediate=scores[tasks[k-1]],
                       final=float(final[k-1]["score"]) if final else None,
                       seen_mean=fmean(scores[t] for t in tasks[:k]),all_mean=fmean(scores.values()))
            rows.append({**row,**scores})
    if rows:
        csv_file(dest/"serial.csv",rows)
    else:
        (dest/"serial.csv").unlink(missing_ok=True)
    if tag!=TRACK:
        return
    for n in budgets(tag):
        point = budget(n)
        path = REPORT/"task-count"/tag/(point+".md")
        paired_rows = [r for r in series if r["budget"]==n]
        if not paired_rows and not any(r["budget"]==n for r in rows):
            path.unlink(missing_ok=True)
            continue
        lines = [f"# {TITLES[model]} × {bench.upper()} · 增加任务数 · {point}","",
                 "[动机实验](../../README.md) › [增加任务数](../README.md) · "
                 f"[同预算下的十项终点](../../exposure/{tag}/{task_link(n)}) · "
                 f"[阶段矩阵 CSV](../../tables/{tag}/serial.csv)","",
                 " · ".join(f"**{point}**" if b==n else f"[{budget(b)}]({budget(b)}.md)" for b in budgets(tag)
                            if b==n or any(r["budget"]==b for r in series+rows)),"",
                 f"十项完整预算 **{point}**，每项 **{n//len(tasks):,}** 次样本暴露。"
                 "每一行只比较前 k 项的等权均分。混合 LoRA 只训练这 k 项，累计暴露量与串行当前阶段相同。","",
                 "**即时**取前 k 项各自刚学完时的分数，**当前**取第 k 项结束时的分数，"
                 "**最终**取十项结束后这 k 项的分数。分差用当前减混合，单位为百分点。","",
                 "[下方逐任务矩阵](#逐任务矩阵)单列每项的即时分和最终分，可以沿行查看后续变化。",""]
        if paired_rows:
            for arm in methods(tag):
                lines += [f"## {LABEL[arm]}",""]
                boundary_table(lines,paired_rows,arm)
        lines += ["## 逐任务矩阵","",
                  "每张表跟踪一次串行训练。横向看同一任务在各阶段的得分。"
                  "**粗体**为刚学完，*斜体*为尚未训练。已见均分只算前 k 项，全部均分包括未见任务。",""]
        for arm in methods(tag):
            cols = {r["k"]:r for r in rows if r["budget"]==n and r["method"]==arm}
            if not cols:
                continue
            ks = stages(tag,n)
            lines.extend([f"### {LABEL[arm]} 的阶段矩阵",""])
            data = []
            for i,task in enumerate(tasks,1):
                values = []
                for k in ks:
                    mark = "**" if k==i else "*" if k<i else ""
                    values.append(mark+fmt(cols[k][task])+mark if k in cols else "—")
                data.append([task,fmt(cols.get(i,{}).get(task)),fmt(cols.get(len(tasks),{}).get(task)),*values])
            for label,key in (("全部均分","all_mean"),("已见均分","seen_mean"),("累计暴露","examples")):
                first,last = "",""
                if key=="all_mean" and len(cols)==len(tasks):
                    first,last = fmt(fmean(r["immediate"] for r in cols.values())),fmt(cols[len(tasks)][key])
                cells = ["—" if k not in cols else f'{cols[k][key]:,}' if key=="examples"
                         else fmt(cols[k][key]) for k in ks]
                data.append([label,first,last,*cells])
            table(lines,["任务","即时","最终"]+[f"k={k}" for k in ks],data)
        save_text(path,lines)
    task_index(tag,series,rows)


def prefix_groups(tag,points):
    """Use identical publication rules for the README, rendering and stale plots."""
    t = len(settings(tag)[2])
    pairs = set(points)
    for interval,name in ((EXTRA,"prefix-extra"),(LONG,"prefix")):
        ks = [k for n,k in pairs if n in interval]
        yield interval,name,len(ks) if any(k<t for k in ks) else 0


def task_index(tag,series,rows):
    lines = ["# 增加已训练任务数 · Ouro-1.4B Base × CRG","",
             "[动机实验](../README.md) · [固定十项，增加数据量](../exposure/ouro-crg/README.md) · "
             "[配对方案](../protocol.md)","",
             "选一档完整预算，沿曲线从 1 项读到 10 项。每增加一项，串行模型继续训练。"
             "混合 LoRA 对每个任务集合独立训练，只看过同样的前 k 项。"
             "均分图的纵轴是**当前阶段在前 k 项上的等权均分**。","",
             "例如 128k 档每项 12,800 次。到第 2 项时，三组都只学过前两项，各累计 25,600 次暴露。"
             "第 1 项的对照是单任务 LoRA，第 10 项与固定任务数实验共用终点。","",
             "每档均分下方按训练顺序展开十个任务的当前得分。第 i 项从 k = i 开始计入均分，"
             "灰底表示尚未训练，不计为零分。两条串行曲线的首点是即时分，末点是最终分。"
             "末项 AB 只有 k = 10 一个点。各小图右上角标出三组在 k = 10 的得分。",""]
    data = []
    paired_counts = {n:sum(r["budget"]==n for r in series) for n in budgets(tag)}
    for n,pairs in paired_counts.items():
        point = budget(n)
        path = f"{tag}/{point}.md"
        if pairs or any(r["budget"]==n for r in rows):
            link = f"[曲线](#{point}) · " if pairs>=2 else ""
            data.append([f"[{point}]({path})",f"{n//10:,}",f"{pairs}/10",
                         f"[普通 LoRA]({path}#串行原始-lora)" if pairs else "—",
                         f"[InfLoRA]({path}#串行-inflora)" if pairs else "—",
                         f"{link}[阶段矩阵]({path}#逐任务矩阵)"])
    table(lines,["十项预算","每项暴露","配对阶段","混合 vs 串行原始 LoRA","混合 vs 串行 InfLoRA","逐项得分"],data)
    lines += ["每档列出即时、当前和最终均分，以及逐任务阶段矩阵。[如何读前两项和最后两项](../notes/task-count.md)",""]
    for interval,name,size in prefix_groups(tag,((r["budget"],r["k"]) for r in series)):
        if size>=2:
            label = "、".join(map(budget,interval))
            base = f"../figures/{tag}/{name}"
            lines += [f"## {label}","",f"![{label} 的已见任务均分]({base}.png)","",
                      f"[均分 PDF]({base}.pdf) · [均分 SVG]({base}.svg)",""]
            for n in interval:
                if paired_counts[n]<2:
                    continue
                point = budget(n)
                grid = f"../figures/{tag}/prefix-tasks-{point}"
                lines += [f"### {point}","",
                          f"![Ouro × CRG 在 {point} 档的十个任务，每项比较混合 LoRA、串行 InfLoRA 和串行原始 LoRA 的当前得分]({grid}.png)","",
                          f"[阶段矩阵]({tag}/{point}.md#逐任务矩阵) · [分项 PDF]({grid}.pdf) · [分项 SVG]({grid}.svg)",""]
    lines += [f"[配对均分与分解](../tables/{tag}/averages.csv) · [逐项分数](../tables/{tag}/tasks.csv) · "
              f"[串行矩阵](../tables/{tag}/serial.csv) · [数据说明](../tables/README.md)"]
    save_text(REPORT/"task-count/README.md",lines)


def generate(tag,final):
    expected,arms,overview,detail = paired(tag)
    model,bench,tasks,depth = settings(tag)
    t = len(tasks)
    dest = REPORT/"tables"/tag
    page = REPORT/"exposure"/tag
    full = [r for r in overview if r["k"]==t]
    series = [r for r in overview if r["budget"] in budgets(tag)]
    counts = dict(tag=tag,points=len(overview),total=len(expected),exposure=len(full),prefix=len(series),
                  inflora=sum(arm=="inflora" for n,k,arm in arms),
                  new_mixed=sum(arm=="lora" and k<t for n,k,arm in arms),
                  plain=sum(r["seen_plain"] is not None for r in overview),
                  plain_exposure=sum(r["all_plain"] is not None for r in full),
                  plain_prefix=sum(r["seen_plain"] is not None for r in series))
    for arm in SERIAL:
        counts[arm+"_immediate"] = sum(immediate(arms,n,arm,i) is not None for n in GRID for i in range(1,t+1))
    if final:
        check(len(overview)==len(expected),"Missing pair at finalization")
        check(counts["plain"]==(len(expected) if tag==TRACK else 0),"Missing plain LoRA")
        for arm in methods(tag):
            check(counts[arm+"_immediate"]==len(GRID)*t,"Missing serial score")
            if tag==TRACK:
                check(all((n,i,arm+"_immediate") in arms for n in GRID for i in range(1,t+1)),
                      "Missing source for a paired CRG answer")
        if bench=="trace":
            check((page/"format.md").is_file() and all((dest/file).is_file() for file in ("format.csv","whitespace.csv")),
                  "Missing final TRACE format report")
    if overview:
        csv_file(dest/"averages.csv",overview)
        csv_file(dest/"tasks.csv",detail)
    else:
        for name in ("averages.csv","tasks.csv"):
            (dest/name).unlink(missing_ok=True)
    charts = [(len(full),("exposure","mixed","inflora","mean-inflora","tasks-inflora")),
              (counts["plain_exposure"],("plain","means","mean-plain","tasks-plain"))]
    for _,name,size in prefix_groups(tag,((r["budget"],r["k"]) for r in series)):
        charts.append((size,(name,)))
    for n in budgets(tag):
        charts.append((sum(r["budget"]==n for r in series),("prefix-tasks-"+budget(n),)))
    for size,names in charts:
        if size<2:
            for name in names:
                for ext in ("pdf","png","svg"):
                    (REPORT/"figures"/tag/f"{name}.{ext}").unlink(missing_ok=True)
    has_tasks = task_pairs(tag,detail,arms)
    has_format = bench=="trace" and (page/"format.md").is_file()
    if has_format:
        by_key = {(r["budget"],r["k"]):r for r in overview}
        paired_ids = {(r["budget"],r["k"]):(r["mixed_model"],r["inflora_model"]) for r in detail}
        formats = read_csv(dest/"format.csv")
        keys = {(int(v["budget"]),int(v["k"])) for v in formats}
        check(len(keys)==len(formats) and (not final or keys==set(by_key)),
              "Duplicate or missing TRACE format budget")
        for v in formats:
            key = int(v["budget"]),int(v["k"])
            check(v["tag"]==tag and key in by_key and paired_ids[key]==(v["mixed_model"],v["inflora_model"])
                  and all(float(v[f"{s}_raw_{a}"])==by_key[key][f"{s}_{a}"]
                          for s in ("all","seen") for a in ("inflora","mixed"))
                  and (float(v["raw_immediate"]) if v["raw_immediate"] else None)==
                      by_key[key]["all_inflora_immediate"],
                  "Stale format results. Rebuild trace_formats first.")
    serial_stages(tag,expected,arms,series)
    lines = [f"# {TITLES[model]} × {bench.upper()} · 增加数据量","",
             "[动机实验](../../README.md) › [增加数据量](../README.md) · [实验方案](../../protocol.md)","",
             f"原生深度 {depth}，seed 101。固定 {t} 项任务，比较批内混合 LoRA 和串行训练。"
             +("报告开发集宏平均 pass@1。" if bench=="crg" else "报告开发集八项原始指标的等权均分 OP。")+
             "点击总暴露量查看该档的逐任务得分。","",LEGEND,""]
    links = []
    if has_tasks:
        links += ["[逐任务即时分与最终分](immediate.md)",f"[均分 CSV](../../tables/{tag}/averages.csv)",
                  f"[逐项 CSV](../../tables/{tag}/immediate.csv)"]
    if has_format:
        links.append("[空白敏感性核查](format.md)")
    if tag==TRACK:
        links.append("[增加任务数](../../task-count/README.md)")
    if full:
        lines += [" · ".join(links),""]
        for arm in methods(tag):
            lines.extend([f"## {LABEL[arm]}",""])
            endpoint_table(lines,full,arm)
            if tag==TRACK and counts["plain_exposure"]>=2:
                notes = "plain.md" if arm=="plain" else "inflora.md"
                lines += [f"[混合曲线](../../figures/{tag}/mixed.png) · "
                          f"[{LABEL[arm]} 曲线](../../figures/{tag}/{arm}.png) · "
                          f"[结果解读](../../notes/{notes})",""]
        base = f"../../figures/{tag}"
        if counts["plain_exposure"]>=2:
            lines.extend(["## 即时与最终均分","",
                          f"![两种串行方法的即时均分和三种方法的最终均分]({base}/means.png)","",
                          f"[均分图 PDF]({base}/means.pdf) · [逐任务答对情况](immediate.md#前九项中同一道题的答对情况)",""])
        if len(full)>=2:
            lines.extend(["## 逐任务曲线","",
                          f"![混合 LoRA 和串行 InfLoRA 逐任务分数]({base}/exposure.png)","",
                          f"[双图 PDF]({base}/exposure.pdf) · [混合 LoRA]({base}/mixed.png) · "
                          f"[串行 InfLoRA]({base}/inflora.png)",""])
        if counts["plain_exposure"]>=2:
            lines.extend([f"![串行原始 LoRA 的逐任务最终分]({base}/plain.png)","",
                          f"[串行原始 LoRA 曲线 PDF]({base}/plain.pdf) · [混合 LoRA 曲线 PDF]({base}/mixed.pdf)",""])
        lines += [f"[图件下载]({base}/) · [分数与评测记录](../../tables/README.md)"]
    save_text(page/"README.md",lines)
    return counts


def mean_chart(tag,arm):
    model,bench,tasks,_ = settings(tag)
    title = f"{TITLES[model]} × {bench.upper()}"
    path = f"../figures/{tag}/mean-{arm}"
    grid = f"../figures/{tag}/tasks-{arm}"
    section = "串行原始-lora" if arm=="plain" else "串行-inflora"
    return [f"![{title} 的混合 LoRA 终点、{LABEL[arm]} 即时与最终均分]({path}.png)","",
            f"![{title} 的 {len(tasks)} 项任务各自的混合 LoRA 终点、{LABEL[arm]} 即时与最终得分]({grid}.png)","",
            f"[九档均分与分差]({tag}/README.md#{section}) · [逐任务得分]({tag}/immediate.md) · "
            f"[均分 PDF]({path}.pdf) · [均分 SVG]({path}.svg) · [分项 PDF]({grid}.pdf) · [分项 SVG]({grid}.svg)",""]


def comparison(counts):
    """Count a shared terminal checkpoint only once. Do not pool scores across benchmarks."""
    rows = [r for c in counts if c["points"] for r in read_csv(REPORT/"tables"/c["tag"]/"averages.csv")]
    if not rows:
        (REPORT/"tables/means.csv").unlink(missing_ok=True)
        (REPORT/"exposure/README.md").unlink(missing_ok=True)
        return
    full = [r for r in rows if int(r["k"])==len(settings(r["tag"])[2])]
    series = [r for r in rows if int(r["budget"]) in budgets(r["tag"])]
    check(len(rows)==sum(c["points"] for c in counts) and len(full)==sum(c["exposure"] for c in counts)
          and len(series)==sum(c["prefix"] for c in counts),"Mismatched overview")
    csv_file(REPORT/"tables/means.csv",rows)
    pairs = {(r["tag"],int(r["budget"])):r for r in full}
    plain = any(c["tag"]==TRACK and c["plain_exposure"]>=2 for c in counts)
    charts = {c["tag"] for c in counts if c["exposure"]>=2}
    lines = ["# 固定任务集合，增加每项数据量","",
             "[动机实验](../README.md) · [改看增加任务数](../task-count/README.md) · [配对方案](../protocol.md)","",
             "横轴是完整训练预算，1k 表示 1,000 次样本暴露，重复样本重复计数。"
             "批内混合 LoRA 沿同一条训练轨迹取九个检查点，串行方法在每档预算从底座独立训练。","",
             "方块是**混合终点**。空心菱形是**串行即时均分**，汇总同一档训练中各任务刚学完时的不同检查点。"
             "实心圆是**串行最终均分**，所有任务都用该档最后一个检查点。各任务等权。","",
             "均分图下两行分别是**最终 − 混合**和**最终 − 即时**，用未舍入值计算，单位为百分点（pp）。"
             "下方的分项图按训练顺序排列，沿用相同标记。各小图右上角标出 256k 档的三项得分。",""]
    if charts:
        jumps = []
        for bench in ("crg","trace"):
            links = [f"[{tag.split('-')[0].capitalize()}](#{tag.split('-')[0]}-在-{bench}-上的表现)"
                     for tag in TAGS if tag in charts and tag.endswith("-"+bench)]
            if links:
                links.append(f"[均分表](#{bench}-均分表)")
                jumps.append([bench.upper(),"[Ouro](#串行原始-lora)" if plain and bench=="crg" else "—",
                              " · ".join(links)])
        table(lines,["基准","串行原始 LoRA","串行 InfLoRA"],jumps)
    if plain:
        lines += ["## 串行原始 LoRA","",
                  "仅在 Ouro × CRG 上比较同一套普通 LoRA 配方的两种数据顺序。"
                  "[查看两种串行方法与混合组的合图](../figures/ouro-crg/means.png)",""]
        lines += mean_chart(TRACK,"plain")
    if pairs:
        links = " 和 ".join(f"[{b.upper()}](#{b})" for b in ("crg","trace")
                           if any(tag.endswith("-"+b) for tag,_ in pairs))
        lines += ["## 串行 InfLoRA","",
                  f"{links} 的串行组采用静态 InfLoRA。同一基准的两个模型使用相同纵轴范围。"
                  "点击表中分数可查看该档的逐任务结果。",""]
    for bench in ("crg","trace"):
        tags = [tag for tag in TAGS if tag.endswith("-"+bench)]
        if not any(tag in tags for tag,n in pairs):
            continue
        metric = ("十项任务均用开发集 pass@1，均分取十项的算术平均。" if bench=="crg" else
                  "MeetingBank 用 ROUGE-L，Py150 用编辑相似度，20Minuten 用 SARI，另外五项用准确率。"
                  "均分 OP 取八项开发集原始得分的算术平均。")
        lines += [f"### {bench.upper()}","",metric,""]
        for tag in tags:
            if tag in charts:
                lines += [f"#### {tag.split('-')[0].capitalize()} 在 {bench.upper()} 上的表现",""]
                lines += mean_chart(tag,"inflora")
        lines += [f"#### {bench.upper()} 均分表",""]
        headers = ["总暴露量"]
        for tag in tags:
            name = tag.split("-")[0].capitalize()
            headers += [f"[{name}]({tag}/README.md#串行-inflora) 混合",f"{name} 即时",f"{name} 最终"]
        data = []
        for n in GRID:
            row = [budget(n)]
            for tag in tags:
                r = pairs.get((tag,n))
                for key in ("all_mixed","all_inflora_immediate","all_inflora_final"):
                    cell = fmt(r[key]) if r else "—"
                    row.append(f"[{cell}]({tag}/{task_link(n)})" if cell!="—" else cell)
            data.append(row)
        table(lines,headers,data)
    lines += ["[全部未舍入均分](../tables/means.csv) · [数据说明与核验记录](../tables/README.md)"]
    save_text(REPORT/"exposure/README.md",lines)


def run(final=False):
    counts = [generate(tag,final) for tag in TAGS]
    lines = ["# 分数表与评测记录","",
             "[动机实验](../README.md) · [增加数据量](../exposure/README.md) · [增加任务数](../task-count/README.md) · "
             "[复现与离线核验](../reproduce.md)","",
             "[全部配对均分](means.csv) · [完成情况](progress.csv) · [训练与评测计划](../../studies/inflora-scaling/README.md)","",
             "**筛选规则**　均分表每行由模型与基准 `tag`、完整预算 `budget` 和已学任务数 `k` 确定。"
             "逐项表 `tasks.csv` 还要指定 `task`，阶段矩阵 `serial.csv` 还要指定 `method`。"
             "即时与最终分表 `immediate.csv` 按模型、基准、完整预算和任务查找。","",
             "固定任务数取 CRG 的 k=10 或 TRACE 的 k=8。增加任务数只取 ouro-crg 的五档预算，保留 k=1 到 10。"
             "`examples` 是实际累计暴露量，`steps` 是优化步数，`target_tokens` 是监督 token 数。","",
             "**方法**　`mixed` 是批内混合原始 LoRA，`plain` 是串行原始 LoRA，`inflora` 是串行 InfLoRA。"
             "`immediate` 和 `final` 指即时与最终。`delta_pp` 是当前 InfLoRA 减混合，`plain_delta_pp` 是当前串行原始 LoRA 减混合。"
             "`change_pp` 是最终减即时。分差单位为百分点。","",
             "**任务范围**　`seen` 为前 k 项，`old` 为前 k−1 项，`new` 为第 k 项，`future` 为其余任务，`all` 为全体。"
             "不适用或未核齐的字段留空。","",
             "## 分组下载",""]
    files = []
    for c in counts:
        tag = c["tag"]
        model,bench,_,_ = settings(tag)
        def link(key,title):
            return f"[{title}]({tag}/{key}.csv)" if (REPORT/"tables"/tag/(key+".csv")).is_file() else "—"
        other = (link("serial","阶段矩阵")+" · "+link("changes","答对变化") if tag==TRACK else
                 link("format","空白均分")+" · "+link("whitespace","逐项核查") if bench=="trace" else "—")
        files.append([f"[{TITLES[model]} × {bench.upper()}](../exposure/{tag}/README.md)",
                      link("averages","均分"),link("immediate","即时与最终"),link("tasks","逐任务"),other])
    table(lines,["模型与基准","均分分解","各项学完与全程结束","各评测点","补充数据"],files)
    lines += ["## 覆盖情况","",
              "A 为增加数据量，B 为增加已训练任务数。只补测刚学完任务的分数时，检查点不另计为配对位置。",""]
    data = []
    for c in counts:
        tag = c["tag"]
        model,bench,tasks,_ = settings(tag)
        t = len(tasks)
        def progress(key,total):
            label = f'{c[key]}/{total}'
            if key.endswith("_immediate") and c["exposure"]:
                return f"[{label}](../exposure/{tag}/immediate.md)"
            return label
        data.append([f'[{model.capitalize()} × {bench.upper()}](../exposure/{tag}/README.md)',progress("exposure",len(GRID)),
                     progress("prefix",len(PANEL)*t) if tag==TRACK else "—",progress("points",c["total"]),
                     progress("inflora_immediate",len(GRID)*t),
                     progress("plain",c["total"]) if tag==TRACK else "—",
                     progress("plain_immediate",len(GRID)*t) if tag==TRACK else "—"])
    table(lines,["底座与基准","InfLoRA A","InfLoRA B","InfLoRA 去重","InfLoRA 即时分",
                 "串行原始 LoRA 去重","串行原始 LoRA 即时分"],data)
    count = sum(c["points"] for c in counts)
    plain = next(c for c in counts if c["tag"]==TRACK)
    lines.extend([f"InfLoRA 已配对 {count}/81 个位置。A 有 36 个终点，B 有 50 个阶段，共用 5 个终点。"
                  f'串行原始 LoRA 的 A 已配对 {plain["plain_exposure"]}/9，B 已配对 {plain["plain_prefix"]}/50，'
                  f'去重后为 {plain["plain"]}/54。仅补测当前任务的检查点不计入配对数。'])
    lines += ["","## 核验材料",""]
    src = "../../../experiments/inflora_scaling"
    for tag in TAGS:
        refs = [f"[混合基线]({src}/controls/{tag}.csv)"]
        for base,label in (("evidence","核验"),("records","原生回答"),("diagonal/records","即时分回答")):
            if (HERE/base/tag).is_dir():
                refs.append(f"[{label}]({src}/{base}/{tag}/)")
        if tag==TRACK:
            refs += [f"[补充阶段]({src}/extra/records/{tag}/)",f"[串行原始 LoRA]({src}/plain/records/)"]
        lines.append(f"- **{tag}**　"+" · ".join(refs))
    comparison(counts)
    save_text(REPORT/"tables/README.md",lines)
    csv_file(REPORT/"tables/progress.csv",counts)
    print(count,"of 81 InfLoRA,",plain["plain"],"of 54 plain LoRA")
    return counts


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--final",action="store_true")
    run(parser.parse_args().final)
