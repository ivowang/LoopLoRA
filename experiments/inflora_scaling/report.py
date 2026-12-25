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

REPORT = HERE/"report"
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
LEGEND = ("即时分取每项任务刚结束时的检查点，最终分取学完全部任务的检查点。"
          "两种均分都按任务等权，最后一项的即时分和最终分来自同一份回答。"
          "混合 LoRA 只在匹配的样本暴露量处取分。破折号表示尚无核验结果或不在范围内，缺项不求均分。")


def endpoint_table(lines,rows,tag=None):
    arms = methods(tag or TRACK)
    headers = (["底座与基准"] if not tag else [])+["总暴露","混合 LoRA"]
    for arm in arms:
        headers += [LABEL[arm]+" 即时","最终","最终 − 混合"]
    data = []
    for r in rows:
        model,bench,_,_ = settings(r["tag"])
        row = [] if tag else [f"{model.capitalize()} × {bench.upper()}"]
        row += [f'{int(r["budget"])//1000}k',fmt(r["all_mixed"])]
        for arm in arms:
            delta = "all_delta_pp" if arm=="inflora" else "all_plain_delta_pp"
            row += [fmt(r["all_"+arm+"_immediate"]),fmt(r["all_"+arm+"_final"]),fmt(r[delta],True)]
        data.append(row)
    table(lines,headers,data)


def boundary_table(lines,rows):
    headers = ["预算","k","第 k 项","已暴露","混合均分"]
    for arm in methods(TRACK):
        headers.extend([LABEL[arm]+" 已见均分","第 k 项","阶段 − 混合"])
    data = []
    for r in rows:
        row = [f'{int(r["budget"])//1000}k',r["k"],r["last_task"],f'{int(r["examples"]):,}',fmt(r["seen_mixed"])]
        for arm in methods(TRACK):
            key = "seen_"+arm
            delta = "seen_delta_pp" if arm=="inflora" else "seen_plain_delta_pp"
            cells = [fmt(r[key+"_immediate"]),fmt(r[key]),fmt(r[key+"_final"])]
            task = [fmt(r["new_"+arm+"_"+j]) for j in ("immediate","final")]
            row.extend([" / ".join(cells) if cells[1]!="—" else "—",
                        " / ".join(task) if task[0]!="—" else "—",fmt(r[delta],True)])
        data.append(row)
    table(lines,headers,data)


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
                  "[逐项计数与模型摘要，含末项](changes.csv)",""])
    table(lines,["总暴露量","方法","即时命中","最终命中","两次均对","对变错","错变对","两次均错",
                 "对变错中格式无效"],summary)


def task_pairs(tag,detail,arms):
    """Publish one row per (budget, task) including the exact immediate evaluation position."""
    model,bench,tasks,_ = settings(tag)
    dest = REPORT/tag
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
    if not rows:
        for name in ("immediate.csv","immediate.md","changes.csv"):
            (dest/name).unlink(missing_ok=True)
        return False
    csv_file(dest/"immediate.csv",rows)
    lines = [f"# {TITLES[model]} × {bench.upper()} 的逐任务即时分与最终分","",
             LEGEND,"","各分数使用百分制。变化为同一训练、同一任务的最终分减即时分，单位为百分点。"
             "均分行先对未舍入的任务分数取平均。","",
             "[返回均分和曲线](README.md) · [下载逐项分数、暴露量与模型摘要](immediate.csv)",""]
    headers = ["任务","即时暴露量","混合终点"]
    for arm in methods(tag):
        headers += [LABEL[arm]+" 即时","最终","变化"]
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
    save_text(dest/"immediate.md",lines)
    return True


def serial_stages(tag,expected,arms):
    """One matrix per original trajectory. Do not treat isolated diagonal entries as full stages."""
    model,bench,tasks,_ = settings(tag)
    dest = REPORT/tag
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
    if not rows:
        for ext in ("md","csv"):
            (dest/("serial."+ext)).unlink(missing_ok=True)
        return False
    csv_file(dest/"serial.csv",rows)
    lines = [f"# {TITLES[model]} × {bench.upper()} 逐阶段得分","",
             "每张表对应一次独立训练。第 k 列是在第 k 项学完后评测全部开发题的结果。"
             "横向读一行可追踪同一任务。**粗体**表示刚学完，*斜体*表示尚未训练。"
             "均分行的即时和最终列平均全部任务，已见均分只包含前 k 项。","",
             "[匹配的混合对照](README.md) · [九档即时分和最终分](immediate.md) · [阶段矩阵 CSV](serial.csv)",""]
    for n in budgets(tag):
        for arm in methods(tag):
            cols = {r["k"]:r for r in rows if r["budget"]==n and r["method"]==arm}
            if not cols:
                continue
            ks = stages(tag,n)
            lines.extend([f"## {n//1000}k · {LABEL[arm]}",""])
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
    save_text(dest/"serial.md",lines)
    return True


B_NOTE = ("主曲线和分差只用第 k 阶段的前 k 项。各串行方法的**已见均分**依次为这 k 项的"
          "**各自即时 / 当前阶段 / 十项学完后**均分。**第 k 项**列只看新增任务，依次给出"
          "**即时 / 最终**分。混合模型只训练相同的前 k 项，实际暴露量相同。"
          "k=1 是单任务 LoRA，k=10 与 A 共用终点。")

def generate(tag,final):
    expected,arms,overview,detail = paired(tag)
    model,bench,tasks,depth = settings(tag)
    t = len(tasks)
    dest = REPORT/tag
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
            check(all((dest/file).is_file() for file in ("format.md","format.csv","whitespace.csv")),
                  "Missing final TRACE format report")
    if overview:
        csv_file(dest/"averages.csv",overview)
        csv_file(dest/"tasks.csv",detail)
    else:
        for name in ("averages.csv","tasks.csv"):
            (dest/name).unlink(missing_ok=True)
    for size,names in ((len(full),("exposure","mixed","inflora")),
                       (counts["plain_exposure"],("plain","means")),
                       (sum(r["budget"] in LONG for r in series),("prefix",)),
                       (sum(r["budget"] in EXTRA for r in series),("prefix-extra",))):
        if size<2:
            for name in names:
                for ext in ("pdf","png","svg"):
                    (dest/f"{name}.{ext}").unlink(missing_ok=True)
    lines = [f"# {TITLES[model]} × {bench.upper()}","",
             f"原生深度 {depth}，seed 101。开发集分数为百分制，差值按未舍入分数计算，单位为百分点。"
             f"已核对混合 LoRA 与串行 InfLoRA 的 {len(overview)}/{len(expected)} 个不同评测点。"
             +(f'串行原始 LoRA 已配对 {counts["plain"]}/{len(expected)} 个。' if tag==TRACK else ""),
             "",LEGEND,"","[方案与任务顺序](../../../../docs/studies/inflora-scaling/README.md) · "
             f"[原全任务混合对照](../../controls/{tag}.csv)"]
    if task_pairs(tag,detail,arms):
        lines[-1] += " · **[逐任务即时分与最终分](immediate.md)** · [均分和分解](averages.csv) · [逐项明细](tasks.csv)"
    for base,label in (("evidence","终点核验"),("records","原生回答"),("diagonal/records","即时分回答")):
        if (HERE/base/tag).is_dir():
            lines[-1] += f" · [{label}](../../{base}/{tag}/)"
    if tag==TRACK:
        lines[-1] += " · [补充阶段逐题回答](../../extra/records/ouro-crg/)"
        if (HERE/"plain/records").exists():
            lines[-1] += " · [串行原始 LoRA 逐题回答](../../plain/records/)"
    if bench=="trace" and (dest/"format.md").is_file():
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
        lines[-1] += " · [空白敏感性核查](format.md)"
    lines.extend(["","## A　固定任务数","",f"完整训练 {t} 项。曲线追踪终点的逐任务分数，横轴按样本暴露量翻倍。",""])
    if full:
        endpoint_table(lines,full,tag)
        if counts["plain_exposure"]>=2:
            lines.extend(["![两个串行方法的即时均分与三个方法的最终均分](means.png)","",
                          "[十任务均分 PDF](means.pdf) · [逐任务即时分与最终分](immediate.md)",""])
        if len(full)>=2:
            lines.extend(["![逐任务分数随总样本暴露量的变化](exposure.png)","",
                          "[曲线 PDF](exposure.pdf) · [混合 LoRA](mixed.png) · [串行 InfLoRA](inflora.png)"])
        if counts["plain_exposure"]>=2:
            lines.extend(["","![串行原始 LoRA 的逐任务最终分](plain.png)","",
                          "[串行原始 LoRA 曲线 PDF](plain.pdf)"])
    serial = serial_stages(tag,expected,arms)
    if tag==TRACK:
        lines.extend(["","## B　增加已训练任务数","",B_NOTE,""])
        if serial:
            lines.extend(["[逐阶段矩阵，可按任务追踪同一串行模型](serial.md)",""])
        for interval,label,name in ((EXTRA,"4k、16k、64k","prefix-extra"),(LONG,"128k、256k","prefix")):
            if sum(r["budget"] in interval for r in series)>=2:
                lines.extend([f"![{label} 的已见任务均分]({name}.png)","",f"[{label} 曲线 PDF]({name}.pdf)",""])
        for n in PANEL:
            group = [r for r in series if r["budget"]==n]
            if group:
                lines.extend([f"### 完整序列 {n//1000}k",""])
                boundary_table(lines,group)
    save_text(dest/"README.md",lines)
    return counts


def comparison(counts):
    """Count a shared terminal checkpoint only once. Do not pool scores across benchmarks."""
    rows = [r for c in counts if c["points"] for r in read_csv(REPORT/c["tag"]/"averages.csv")]
    if not rows:
        (REPORT/"means.csv").unlink(missing_ok=True)
        return []
    full = [r for r in rows if int(r["k"])==len(settings(r["tag"])[2])]
    series = [r for r in rows if int(r["budget"]) in budgets(r["tag"])]
    check(len(rows)==sum(c["points"] for c in counts) and len(full)==sum(c["exposure"] for c in counts)
          and len(series)==sum(c["prefix"] for c in counts),"Mismatched overview")
    csv_file(REPORT/"means.csv",rows)
    result = ["","[配对均分与分解 CSV](means.csv)。下表均为开发集百分制得分，差值单位为百分点。"
              "两侧完整分数相减后再舍入。", "",LEGEND,""]
    if full:
        result.extend(["## A　全部任务的宏平均",""])
        endpoint_table(result,full)
    if series:
        result.extend(["## B　Ouro × CRG 已见任务的宏平均","",B_NOTE,"",
                       "[分档曲线](ouro-crg/README.md) · [逐任务轨迹](ouro-crg/serial.md)",""])
        boundary_table(result,series)
    return result


def run(final=False):
    counts = [generate(tag,final) for tag in TAGS]
    lines = ["# 混合 LoRA、串行原始 LoRA 与串行 InfLoRA","",
             "[实验设计与预算](../../../docs/studies/inflora-scaling/README.md) · [复核方法](../README.md)","",
             "各组均以相同任务和样本暴露量处的混合 LoRA 为对照。A 为固定任务数，B 为逐项增加任务数。"
             "仅 Ouro × CRG 进行 B 和串行原始 LoRA 对比。点击组名查看曲线，点击即时分进度查看逐项分数。",""]
    data = []
    for c in counts:
        tag = c["tag"]
        model,bench,tasks,_ = settings(tag)
        t = len(tasks)
        def progress(key,total):
            label = f'{c[key]}/{total}'
            if key.endswith("_immediate") and c["exposure"]:
                return f"[{label}]({tag}/immediate.md)"
            return label
        data.append([f'[{TITLES[model]} × {bench.upper()}]({tag}/README.md)',progress("exposure",len(GRID)),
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
    lines.extend(comparison(counts))
    save_text(REPORT/"README.md",lines)
    csv_file(REPORT/"progress.csv",counts)
    print(count,"of 81 InfLoRA,",plain["plain"],"of 54 plain LoRA")
    return counts


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--final",action="store_true")
    run(parser.parse_args().final)
