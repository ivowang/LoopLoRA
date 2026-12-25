"""Join validated scores. Each (suite, complete budget, k) has exactly one comparison."""
from argparse import ArgumentParser
from collections import defaultdict
from statistics import fmean

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha
from .protocol import DOC, GRID, HERE, LONG, REPO, TAGS, check, csv_file, read_csv, settings
from .extra.schedule import EXTRA, EXTRA_DIR, PANEL, binding, stages_for_report

REPORT = HERE/"report"
TITLES = {"ouro":"Ouro-1.4B Base", "inkling":"Inkling 2 Mini Base"}


def fmt(x,delta=False):
    return (f"{x:+.2f}" if delta else f"{x:.2f}").replace("-","−")


def planned(tag):
    total = len(settings(tag)[2])
    result = {}
    for r in read_csv(DOC/"budgets.csv"):
        if r["tag"]==tag:
            n = int(r["budget"])
            result[n,total] = (n,int(r["steps"]),int(r["target_tokens"]))
    for r in read_csv(DOC/"prefixes.csv")+read_csv(DOC/"prefixes-extra.csv"):
        if r["tag"]==tag:
            key = int(r["budget"]),int(r["k"])
            spec = int(r["actual_examples"]),int(r["updates"]),int(r["target_tokens"])
            if key in result:
                check(result[key]==spec,"Different full-set budgets")
            result[key] = spec
    check(set(result)=={(n,k) for n in GRID for k in stages_for_report(tag,n)},"Missing planned endpoint")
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
        overview.append(summary)
        detail.extend(items)
    return expected,arms,overview,detail


def serial_stages(tag,expected,arms):
    """Expose audited stages along each actual serial run without imputing controls."""
    model,bench,tasks,_ = settings(tag)
    dest = REPORT/tag
    rows = []
    for (n,k),(examples,steps,tokens) in sorted(expected.items()):
        if n not in PANEL or (n,k,"inflora") not in arms:
            continue
        results = arms[n,k,"inflora"]
        scores = {v["task"]:float(v["score"]) for v in results}
        check(list(scores)==list(tasks),"Unexpected evaluation order")
        row = dict(tag=tag,budget=n,k=k,examples=examples,steps=steps,target_tokens=tokens,
                   last_task=tasks[k-1],model=results[0]["model"],
                   seen_mean=fmean(scores[t] for t in tasks[:k]),all_mean=fmean(scores.values()))
        rows.append({**row,**scores})
    if not rows:
        for ext in ("md","csv"):
            (dest/("serial."+ext)).unlink(missing_ok=True)
        return False
    csv_file(dest/"serial.csv",rows)
    lines = [f"# {TITLES[model]} × {bench.upper()} 串行 InfLoRA 逐阶段分数","",
             "同一张表的各列来自同一次训练。第 k 列是学完第 k 项后在全部开发题上的原始得分（百分制）。"
             "横向读一行可以追踪同一任务。**粗体**表示刚学完该项，*斜体*表示该项尚未训练，"
             "破折号表示还没有核验数据。已见均分只包含前 k 项。","",
             "本页可先于对应的 mixed 对照发布。两侧都通过核验后才进入[配对结果](README.md)。"
             " [分数、累计训练量与检查点摘要](serial.csv)",""]
    for n in PANEL:
        cols = {r["k"]:r for r in rows if r["budget"]==n}
        if not cols:
            continue
        ks = stages_for_report(tag,n)
        lines.extend([f"## 完整序列 {n//1000}k","",
                      "| 任务 | "+" | ".join(f"k={k}" for k in ks)+" |",
                      "| --- |"+" ---: |"*len(ks)])
        for i,task in enumerate(tasks,1):
            values = []
            for k in ks:
                mark = "**" if k==i else "*" if k<i else ""
                values.append(mark+fmt(cols[k][task])+mark if k in cols else "—")
            lines.append(f"| {task} | "+" | ".join(values)+" |")
        for label,key in (("已见均分","seen_mean"),("全部均分","all_mean"),("累计暴露","examples")):
            cells = ["—" if k not in cols else f'{cols[k][key]:,}' if key=="examples"
                     else fmt(cols[k][key]) for k in ks]
            lines.append(f"| {label} | "+" | ".join(cells)+" |")
        lines.append("")
    with atomic(dest/"serial.md") as tmp:
        tmp.write_text("\n".join(lines),encoding="utf-8")
    return True


def generate(tag,final):
    expected,arms,overview,detail = paired(tag)
    model,bench,tasks,depth = settings(tag)
    t = len(tasks)
    check(not final or len(overview)==len(expected),"Missing pair at finalization")
    dest = REPORT/tag
    full = [r for r in overview if r["k"]==t]
    long = [r for r in overview if r["budget"] in PANEL]
    original = [r for r in long if r["budget"] in LONG]
    extra = [r for r in long if r["budget"] in EXTRA]
    if not any(r["k"]<t for r in extra):
        extra = []
    if overview:
        csv_file(dest/"averages.csv",overview)
        csv_file(dest/"tasks.csv",detail)
    else:
        for name in ("averages.csv","tasks.csv"):
            (dest/name).unlink(missing_ok=True)
    for points,names in ((full,("exposure","mixed","inflora")),
                         (original,("prefix",)),(extra,("prefix-extra",))):
        if len(points)<2:
            for name in names:
                for ext in ("pdf","png","svg"):
                    (dest/f"{name}.{ext}").unlink(missing_ok=True)
    lines = [f"# {TITLES[model]} × {bench.upper()}","",
             f"原生 d={depth}，seed 101。按开发集逐任务等权计分。已核对 {len(overview)}/{len(expected)} 对不同终点。"
             "差值均为 InfLoRA 减混合 LoRA，单位为百分点，用原始分数相减后舍入。","",
             "[方案与任务顺序](../../../../docs/studies/inflora-scaling/README.md) · "
             f"[原全任务混合对照](../../controls/{tag}.csv)"]
    if overview:
        lines[-1] += " · [均分和分解](averages.csv) · [逐项分数](tasks.csv)"
    if (HERE/"evidence"/tag).is_dir():
        lines[-1] += f" · [核验记录](../../evidence/{tag}/)"
    if any((HERE/"records"/tag).glob("*.zip")):
        lines[-1] += f" · [完整轨迹的逐题回答](../../records/{tag}/)"
    if any((EXTRA_DIR/"evidence"/tag).glob("*.json")):
        lines[-1] += f" · [补充阶段核验](../../extra/evidence/{tag}/)"
    if any((EXTRA_DIR/"records"/tag).glob("*.zip")):
        lines[-1] += f" · [补充阶段逐题回答](../../extra/records/{tag}/)"
    if bench=="trace" and (dest/"format.md").is_file():
        by_key = {(r["budget"],r["k"]):r for r in overview}
        paired_ids = {(r["budget"],r["k"]):(r["mixed_model"],r["inflora_model"]) for r in detail}
        for v in read_csv(dest/"format.csv"):
            key = int(v["budget"]),int(v["k"])
            check(v["tag"]==tag and key in by_key and paired_ids[key]==(v["mixed_model"],v["inflora_model"])
                  and all(float(v[f"{s}_raw_{a}"])==by_key[key][f"{s}_{a}"]
                          for s in ("all","seen") for a in ("inflora","mixed")),
                  "Stale format results. Rebuild trace_formats first.")
        lines[-1] += " · [空白敏感性核查](format.md)"
    lines.extend(["","## A　固定任务数","",
                  f"完整训练 {t} 项，已核对 {len(full)}/9 档。横轴按样本暴露量翻倍。",""])
    if full:
        lines.extend(["| 暴露 | 步数 | 监督 token | 混合 LoRA | 串行 InfLoRA | 差值 |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: |"])
        for r in full:
            lines.append(f'| {r["budget"]//1000}k | {r["steps"]:,} | {r["target_tokens"]:,} | '
                         f'{fmt(r["all_mixed"])} | {fmt(r["all_inflora"])} | {fmt(r["all_delta_pp"],True)} |')
        if len(full)>=2:
            lines.extend(["","![逐任务分数随总样本暴露量的变化](exposure.png)","",
                          "[双图 PDF](exposure.pdf) · [混合 LoRA](mixed.png) · [串行 InfLoRA](inflora.png)"])
    lines.extend(["","## B　增加已训练任务数","",
                  "主比较采用前 k 项开发集的等权均分。每个 k 的混合模型只用这 k 项训练，"
                  "完整序列预算与当前实际训练量分列。全部任务完成时的端点与 A 共用同一对模型。",""])
    if serial_stages(tag,expected,arms):
        lines.extend(["[查看串行 InfLoRA 逐阶段分数，包括等待配对的阶段](serial.md)",""])
    for points,label,name in ((extra,"4k、16k、64k","prefix-extra"),(original,"128k、256k","prefix")):
        if len(points)>=2:
            lines.extend([f"![{label} 的已见任务均分]({name}.png)","",f"[{label} 曲线 PDF]({name}.pdf)",""])
    if any(r["k"]<t for r in long):
        deltas = {(r["budget"],r["k"]):fmt(r["seen_delta_pp"],True) for r in long}
        lines.extend(["### 同一阶段在五档预算下的分差","",
                      "表内为已见均分之差（串行 InfLoRA 减混合 LoRA，百分点）。"
                      "列名为完整序列预算，破折号表示该阶段尚未配对。","",
                      "| k | 第 k 项 | "+" | ".join(f"{n//1000}k" for n in PANEL)+" |",
                      "| ---: | --- |"+" ---: |"*len(PANEL)])
        for k,task in enumerate(tasks,1):
            row = " | ".join(deltas.get((n,k),"—") for n in PANEL)
            lines.append(f"| {k} | {task} | {row} |")
        lines.append("")
    for n in PANEL:
        group = [r for r in long if r["budget"]==n]
        serial = sum((n,k,"inflora") in arms for k in stages_for_report(tag,n))
        lines.extend([f"### 完整序列 {n//1000}k","",
                      f"串行评测已核验 {serial}/{t} 个阶段，已完成双侧配对 {len(group)}/{t} 个阶段。",""])
        if group:
            lines.extend(["| k | 第 k 项 | 已暴露 | 步数 | 混合 LoRA | 串行 InfLoRA | 差值 |",
                          "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"])
            for r in group:
                lines.append(f'| {r["k"]} | {r["last_task"]} | {r["examples"]:,} | {r["steps"]:,} | '
                             f'{fmt(r["seen_mixed"])} | {fmt(r["seen_inflora"])} | '
                             f'{fmt(r["seen_delta_pp"],True)} |')
            lines.append("")
    with atomic(dest/"README.md") as tmp:
        tmp.write_text("\n".join(lines).strip()+"\n",encoding="utf-8")
    return dict(tag=tag,points=len(overview),total=len(expected),exposure=len(full),prefix=len(long),
                inflora=sum(arm=="inflora" for n,k,arm in arms),
                new_mixed=sum(arm=="lora" and k<t for n,k,arm in arms))


def comparison(counts):
    """Combine reports without counting shared endpoints twice or averaging across suites."""
    rows = [r for c in counts if c["points"] for r in read_csv(REPORT/c["tag"]/"averages.csv")]
    if not rows:
        (REPORT/"means.csv").unlink(missing_ok=True)
        return []
    full,series = [],[]
    for r in rows:
        tag = r["tag"]
        model,bench,tasks,_ = settings(tag)
        n,k = int(r["budget"]),int(r["k"])
        suite = f"{model.capitalize()} × {bench.upper()}"
        if k==len(tasks):
            full.append((suite,n,r))
        if n in PANEL:
            series.append((suite,n,k,r))
    check(len(rows)==sum(c["points"] for c in counts) and len(full)==sum(c["exposure"] for c in counts)
          and len(series)==sum(c["prefix"] for c in counts),"Mismatched overview")
    csv_file(REPORT/"means.csv",rows)
    result = ["","[四组配对均分与分解 CSV](means.csv)。表中均为开发集百分制得分。"
              "差值为串行 InfLoRA 减混合 LoRA 的百分点数，先相减再舍入。只展示已通过核验的配对。"]
    if full:
        result.extend(["","## A　全部任务的宏平均","",
                       "| 底座与基准 | 暴露 | 混合 LoRA | 串行 InfLoRA | 差值 |",
                       "| --- | ---: | ---: | ---: | ---: |"])
        for suite,n,r in full:
            result.append(f'| {suite} | {n//1000}k | {fmt(float(r["all_mixed"]))} | '
                          f'{fmt(float(r["all_inflora"]))} | {fmt(float(r["all_delta_pp"]),True)} |')
    if series:
        result.extend(["","## B　前 k 项已见任务的宏平均","",
                       "完整预算是串行训练学完全部任务时的暴露量。每对模型使用同一组前 k 项及相同的实际暴露量。","",
                       "| 底座与基准 | 完整预算 | k | 实际暴露 | 混合 LoRA | 串行 InfLoRA | 差值 |",
                       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for suite,n,k,r in series:
            result.append(f'| {suite} | {n//1000}k | {k} | {int(r["examples"]):,} | '
                          f'{fmt(float(r["seen_mixed"]))} | {fmt(float(r["seen_inflora"]))} | '
                          f'{fmt(float(r["seen_delta_pp"]),True)} |')
    return result


def run(final=False):
    counts = [generate(tag,final) for tag in TAGS]
    lines = ["# 静态 InfLoRA 和混合 LoRA 的配对结果","",
             "[设计、指标和预算清单](../../../docs/studies/inflora-scaling/README.md)","",
             "| 底座与基准 | A 训练量 | B 任务数 | 去重配对 | 已评 InfLoRA | 已评新增 LoRA |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in counts:
        tag = c["tag"]
        model,bench,tasks,_ = settings(tag)
        t = len(tasks)
        lines.append(f'| [{TITLES[model]} × {bench.upper()}]({tag}/README.md) | {c["exposure"]}/9 | '
                     f'{c["prefix"]}/{len(PANEL)*t} | {c["points"]}/{c["total"]} | '
                     f'{c["inflora"]}/{c["total"]} | {c["new_mixed"]}/{len(PANEL)*(t-1)} |')
    additional = sum(int(r["k"])<len(settings(c["tag"])[2]) and int(r["budget"]) in EXTRA
                     for c in counts if c["points"] for r in read_csv(REPORT/c["tag"]/"averages.csv"))
    count = sum(c["points"] for c in counts)
    lines.extend(["",f"去重后完成 {count}/196 对。原计划完成 {count-additional}/100 对，"
                  f"补充的中间阶段完成 {additional}/96 对。","",
                  "两条线共用每组 4k、16k、64k、128k、256k 的完整任务终点，共 20 对。"
                  "配对前逐一核对主评和独立重放，单臂到达的阶段在另一臂完成后计入配对。"
                  "另有 36 个原生全任务混合快照已全部复核。"])
    lines.extend(comparison(counts))
    with atomic(REPORT/"README.md") as tmp:
        tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    csv_file(REPORT/"progress.csv",counts)
    print(count,"of 196 pairs complete")
    return counts


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--final",action="store_true")
    run(parser.parse_args().final)
