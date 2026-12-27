"""Reproduce only the delimited scaling tables in this study and section 4.9."""
from argparse import ArgumentParser
from experiments.ouro_crg_full_sft.common import atomic, read
from .protocol import GRID, HERE, REPO, TAGS, check, read_csv, settings
from .report import REPORT, fmt, table
from .scope import TRACK, budgets


def scores(prefix):
    rows = {(r["tag"],int(r["budget"])):r for r in read_csv(REPORT/"tables/means.csv")
            if int(r["k"])==len(settings(r["tag"])[2])}
    labels = ["Ouro × CRG","Ouro × TRACE","Inkling × CRG","Inkling × TRACE"]
    lines = ["下表每组的三项分数依次为**混合 LoRA 终点 / 串行 InfLoRA 即时 / 串行 InfLoRA 最终**。"
             "最后一列单列 Ouro × CRG 的**串行原始 LoRA 即时 / 最终**。均为开发集等权均分。"
             "点击列名可查看每项任务的即时分和最终分。",""]
    headers = ["总暴露"]+[f"[{label}]({prefix}exposure/{tag}/immediate.md)" for tag,label in zip(TAGS,labels,strict=True)]
    headers.append(f"[Ouro × CRG 串行原始 LoRA]({prefix}exposure/{TRACK}/immediate.md)")
    data = []
    for n in GRID:
        row = [f"{n//1000}k"]
        for tag in TAGS:
            r = rows.get((tag,n),{})
            row.append(" / ".join(fmt(r.get("all_"+key)) for key in
                                  ("mixed","inflora_immediate","inflora_final")) if r else "—")
        r = rows.get((TRACK,n),{})
        row.append(" / ".join(fmt(r.get("all_plain_"+key)) for key in ("immediate","final"))
                   if r.get("all_plain_final") else "—")
        data.append(row)
    if any("—" in cell for row in data for cell in row):
        lines[0] += "破折号表示相应结果尚未核齐。"
    table(lines,headers,data)
    lines.append(f"[逐任务曲线]({prefix}exposure/README.md) · [逐阶段比较]({prefix}task-count/README.md) · "
                 f"[未舍入分数]({prefix}tables/means.csv)")
    return lines


def formats():
    tag = "inkling-trace"
    rows = {(int(r["budget"]),r["task"]):r for r in read_csv(REPORT/"tables"/tag/"whitespace.csv")}
    averages = {int(r["budget"]):r for r in read_csv(REPORT/"tables"/tag/"format.csv")}
    lines,data = [],[]
    for n in GRID[:4]:
        r = averages[n]
        row = [f"{n//1000}k"]
        for task in ("ScienceQA","NumGLUE-cm","NumGLUE-ds"):
            v = rows[n,task]
            def hits(name):
                a,b = v[name+"_raw_correct"],v[name+"_trimmed_correct"]
                return f"{a} → {b}" if a and b else "—"
            row.append(hits("immediate")+" / "+hits("inflora"))
        data.append(row+[fmt(r["all_"+key+"_delta_pp"],True) for key in ("raw","trimmed")])
    table(lines,["总暴露","ScienceQA（256 题）","NumGLUE-cm（41 题）","NumGLUE-ds（162 题）",
                 "原始差值","复算差值"],data)
    return lines


def controls():
    rows,lines = [],[]
    for n in budgets(TRACK):
        name = f"plain/evidence/{n}.json"
        if not (HERE/name).is_file():
            continue
        data = read(HERE/name)
        first = data["stages"][0]
        proof = data["single_task"]
        check(first["k"]==1 and data["budget"]==n and first["examples"]==n//10 and
              len(first["scores"])==10 and proof["initial"] and proof["batches"],"Wrong first task")
        row = [f"[{n//1000}k](../../../experiments/inflora_scaling/{name})",
               f'{first["examples"]:,}',f'{first["step"]:,}']
        row.extend("相同" if proof[key] else "不同" for key in ("same_factors","same_projection"))
        rows.append(row+[len(proof["changed_tasks"])])
    if rows:
        table(lines,["完整预算","首项暴露","更新数","LoRA 因子","合并 Q/V 权重","回答有差异的任务数"],rows)
    return lines


def update(path,sections,verify):
    original = text = path.read_text(encoding="utf-8")
    for name,lines in sections.items():
        start,end = f"<!-- {name} -->",f"<!-- /{name} -->"
        check(text.count(start)==text.count(end)==1,"Missing table boundaries")
        a,b = text.index(start)+len(start),text.index(end)
        check(a<b,"Reversed table boundaries")
        if path==REPO/"paper.md":
            check(text.index("### 4.9 ")<a<b<text.index("## 5. "),"Outside the scaling section")
        text = text[:a]+"\n\n"+"\n".join(lines).strip()+"\n\n"+text[b:]
    if original!=text:
        check(not verify,f"Stale scaling tables in {path}")
        with atomic(path) as tmp:
            tmp.write_text(text,encoding="utf-8")


def run(verify=False):
    update(REPORT/"notes/trace.md",{"inkling-format":formats()},verify)
    update(REPORT/"notes/plain.md",{"plain-checks":controls()},verify)
    update(REPO/"paper.md",{"scores":scores("docs/motivation/")},verify)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--check",action="store_true")
    run(cli.parse_args().check)
