"""Replay the legacy TRACE whitespace check, retaining all scores from unaltered text."""
from argparse import ArgumentParser
import gzip
import json
from statistics import fmean
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import atomic, digest
from experiments.peft_replication.audit import TRACE_EXACT_MATCH_TASKS, whitespace_effect
from .protocol import HERE, TAGS, check, csv_file, inputs, rep, settings
from .report import REPORT, TITLES, fmt, gather
from .observations import complete_mean, immediate
from .extra.schedule import EXTRA, EXTRA_DIR


def sources(tag,n,k,step):
    if n in EXTRA and k<len(settings(tag)[2]):
        archive = EXTRA_DIR/"records"/tag
        return ((archive/f"lora-{k:02}.zip",f"extra-lora/{tag}/{k:02}/eval/{step:06}"),
                (archive/f"recovered-{n}.zip",f"recovered/{tag}/{n}/eval/{step:06}"))
    archive = HERE/"records"/tag
    sequential = (archive/f"inflora-{n}.zip",f"inflora/{tag}/{n}/eval/{step:06}")
    if k==len(settings(tag)[2]):
        key = (HERE/"controls"/"inkling-trace.zip" if tag=="inkling-trace" else
               rep.HERE/"report"/tag/"records.zip")
        mixed = key,f"eval/{tag}/mixed/{n}"
    else:
        mixed = archive/f"lora-{k:02}.zip",f"prefix-lora/{tag}/{k:02}/eval/{step:06}"
    return mixed,sequential


def inspect(task,texts,dev):
    hits,after = whitespace_effect(task,texts,dev)
    return dict(leading=sum(bool(x) and x[0].isspace() for x in texts),
                first_space=sum(x.startswith(" ") for x in texts),
                first_lf=sum(x.startswith("\n") for x in texts),
                trailing=sum(bool(x) and x[-1].isspace() for x in texts),
                raw_correct=sum(hits),trimmed_correct=after["trimmed_correct"],
                gained=after["gained_after_trim"],lost=after["lost_after_trim"])


def adjust(source,records,dev):
    file,folder = source
    detail,raw,revised = {},[],[]
    with ZipFile(file) as archive:
        for r,rows in zip(records,dev,strict=True):
            task = r["task"]
            score = float(r["score"])
            raw.append(score)
            if task!="ScienceQA" and task.casefold() not in TRACE_EXACT_MATCH_TASKS:
                revised.append(score)
                continue
            outputs = []
            for kind in ("primary","replay"):
                data = gzip.decompress(archive.read(f"{folder}/{kind}/{task}.jsonl.gz"))
                items = [json.loads(line) for line in data.splitlines()]
                check([x["id"] for x in items]==[x["id"] for x in rows] and digest(items)==r["responses"],
                      "Wrong stage or response order for format check")
                outputs.append(items)
            check(outputs[0]==outputs[1],"Different generation in format check")
            text = [x["prediction"] for x in outputs[0]]
            check(digest(text)==r["texts"],"Different text in format check")
            d = inspect(task,text,rows)
            check(abs(100*d["raw_correct"]/len(rows)-score)<1.e-10,"Different raw accuracy")
            revised.append(100*(d["trimmed_correct"]/len(rows)))
            detail[task] = dict(rows=len(rows),**d)
    check(len(detail)==5,"Missing TRACE accuracy task")
    return raw,revised,detail


def summarize(tag,n,k,spec,sources_by_arm,records,dev):
    base = dict(tag=tag,budget=n,k=k,examples=spec[0])
    means,detail = dict(base),[]
    numeric = {}
    for arm in ("mixed","inflora"):
        raw,revised,items = adjust(sources_by_arm[arm],records[arm],dev)
        means[arm+"_model"] = records[arm][0]["model"]
        for name,limit in (("seen",k),("all",len(raw))):
            means[name+"_raw_"+arm] = fmean(raw[:limit])
            means[name+"_trimmed_"+arm] = fmean(revised[:limit])
        numeric[arm] = items
    for name in ("seen","all"):
        for key in ("raw","trimmed"):
            prefix = name+"_"+key+"_"
            means[prefix+"delta_pp"] = means[prefix+"inflora"]-means[prefix+"mixed"]
    for i,task in enumerate(settings(tag)[2],1):
        if task not in numeric["mixed"]:
            continue
        item = dict(**base,task=task,seen=int(i<=k))
        for arm in ("mixed","inflora"):
            item.update({arm+"_"+a:b for a,b in numeric[arm][task].items()})
        detail.append(item)
    return means,detail


def run(tag,final=False):
    model,bench,tasks,_ = settings(tag)
    check(bench=="trace","TRACE only")
    expected,arms = gather(tag)
    dev = inputs(tag,"dev")
    rows,detail = [],[]
    for (n,k),spec in sorted(expected.items()):
        if (n,k,"inflora") not in arms or (n,k,"lora") not in arms:
            continue
        a,b = sources(tag,n,k,spec[1])
        if not (a[0].exists() and b[0].exists()):
            continue
        means,counts = summarize(tag,n,k,spec,dict(mixed=a,inflora=b),
                                  dict(mixed=arms[n,k,"lora"],inflora=arms[n,k,"inflora"]),dev)
        now = {task:immediate(arms,n,"inflora",i) for i,task in enumerate(tasks,1)}
        measured = [dict(raw=v["score"],trimmed=v.get("trimmed",v["score"]))
                    if v is not None else dict(raw=None,trimmed=None) for v in now.values()]
        for label in ("raw","trimmed"):
            means[label+"_immediate"] = complete_mean(measured,label)
        for item in counts:
            v = now[item["task"]]
            for label,field in (("raw","score"),("trimmed","trimmed")):
                item["immediate_"+label+"_correct"] = (round(v[field]*v["rows"]/100)
                                                         if v and field in v else None)
        rows.append(means)
        detail.extend(counts)
    check(not final or (len(rows)==len(expected) and
                        all(r["trimmed_immediate"] is not None for r in rows)),"Missing TRACE archives")
    dest = REPORT/"tables"/tag
    page = REPORT/"exposure"/tag/"format.md"
    if not rows:
        page.unlink(missing_ok=True)
        for name in ("format.csv","whitespace.csv"):
            (dest/name).unlink(missing_ok=True)
        return
    csv_file(dest/"format.csv",rows)
    csv_file(dest/"whitespace.csv",detail)
    lines = [f"# {TITLES[model]} × TRACE 的空白敏感性核查","",
             "主结果保留全部原始回答。下表对同一次生成复算，只在 ScienceQA 读取首字符前去掉开头空白，"
             "在 C-STANCE、FOMC、NumGLUE-cm、NumGLUE-ds 精确匹配前去掉两端空白。"
             "另外三项分数不变。两种方法应用同一规则。没有补生成或提取回答正文中的数值。","",
             "每行平均八项。串行即时均分来自各项学完时的模型，最终均分来自第八阶段。"
             "差值为串行最终均分减混合均分，单位为百分点。破折号表示即时分尚未核齐。","",
             f"[动机实验](../../README.md) · [主结果](README.md) · [原始和去空白均分](../../tables/{tag}/format.csv) · "
             f"[逐项命中、空白和变化计数](../../tables/{tag}/whitespace.csv)","",
             "| 总暴露 | 混合原始 | 串行即时 | 串行最终 | 原始差值 | 混合去空白 | 串行即时去空白 | 串行最终去空白 | 去空白差值 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        values = []
        for kind in ("raw","trimmed"):
            values.extend([fmt(r[f"seen_{kind}_mixed"]),fmt(r[kind+"_immediate"]),
                           fmt(r[f"seen_{kind}_inflora"]),fmt(r[f"seen_{kind}_delta_pp"],True)])
        lines.append(f'| {r["budget"]//1000}k | '+" | ".join(values)+" |")
    with atomic(page) as tmp:
        tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(tag,len(rows),"verified format checks")


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--final",action="store_true")
    args = cli.parse_args()
    for suite in TAGS:
        if suite.endswith("-trace"):
            run(suite,args.final)
