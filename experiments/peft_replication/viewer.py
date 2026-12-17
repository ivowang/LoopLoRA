"""Offline linked plots. Consume paired, audited scores at their original precision."""
from argparse import ArgumentParser
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import fmean

from experiments.ouro_crg_full_sft.common import atomic
from experiments.ouro_peft_scaling.report import fmt, LABELS
from looplora.scoring import task_metric
from .cross_model import points
from .protocol import GRID, HERE, check, rows, settings


def observation(mixed, serial, delta):
    return dict(values=[mixed,serial,delta],display=[fmt(mixed),fmt(serial),fmt(delta,True)])


def dataset(bench, final):
    tasks = settings("inkling-"+bench)[2]
    splits = [r for r in rows("splits") if r["benchmark"] == bench]
    names = list(LABELS) if bench == "crg" else list(tasks)
    metric = "pass@1" if bench == "crg" else "OP"
    count = sum(int(s["dev_rows"]) for s in splits)
    labels = [dict(task="mean",label="宏平均",metric=metric,count=count)]
    for t, name, split in zip(tasks,names,splits,strict=True):
        check(t == split["task"], "Different task order")
        labels.append(dict(task=t,label=name,metric="pass@1" if bench=="crg" else task_metric(t),
                           count=int(split["dev_rows"])))
    models = []
    buffer = StringIO()
    writer = csv.writer(buffer,lineterminator="\n")
    writer.writerow(["tag","task","metric","questions","examples","updates","target_tokens",
                     "mixed_pct","sequential_pct","delta_pp"])
    for model in ("ouro","inkling"):
        tag = model+"-"+bench
        folder = HERE/"report"/tag
        available = tag == "ouro-crg" or (folder/"scores.csv").exists()
        pairs = points(tag) if available else {}
        check(not final or sorted(pairs)==list(GRID), f"Missing results for {tag}")
        cells = {}
        for n in sorted(pairs):
            steps,tokens,raw = pairs[n]
            v = list(raw.values())
            check(list(raw)==list(tasks), "Task names")
            items = [observation(fmean(x for x,y in v),fmean(y for x,y in v),fmean(y-x for x,y in v))]
            items.extend(observation(x,y,y-x) for x,y in v)
            cells[n] = dict(steps=steps,tokens=tokens,scores=items)
            for label,item in zip(labels,items,strict=True):
                writer.writerow([tag,label["task"],label["metric"],label["count"],n,steps,tokens,*item["values"]])
        models.append(cells)
    common = sorted(models[0].keys() & models[1].keys())
    for n in common:
        check(models[0][n]["steps"] == models[1][n]["steps"], "Unmatched update budget")
    measured = sorted(models[0].keys() | models[1].keys())
    return dict(tasks=labels, models=models, epoch=sum(int(s["train_rows"]) for s in splits),
                budgets=measured, initial=max(common or measured,default=None), csv=buffer.getvalue())


def generate(path, *, final=False):
    data = dict(grid=GRID,trace=dataset("trace",final),crg=dataset("crg",final))
    template = (HERE/"viewer.html").read_text(encoding="utf-8")
    check(template.count("__PAIRED_RESULTS__")==1, "Viewer template")
    payload = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    result = template.replace("__PAIRED_RESULTS__",payload.replace("<","\\u003c"))
    with atomic(path) as temp:
        temp.write_text(result,encoding="utf-8")
    print(path, "measured pairs", sum(len(m) for k in ("trace","crg") for m in data[k]["models"]))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"report"/"comparison.html")
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    generate(args.out, final=args.final)
