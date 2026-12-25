"""Recreate the offline paper companion from the 40 verified matrices and paired intervals."""
import csv
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "report"
SETTINGS = {"ouro-trace":"Ouro · TRACE", "inkling-trace":"Inkling · TRACE",
            "ouro-crg":"Ouro · CRG", "inkling-crg":"Inkling · CRG"}
LABELS = {"lag-sd-lora":"Lag + SD-LoRA", "protect-sd-lora":"仅保护 SD-LoRA",
          "lag":"Lag", "lag-lora":"Lag + LoRA", "lag-inflora":"Lag + InfLoRA",
          "sd-lora":"SD-LoRA", "lora":"LoRA", "inflora":"InfLoRA",
          "final-fisher":"Final Fisher", "ours-rank8":"Multi-depth Fisher"}
HOST = {"lag-sd-lora":"sd-lora","protect-sd-lora":"sd-lora","lag":"lora",
        "lag-lora":"lora","lag-inflora":"inflora"}
KEYS = ("F","I","L","oldF","oldI","last")
TITLES = ("最终均分 F","即时均分 I","净遗忘 L","旧项末分","旧项即时分","末项得分")


def pairs():
    comparisons = [(a,b) for a in HOST for b in LABELS if b not in HOST]
    comparisons.extend((a,"lag") for a in ("lag-sd-lora","lag-lora","lag-inflora"))
    return comparisons + [("lag-sd-lora","protect-sd-lora")]


def equal(x,y):
    if not isclose(x,y,rel_tol=0,abs_tol=1.e-8):
        raise ValueError("Displayed statistic differs from full-precision scores.")


def measures(matrix):
    t = len(matrix)
    if (t < 2 or any(len(row) != t for row in matrix)
            or any(not 0 <= x <= 100 for row in matrix for x in row)):
        raise ValueError("Expected a complete square matrix on a 0–100 scale.")
    diagonal = [row[i] for i,row in enumerate(matrix)]
    last = matrix[-1]
    return {"F":fmean(last), "I":fmean(diagonal), "L":fmean(diagonal[i]-last[i] for i in range(t-1)),
            "oldI":fmean(diagonal[:-1]), "oldF":fmean(last[:-1]), "last":last[-1]}


def changes(matrix):
    return [fmean(matrix[k][j]-matrix[k-1][j] for j in range(k)) for k in range(1,len(matrix))]


def effects(a,b):
    sa,sb = measures(a),measures(b)
    if len(a) != len(b):
        raise ValueError("Unpaired task streams.")
    out = []
    for k,(x,y) in enumerate(zip(changes(a),changes(b),strict=True),1):
        out.append(dict(stage=k+1,n_old=k,method_old=x,control_old=y,delta_old=x-y,contribution=(x-y)*k/len(a)))
    equal(sa["F"]-sb["F"], sa["I"]-sb["I"] + fsum(e["contribution"] for e in out))
    equal(fsum(e["contribution"] for e in out), (sb["L"]-sa["L"])*(len(a)-1)/len(a))
    return out


def compact(record,model,bench,arm):
    if (record["model"],record["benchmark"],record["arm"]) != (model,bench,arm):
        raise ValueError("Wrong experiment.")
    tasks = record["order"]
    t = len(tasks)
    rows = record["matrix"]
    if (len(set(tasks)) != t or set(rows) != set(map(str,range(1,t+1)))
            or any(set(r) != set(tasks) for r in rows.values())):
        raise ValueError("Repeated or missing task.")
    counts, ids, matrix = [], [], []
    for k in tasks:
        marks = {(v[k]["count"],v[k]["ids_sha256"]) for v in rows.values()}
        if len(marks) != 1:
            raise ValueError("Scores do not use the same prompts across stages.")
        count, digest = marks.pop()
        if not isinstance(count,int) or count < 1 or len(digest) != 64:
            raise ValueError("Invalid prompt identity.")
        counts.append(count)
        ids.append(digest)
    if t*sum(counts) != record["predictions"]:
        raise ValueError("Wrong test population.")
    for i in range(1,t+1):
        matrix.append([rows[str(i)][k]["score"]*100. for k in tasks])
    for k,value in measures(matrix).items():
        equal(record["summary"][k],value)
    return dict(order=tasks, counts=counts, ids=ids, matrix=matrix)


def aligned(a,b):
    if any(a[k] != b[k] for k in ("order","ids","counts")):
        raise ValueError("Different task order or test items.")


def check_pair(matrices, pair, interval):
    a,b = pair.split("/")
    left, right = measures(matrices[a]), measures(matrices[b])
    if set(interval) != set(KEYS):
        raise ValueError("Incomplete interval set.")
    for k,(value,lower,upper) in interval.items():
        equal(left[k]-right[k],value)
        if not (isfinite(lower) and isfinite(upper) and lower <= upper):
            raise ValueError("Invalid percentile interval.")


def compile_data(root):
    contrasts = json.loads((root/"paired.json").read_bytes())
    if set(contrasts) != set(SETTINGS):
        raise ValueError("Incomplete backbone and benchmark comparisons.")
    results, switches = {}, []
    for label in SETTINGS:
        model,bench = label.split("-")
        selected = {}
        for arm in LABELS:
            record = json.loads((root/label/f"{arm}.json").read_bytes())
            packet = compact(record,model,bench,arm)
            if selected:
                aligned(packet,first)
            else:
                first = packet
            selected[arm] = packet["matrix"]
        if (len(first["order"]),sum(first["counts"])) != ((8,7794) if bench=="trace" else (10,4000)):
            raise ValueError("Missing tasks or samples in test panel.")
        if set(contrasts[label]) != {f"{a}/{b}" for a,b in pairs()}:
            raise ValueError("Unexpected set of paired comparisons.")
        for a,b in pairs():
            key = f"{a}/{b}"
            check_pair(selected,key,contrasts[label][key])
            for cell in effects(selected[a],selected[b]):
                task = first["order"][cell["stage"]-1]
                switches.append(dict(model=model,benchmark=bench,method=a,control=b,task=task) | cell)
        results[label] = dict(tasks=first["order"],counts=first["counts"], matrices=selected,
                              metrics={a:measures(v) for a,v in selected.items()}, paired=contrasts[label])
    if len(switches) != 928:
        raise ValueError("Missing switches.")
    return dict(settings=SETTINGS, labels=LABELS, host=HOST, metrics=dict(zip(KEYS,TITLES,strict=True)),
                results=results), switches


def page(payload):
    template = (HERE/"result-view.html").read_text()
    marker = "<!--VERIFIED_SCORES-->"
    if template.count(marker) != 1:
        raise ValueError("Missing or duplicate data block.")
    safe = json.dumps(payload,allow_nan=False,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    return template.replace(marker,safe)


def publish(out=OUTPUT):
    payload, switches = compile_data(out)
    with (out/"switch-contributions.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(switches[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(switches)
    (out/"trajectories.html").write_text(page(payload))


def update_index(out):
    """Add companion links and clarify the last task after the sealed report is built."""
    path = out / "overview.md"
    text = path.read_text().replace("末项只经历一次读出", "末任务的即时分与最终分相同，不计入 L")
    links = ("[离线交互对比](trajectories.html) · [旧任务保留图](old-task-retention.pdf) · "
             "[配对分差图](paired-effects.pdf) · [最后一次切换](final-switch.md) · "
             "[TRACE 空白敏感性](whitespace.md) · [推理计时](timing.md)")
    title = "# 共享跨轮 Q/V 适配实验"
    if links not in text:
        text = text.replace(title, title + "\n\n" + links, 1)
    path.write_text(text)
    for setting in SETTINGS:
        path = out / setting / "README.md"
        path.write_text(path.read_text().replace("按行查看各次更新后的知识保留", "每行列出一个阶段结束时的全部任务得分"))


if __name__ == "__main__":
    publish()
    update_index(OUTPUT)
