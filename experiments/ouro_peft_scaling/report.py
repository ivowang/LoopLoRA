"""Per-task point estimates, paired contrasts, and exposure metadata without smoothing."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from .budget import csv_file
from .protocol import CL, GRID, MIX, N, STEPS, TASKS, jobs, require

LABELS = ("Base conversion", "Binary alternation", "Binary matrix", "Caesar cipher", "Cryptarithm",
          "Isomorphic strings", "Jugs", "Rotate matrix", "String manipulation", "AB")
NAMES = {MIX: "Mixed LoRA", "cl": "Sequential LoopLoRA"}


def pct(n, count=256):
    return 100*n/count


def fmt(value, signed=False):
    v = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ("+" if signed and v > 0 else "") + str(v).replace("-", "−")


def tables(volumes, shares, scores, answers):
    points, series, pairs = [], [], []
    cells = {(a, b, t) for a, b, g in jobs() for t in TASKS}
    require(set(scores) == set(answers) == cells, "Expected exactly one score and one answer group per model and task")
    for a, b, g in jobs():
        label = NAMES[MIX if a == MIX else "cl"]
        totals = {}
        for t in TASKS:
            stats = scores[a, b, t]
            require(stats["count"] == 256 == len(answers[a, b, t]), "Wrong number of answers")
            correct = sum(x["correct"] for x in answers[a, b, t])
            require(correct == stats["correct"] and stats["score"] == correct/256, "Wrong score")
            totals[t] = correct
            points.append(dict(arm=a, method=label, examples=b, updates=g, task=t, count=256,
                               correct=correct, pass1_pct=pct(correct), format_valid=stats["format_valid"],
                               length_stops=stats["length_stops"], generated_tokens=stats["generated_tokens"]))
        n = sum(totals.values())
        series.append(dict(arm=a, method=label, examples=b, updates=g, correct=n, count=N*256,
                           mean_pct=pct(n, N*256), **{t: pct(totals[t]) for t in TASKS}))
    for b in GRID:
        for key in (*TASKS, "mean"):
            names = TASKS if key == "mean" else (key,)
            jointly, mixed_only, cl_only, neither = 0, 0, 0, 0
            for t in names:
                for m, c in zip(answers[MIX, b, t], answers[CL[b], b, t], strict=True):
                    require(m["id"] == c["id"], "Different dev examples")
                    if m["correct"] and c["correct"]:
                        jointly += 1
                    elif m["correct"]:
                        mixed_only += 1
                    elif c["correct"]:
                        cl_only += 1
                    else:
                        neither += 1
            total = jointly + mixed_only + cl_only + neither
            mx, cl = jointly + mixed_only, jointly + cl_only
            pairs.append(dict(examples=b, task=key, count=total, mixed_correct=mx, cl_correct=cl,
                              mixed_pct=pct(mx, total), cl_pct=pct(cl, total),
                              cl_minus_mixed_pp=pct(cl-mx, total), cl_only=cl_only,
                              mixed_only=mixed_only, both=jointly, neither=neither))
    return {"series": series, "scores": points, "comparison": pairs, "budgets": volumes,
            "ce_weights": shares}


def summary(data):
    series = {(r["arm"], r["examples"]): r for r in data["series"]}
    text = [
        "# 十项 CRG 任务随训练数据量变化的表现", "",
        "Ouro-1.4B Base，训练和推理固定 d=4，seed 101。每个点使用同一个模型评测全部十项开发题。"
        "每项 256 题，贪心生成一次，报告 pass@1（%）。", "",
        "![两组的逐任务曲线](curves.png)", "",
        "## 同等样本暴露量下的平均分", "",
        "| 总样本暴露 | 更新步数 | Mixed LoRA | 串行 LoopLoRA | 串行减混合（百分点） | 串行较高 / 相同 / 较低 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in GRID:
        rows = [r for r in data["comparison"] if r["examples"] == b]
        avg = rows[-1]
        margins = [r["cl_minus_mixed_pp"] for r in rows[:-1]]
        higher = sum(d > 0 for d in margins)
        lower = sum(d < 0 for d in margins)
        text.append(f'| {b//1000}k | {STEPS[b]:,} | {fmt(avg["mixed_pct"])} | {fmt(avg["cl_pct"])} | '
                    f'{fmt(avg["cl_minus_mixed_pp"], True)} | {higher} / {N-higher-lower} / {lower} |')
    text += ["", "差值从原始答对题数独立计算。横轴重复计入多遍训练中见到的样本，16k 为完整的一遍。"
             "同一预算下，每项的样本、任务内顺序与监督 token 数相同。两组全局更新数和批大小分布相同。"]
    for mode in (MIX, "cl"):
        note = ("同一条训练轨迹的十个快照，每个 batch 都有十项任务。" if mode == MIX else
                "十次独立训练的终点。每次从同一底座依次完成十个任务，各任务占该点总预算的十分之一。")
        text.extend(["", "## "+NAMES[mode], "", note, "",
                     "| 任务 | " + " | ".join(f"{b//1000}k" for b in GRID) + " |",
                     "| --- |" + " ---: |"*len(GRID)])
        for t in (*TASKS, "mean_pct"):
            label = "十任务均值" if t == "mean_pct" else f"`{t}`"
            vals = [fmt(series[MIX if mode == MIX else CL[b], b][t]) for b in GRID]
            text.append("| " + label + " | " + " | ".join(vals) + " |")
    text.extend(["", "## 读图说明", "",
                 "折线只连接实测值，没有平滑。分母包括格式无效和达到生成上限的回答。"
                 "每个任务每多答对 1 题提高 0.390625 个百分点。不同点共用开发题。", "",
                 "两个方法还在历史保护、累计参数容量、优化器切换和批内各任务的损失占比上有差异。"
                 "标定仅从该任务已见的训练样本中取数。只在单个种子、深度和任务顺序下比较完整方法。", "",
                 "[实验设置](../README.md) · [绘图数据](series.csv) · [逐任务原始计数](scores.csv) · "
                 "[同题对照](comparison.csv) · [数据预算](budgets.csv) · [损失系数占比](ce_weights.csv) · "
                 "[核验摘要](audit.json)", ""])
    return "\n".join(text)


def export(dest, data):
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in data.items():
        csv_file(dest/(name+".csv"), records)
    (dest/"summary.md").write_text(summary(data), encoding="utf-8")


def read_series(folder):
    """Reject partial grids, duplicate cells and percentages inconsistent with counts."""
    with (Path(folder)/"series.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    loaded = {MIX: {}, "cl": {}}
    for r in rows:
        arm, b = r["arm"], int(r["examples"])
        key = MIX if arm == MIX else "cl"
        n = int(r["correct"])
        values = {t: float(r[t]) for t in TASKS}
        require(b in GRID and (arm == MIX or arm == CL[b]) and r["method"] == NAMES[key]
                and int(r["updates"]) == STEPS[b] and int(r["count"]) == 256*N
                and all(0 <= y <= 100 and (y*256/100).is_integer() for y in values.values())
                and sum(values.values()) == pct(n) and float(r["mean_pct"]) == pct(n, N*256)
                and b not in loaded[key], "Malformed series")
        loaded[key][b] = values
    require(all(set(d) == set(GRID) for d in loaded.values()), "Missing plot point")
    return loaded
