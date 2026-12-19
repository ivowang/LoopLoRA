"""Match fully reported budgets across backbones, never across benchmarks."""
import argparse
from collections import Counter, defaultdict
import csv
from math import isclose, isfinite
from statistics import fmean
from experiments.ouro_peft_scaling.report import fmt

from experiments.ouro_crg_full_sft.common import atomic, digest, sha
from looplora.scoring import task_metric
from .protocol import GRID, HERE, budget, check, rows, settings, stream

ORIGINAL = HERE.parent / "ouro_peft_scaling" / "report"
BASELINE = {
    "scores": "43575de86893a5ab3c68ce1bfb3b937570694aff21e290fcef094256f04bb721",
    "budgets": "e6625f02ac4d864fc97e8343b3c99d0efb511cf8e3babbe94626dc9a4699ad53",
}


def read_table(folder, name):
    path = folder / f"{name}.csv"
    if folder == ORIGINAL:
        check(sha(path) == BASELINE[name], "Original Ouro CRG archive changed")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def original_budgets(tasks):
    """Validate the original per-task row order as well as exposure counts."""
    out = {}
    for r in read_table(ORIGINAL, "budgets"):
        n = int(r["examples"])
        indices = {t: stream(1600, k, n//10) for k, t in enumerate(tasks)}
        check(n in GRID and r["order_sha256"] == digest(indices) and
              r["arm"] in ("mixed", f"cl{n//1000:03d}"), "Different original CRG prefix")
        pair = out.setdefault(n, {})
        check(r["arm"] not in pair, "Duplicate original budget")
        pair[r["arm"]] = (int(r["updates"]), int(r["target_tokens"]))
    check(set(out) == set(GRID) and all(len(p) == 2 and len(set(p.values())) == 1 for p in out.values()),
          "Incomplete or unpaired original CRG budgets")
    return {n: p["mixed"] for n, p in out.items()}


def points(tag, *, folder=None):
    bench = tag.split("-")[1]
    tasks = settings("inkling-"+bench)[2]
    dev = {r["task"]: int(r["dev_rows"]) for r in rows("splits") if r["benchmark"] == bench}
    old = tag == "ouro-crg"
    folder = ORIGINAL if old else (folder or HERE/"report"/tag)
    if old:
        expected = original_budgets(tasks)
    else:
        expected = {int(r["exposures_per_arm"]): (int(r["updates_per_arm"]), int(r["target_tokens_per_arm"]))
                    for r in rows("budgets") if r["model_benchmark"] == tag}
    data = defaultdict(dict)
    for r in read_table(folder, "scores"):
        if tag == "ouro-trace":
            expected_path = "packed" if folder.name == "ouro-trace-packed" else "native-sdpa"
            check(r.get("training_path") == expected_path, "Mixed Ouro training implementations")
        n, t, arm = int(r["examples"]), r["task"], r["arm"]
        check(n in GRID and t in tasks and int(r["count"]) == dev[t] and
              arm in ("mixed", f"cl{n//1000:03d}") and (arm,t) not in data[n], "Invalid score row")
        steps, tokens = expected[n]
        check(int(r["updates"]) == steps and (old or (r["tag"] == tag and int(r["target_tokens"]) == tokens)),
              "Budget mismatch")
        score = float(r["pass1_pct" if old else "score_pct"])
        check(isfinite(score) and 0 <= score <= 100, "Invalid score")
        metric = "pass@1" if bench == "crg" else task_metric(t)
        check(old or r["metric"] == metric, "Score metric mismatch")
        if metric in ("pass@1", "accuracy"):
            check(r["correct"] and 0 <= int(r["correct"]) <= dev[t] and
                  isclose(int(r["correct"])*100/dev[t], score, rel_tol=0, abs_tol=1e-12),
                  "Incorrect success count")
        else:
            check(r["correct"] == "", "Unexpected success count for continuous metric")
        data[n][arm,t] = score
    out = {}
    for n, raw in data.items():
        check(len(raw) == 2*len(tasks), "Partial task grid")
        pairs = {t: (raw["mixed",t],raw[f"cl{n//1000:03d}",t]) for t in tasks}
        out[n] = (*expected[n], pairs)
    if not old:
        avg = read_table(folder, "averages")
        check(len(avg) == len(out) and {int(r["examples"]) for r in avg} == set(out), "Different macro grid")
        for r in avg:
            steps, tokens, pairs = out[int(r["examples"])]
            x,y = (fmean(row[i] for row in pairs.values()) for i in (0,1))
            check((steps,tokens) == (int(r["steps"]),int(r["target_tokens"])) and
                  all(isclose(float(r[k]), v, rel_tol=0, abs_tol=1e-10)
                      for k,v in zip(("mixed_pct","sequential_pct","delta_pp"), (x,y,y-x))),
                  "Scores do not reproduce reported means")
    return out


def relation(a, b):
    if a == b == 0:
        return "both_tied"
    if a == 0 or b == 0:
        return "one_tied"
    if (a > 0) != (b > 0):
        return "opposite"
    return "both_sequential" if a > 0 else "both_mixed"


def compare(bench, ouro, inkling, *, final=False):
    grid = sorted(ouro.keys() & inkling.keys())
    check(grid and (not final or tuple(grid) == GRID), "No common results or missing final budgets")
    tasks = settings("inkling-"+bench)[2]
    dev = {r["task"]: int(r["dev_rows"]) for r in rows("splits") if r["benchmark"] == bench}
    detail, macro = [], []
    for n in grid:
        so, to, x = ouro[n]
        si, ti, y = inkling[n]
        check(so == si == int(budget("inkling-"+bench,n)["updates_per_arm"]) and
              tuple(x) == tuple(y) == tasks, "Task or update mismatch")
        if bench == "trace":
            for field in ("mixed_schedule_sha256", "cl_schedule_sha256"):
                check(budget("ouro-trace", n)[field] == budget("inkling-trace", n)[field],
                      "Different TRACE schedule")
        counts = Counter()
        for task in tasks:
            om, os = x[task]
            im, ins = y[task]
            match = relation(os-om, ins-im)
            counts[match] += 1
            pair = dict(examples=n, task=task, count=dev[task], ouro_mixed_pct=om,
                        ouro_sequential_pct=os, ouro_delta_pp=os-om, inkling_mixed_pct=im,
                        inkling_sequential_pct=ins, inkling_delta_pp=ins-im, direction=match)
            for model, series in (("ouro", x), ("inkling", y)):
                pair[model+"_without_task_pp"] = fmean(s-m for t,(m,s) in series.items() if t != task)
            detail.append(pair)
        row = dict(examples=n, updates=so, ouro_target_tokens=to, inkling_target_tokens=ti)
        for model, series in (("ouro", x), ("inkling", y)):
            row[model+"_mixed_pct"] = fmean(m for m,s in series.values())
            row[model+"_sequential_pct"] = fmean(s for m,s in series.values())
            row[model+"_delta_pp"] = fmean(s-m for m,s in series.values())
        for key in ("both_sequential", "both_mixed", "opposite", "one_tied", "both_tied"):
            row[key] = counts[key]
        macro.append(row)
    return macro, detail


def overview(bench, macro):
    metric = "十项 pass@1 " if bench == "crg" else "八项原生指标（OP）"
    ref = ("../../../ouro_peft_scaling/report/summary.md" if bench == "crg" else "../ouro-trace/README.md")
    lines = [
        f"# {bench.upper()} 的跨模型对照", "",
        f"两个模型共同完成复核的档位为 **{len(macro)}/10**。每档报告开发集{metric}的等权平均。"
        "差值取串行 LoopLoRA 减混合 LoRA，单位为百分点。两种模型共用原始样本和有效批，分词与原生深度不同。",
        "",
        f"[Ouro-1.4B，d=4]({ref}) · [Inkling 2 Mini Base，d=3](../inkling-{bench}/README.md) · "
        "[宏平均与监督量](averages.csv) · [逐任务分数、方向与逐项剔除](tasks.csv)",
        "",
        "| 暴露量 | Ouro 混合 | Ouro 串行 | 分差 | Inkling 混合 | Inkling 串行 | 分差 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in macro:
        lines.append(f"| {r['examples']//1000}k | {fmt(r['ouro_mixed_pct'])} | {fmt(r['ouro_sequential_pct'])} | "
                     f"{fmt(r['ouro_delta_pp'], True)} | {fmt(r['inkling_mixed_pct'])} | "
                     f"{fmt(r['inkling_sequential_pct'])} | {fmt(r['inkling_delta_pp'], True)} |")
    lines += [
        "", "## 同一任务上的方向", "",
        "按未舍入分数逐项比较两种方法。每项只计入一列。方向相反指在一个模型上串行得分较高，另一个模型上混合得分较高。",
        "",
        "| 暴露量 | 两者均串行高 | 两者均混合高 | 方向相反 | 仅一个模型平分 | 两者均平分 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in macro:
        lines.append(f"| {r['examples']//1000}k | {r['both_sequential']} | {r['both_mixed']} | "
                     f"{r['opposite']} | {r['one_tied']} | {r['both_tied']} |")
    lines += [
        "", "逐项剔除只在汇总时去掉该行的任务，重新计算其余任务分差的算术平均。"
        "两列 `ouro_without_task_pp` 和 `inkling_without_task_pp` 可用于检查宏平均对单项结果的敏感性。"
        "正式分数保留所有任务。", "",
        "只比较同一基准的共同已测档位。任务数描述差值方向，不代表显著性。"
        "两种方法还同时改变了分支容量、优化器切换、历史约束和任务在每步损失中的占比。"
        "单种子结果无法把差异归因于某一个因素。", "",
        "[原始实验设计与分批](../../../../docs/studies/peft-scaling-replication/README.md)", ""]
    return "\n".join(lines)


def publish(folder, bench, macro, detail):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("averages",macro), ("tasks",detail)):
        with atomic(folder/f"{name}.csv") as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(data)
    with atomic(folder/"README.md") as tmp:
        tmp.write_text(overview(bench,macro), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("benchmark", choices=("crg", "trace"))
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    name = args.benchmark
    summary, tasks = compare(name, points("ouro-"+name), points("inkling-"+name), final=args.final)
    publish(HERE/"report"/("comparison-"+name), name, summary, tasks)
    print(overview(name, summary))
