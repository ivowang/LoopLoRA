"""Export the paired task and macro comparisons. No scores are used to choose the grid."""
import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import fmean
from experiments.ouro_peft_scaling.report import fmt
from .protocol import GRID, HERE, TAGS, check, settings
from .variant import native_ouro, report_dir


def first_reached(series, threshold):
    hits = [n for n, x in series if x >= threshold]
    if not hits:
        return None, None
    first = min(hits)
    lower = [n for n, x in series if n > first and x < threshold]
    return first, " ".join(str(n) for n in lower)


def thresholds(rows):
    for task, data in groupby(sorted(rows, key=lambda x: (x['task'], x['examples'])), key=lambda x: x['task']):
        pairs = list(data)
        mixed = [(r["examples"], r["mixed_pct"]) for r in pairs]
        sequential = [(r["examples"], r["sequential_pct"]) for r in pairs]
        for level in sorted({x for _, x in mixed + sequential}):
            a, after_a = first_reached(mixed, level)
            b, after_b = first_reached(sequential, level)
            yield dict(task=task, threshold_pct=level, zero_reference=level == 0,
                       first_observed_mixed=a, first_observed_sequential=b,
                       exposure_ratio_mixed_over_sequential=a/b if a and b else None,
                       later_below_mixed=after_a, later_below_sequential=after_b)


def tables(tag, pairs):
    _, bench, tasks, _ = settings(tag)
    k = len(tasks)
    scores, summary, by_task, previous = [], [], [], {}
    last = None
    whitespace = []
    for n, items in groupby(pairs, key=lambda pair: pair[0]["examples"]):
        group = list(items)
        check(tuple(a['task'] for a, b, _ in group) == tasks and
              all(a["task"] == b["task"] and b["examples"] == n for a,b,_ in group), "Unpaired tasks")
        gaps = [b["score_pct"]-a["score_pct"] for a,b,_ in group]
        gap = fmean(gaps)
        for i, (a,b,joint) in enumerate(group):
            scores.extend([a,b])
            task = a["task"]
            minus = fmean(gaps[:i] + gaps[i+1:])
            change = (gaps[i]-previous[task])/k if last is not None and last*2 == n else None
            by_task.append(dict(examples=n, task=task, count=a["count"], mixed_pct=a["score_pct"],
                                sequential_pct=b["score_pct"], delta_pp=gaps[i], contribution_pp=gaps[i]/k,
                                change_in_contribution_pp=change, delta_without_task_pp=minus,
                                changes_sign=(gap > 0)-(gap < 0) != (minus > 0)-(minus < 0), **joint))
            previous[task] = gaps[i]
        last = n
        row = dict(examples=n, epochs=n/(7047 if bench == "trace" else 16000), steps=group[0][0]["updates"],
                   target_tokens=group[0][0]["target_tokens"], mixed_pct=fmean(a["score_pct"] for a,b,_ in group),
                   sequential_pct=fmean(b["score_pct"] for a,b,_ in group), delta_pp=gap,
                   sequential_higher=sum(x > 0 for x in gaps), tie=gaps.count(0), mixed_higher=sum(x < 0 for x in gaps))
        if bench == 'trace':
            for col in ('unique', 'trimmed'):
                values = []
                for a, b, _ in group:
                    values.append([x[col+'_score_pct'] if x[col+'_score_pct'] is not None else x["score_pct"]
                                   for x in (a,b)])
                row[col+'_mixed_pct'] = fmean(x for x,y in values)
                row[col+'_sequential_pct'] = fmean(y for x,y in values)
                row[col+'_delta_pp'] = fmean(y-x for x,y in values)
            affected = []
            for a, b, _ in group:
                if a["trimmed_score_pct"] is None:
                    check(b["trimmed_score_pct"] is None, "Unpaired adjustment")
                    continue
                change = (b["trimmed_score_pct"]-a["trimmed_score_pct"]-b["score_pct"]+a["score_pct"])/k
                x = dict(examples=n, task=a["task"], count=a["count"])
                for name, entry in (("mixed", a), ("sequential", b)):
                    for col in ("leading_whitespace","first_space","first_lf","trailing_whitespace","correct",
                                "trimmed_correct","gained_after_trim","lost_after_trim"):
                        x[f"{name}_{col}"] = entry[col]
                affected.append(dict(**x, delta_change_pp=change))
            check(len(affected) == 5 and
                  abs(sum(x["delta_change_pp"] for x in affected) - (row["trimmed_delta_pp"] - gap)) < 1e-10,
                  "TRACE whitespace contributions do not sum to the macro change")
            whitespace.extend(affected)
        else:
            bi = tasks.index('binary_alternation')
            row['binary_alternation_delta_pp'] = gaps[bi]
            row['other_nine_delta_pp'] = fmean(gaps[:bi]+gaps[bi+1:])
        summary.append(row)
    results = dict(scores=scores, comparison=by_task, averages=summary, thresholds=list(thresholds(by_task)))
    if bench == "trace":
        results["whitespace"] = whitespace
    return results


def summary(tag, data):
    rows = data["averages"]
    model, bench, tasks, depth = settings(tag)
    name = ("Ouro-1.4B" if model == "ouro" else "Inkling 2 Mini Base") + " × " + bench.upper()
    if tag == "ouro-trace":
        name += " · 原生 SDPA 训练" if native_ouro(tag) else " · PackedOuro 实现对照"
    full = tuple(x['examples'] for x in rows) == GRID
    metric = ("十项 pass@1 的等权平均" if bench == "crg" else "八项原生指标的等权平均（OP）")
    title = "完整十档" if full else f"中间结果，已复核 {len(rows)}/10 档"
    judgments = sum(r["count"] for r in data["scores"])
    models = 2*len(rows)
    check(len(data["scores"]) == models*len(tasks) and judgments == models*(2560 if bench=="crg" else 1683),
          "Unexpected number of judgments")
    lines = [f"# {name}", "", f"**{title}。** 训练和推理均为 d={depth}，seed 101。"
             f"表中报告开发集{metric}，以百分制展示。差值取串行减混合，单位为百分点。"
             f"下表含 {models} 个已复核模型，合计 {judgments:,} 条主评回答与同量独立重放回答，逐题一致。", "",
             "| 暴露量 | 更新步数 | 混合 LoRA | 串行 LoopLoRA | 差值 | 串行高 / 平 / 混合高 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['examples']//1000}k | {r['steps']:,} | {fmt(r['mixed_pct'])} | "
                     f"{fmt(r['sequential_pct'])} | {fmt(r['delta_pp'], True)} | "
                     f"{r['sequential_higher']} / {r['tie']} / {r['mixed_higher']} |")
    if len(rows) >= 2:
        lines += ["", "![两种方法各任务的开发集得分](curves.png)", "",
                  "[混合单图](mixed.png) · [串行单图](sequential.png) · [双图 PDF](curves.pdf) · [双图 SVG](curves.svg)"]
    lines += ["", "混合组每个点来自同一条训练轨迹。串行组每档从底座重新开始，完成全部任务后评测。"
              "单种子对照无法分离训练顺序、容量、优化器切换、损失权重和历史保护的各自影响。", "",
              "[宏平均](averages.csv) · [逐任务与重放摘要](scores.csv) · [贡献与逐项剔除](comparison.csv) · "
              "[首次达到与后续回落](thresholds.csv) · [训练核算](training.csv) · [逐任务标定](calibration.csv) · [首任务重合部分](prefixes.csv)", "",
              "首次达到只在表中已有的档位查找，空白表示尚未观测到。比值为混合预算除以串行预算。"
              "保留零分参照用于校核，不能据此判定学会。", ""]
    by_key = {(r["examples"],r["task"]):r for r in data["comparison"]}
    header = "| 任务 | " + " | ".join(f"{r['examples']//1000}k" for r in rows) + " |"
    for label, field in (("混合 LoRA", "mixed_pct"), ("串行 LoopLoRA", "sequential_pct"),
                         ("逐项差值（百分点）", "delta_pp")):
        lines += [f"## {label}", "", header, "| --- |" + " ---: |"*len(rows)]
        for t in tasks:
            values = [by_key[r['examples'],t][field] for r in rows]
            lines.append(f"| {t.replace('_', ' ')} | " + " | ".join(fmt(v, field == 'delta_pp') for v in values) + " |")
        lines += [""]
    if bench == "trace":
        lines += ["## 去重、格式与小样本检查", "",
                  "主结果使用全部 1,683 个 ID 和原始输出。去重列对两对重复提示各保留较早的一条。"
                  "格式列单独调整四项整串匹配和 ScienceQA 首字符匹配前的空白处理。"
                  "两列均以八项等权计算，只用于观察评分敏感性。NumGLUE-cm 报告原始答对题数。"
                  "[逐任务空白与分差变化](whitespace.csv)列出首字符、答对题数及各项对分差变化的贡献。", "",
                  "| 暴露量 | 主分差 | 去重后分差 | 调整空白后分差 | NumGLUE-cm 混合 | NumGLUE-cm 串行 |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            pair = by_key[r['examples'], 'NumGLUE-cm']
            a,b = (pair['both']+pair[mode+'_only'] for mode in ('mixed','sequential'))
            lines.append(f"| {r['examples']//1000}k | {fmt(r['delta_pp'], True)} | {fmt(r['unique_delta_pp'], True)} | "
                         f"{fmt(r['trimmed_delta_pp'], True)} | {a} / {pair['count']} | {b} / {pair['count']} |")
    else:
        lines += ["## Binary Alternation 与其余九项", "",
                  "按原实验的任务拆分分别计算分差。十项等权宏平均始终使用全部任务。", "",
                  "| 暴露量 | 十项分差 | Binary Alternation 分差 | 其余九项平均分差 |",
                  "| ---: | ---: | ---: | ---: |"]
        for r in rows:
            lines.append(f"| {r['examples']//1000}k | {fmt(r['delta_pp'], True)} | "
                         f"{fmt(r['binary_alternation_delta_pp'], True)} | {fmt(r['other_nine_delta_pp'], True)} |")
    lines += ["", "## 原始回答检查", "",
              "每格为混合 / 串行的题数。首个 token 即 EOS 的回答包含在空字符串中。仅含空白指至少有一个空白字符且无其他字符。"
              "达到上限指未生成 EOS，可能与文本列重叠。保留全部题目和原始计分规则。"
              "逐任务计数见 [scores.csv](scores.csv)。", ""]
    fields = dict(first_eos="首个即 EOS", empty="空字符串", whitespace_only="仅含空白", length_stops="达到上限")
    if bench == "crg":
        fields.update(format_valid="格式有效", correct="正确")
    lines += ["| 暴露量 | " + " | ".join(fields.values()) + " |", "| ---: |" + " ---: |"*len(fields)]
    for row in rows:
        n = row['examples']
        counts = [[sum(x[k] for x in data["scores"] if x["examples"] == n and x['arm'] == arm)
                   for arm in ("mixed", f"cl{n//1000:03d}")] for k in fields]
        lines.append(f"| {n//1000}k | " + " | ".join(f"{a:,} / {b:,}" for a,b in counts) + " |")
    lines += ["", "[实验设置和预算](../../../../docs/studies/peft-scaling-replication/README.md) · "
              "[执行与核验](../../README.md)", ""]
    return "\n".join(lines)


def export(tag, data, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        with (dest/f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            csv_out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            csv_out.writeheader()
            csv_out.writerows(rows)
    (dest/"README.md").write_text(summary(tag, data), encoding="utf-8")


if __name__ == "__main__":
    from .audit import audited_pairs
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=TAGS)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = tables(args.tag, audited_pairs(args.tag, final=args.final))
    dest = args.out or report_dir(args.tag)
    if args.tag == "ouro-trace" and dest.resolve() in {
        (HERE/"report"/k).resolve() for k in ("ouro-trace", "ouro-trace-packed")
    }:
        check(dest.resolve() == report_dir(args.tag).resolve(), "Wrong Ouro output directory")
    export(args.tag, result, dest)
    print(summary(args.tag, result))
