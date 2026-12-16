"""Produce the concise Markdown report and offline, per-answer comparison."""

from decimal import Decimal, ROUND_HALF_UP
import json

from .protocol import HERE, TASKS, inputs, require


def fmt(x, signed=False):
    v = Decimal(str(abs(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ("−" if x < 0 else "+" if signed and x > 0 else "") + str(v)


def markdown(tables, report):
    row = tables.tasks[-1]
    lines = [
        "# 单遍全参训练的开发集结果", "",
        f"第 1,000 步时，串行组答对 {row['seq_f']:,} / 2,560 题，"
        f"pass@1 为 **{fmt(row['seq_f_pct'])}%**。混合组答对 {row['mix_f']:,} / 2,560 题，"
        f"pass@1 为 **{fmt(row['mix_f_pct'])}%**。串行减混合为 "
        f"**{fmt(row['f_gap_pp'], True)} 个百分点**。", "",
        "Ouro-1.4B Base，CRG Algorithmic 十项各 256 道固定开发题，训练与推理固定 d = 4。"
        "两组各用 1,000 个相同整批、16,000 条训练样本和 288,549 个答案与 EOS token。"
        "每条训练样本恰好使用一次。训练种子 101，连续 AdamW，学习率 5 × 10⁻⁶。", "",
        "## 任务完成时与最终成绩", "",
        "A 是一项任务第 100 次更新后立即测该项，F 是全局第 1,000 步统一测十项。"
        "A 的均值来自多个模型时点。变化为 F 减 A，单位为百分点。"
        "每个差值都用原始答对数计算，再单独舍入。", "",
        "| 任务 | 串行 A (%) | 混合 A (%) | 串行 F (%) | 混合 F (%) | 终点差 | 串行变化 | 混合变化 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in tables.tasks:
        t = "宏平均" if r["task"] == "macro" else r["task"]
        keys = ("seq_a_pct", "mix_a_pct", "seq_f_pct", "mix_f_pct",
                "f_gap_pp", "seq_change_pp", "mix_change_pp")
        values = [fmt(r[k], k.endswith("_pp")) for k in keys]
        lines.append(f"| {t} | " + " | ".join(values) + " |")
    lines += [
        "", f"串行 A 为 {row['seq_a']:,} 题，混合 A 为 {row['mix_a']:,} 题，"
        f"相差 {fmt(row['a_gap_pp'], True)} 个百分点。两组的后续变化相差 "
        f"{fmt(row['change_gap_pp'], True)} 个百分点。串行任务结束后还有 0–900 步，"
        "混合任务结束后只有 0–49 步，不能把两者当作等时距的遗忘测量。", "",
        "## 同题配对", "",
        "| 左侧 | 右侧 | 两侧都对 | 仅左侧对 | 仅右侧对 | 两侧都错 |", "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    labels = {"seq_A": "串行 A", "seq_F": "串行 F", "mix_A": "混合 A", "mix_F": "混合 F"}
    for r in tables.pairs:
        if r["task"] == "all":
            lines.append(f"| {labels[r['left']]} | {labels[r['right']]} | {r['both']} | "
                         f"{r['only_left']} | {r['only_right']} | {r['neither']} |")
    lines += [
        "", "## 相同样本量下的十任务宏平均", "",
        "每 100 步在同一套开发题上评测全部任务，包含尚未学习的任务。"
        "两组中途的任务覆盖和监督 token 数随顺序变化。", "",
        "| 全局步 | 样本数 | 串行监督 token | 混合监督 token | 串行 % | 混合 % | 差值（百分点） |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in tables.grid:
        lines.append(f"| {r['step']:,} | {r['examples']:,} | {r['seq_target_tokens']:,} | "
                     f"{r['mix_target_tokens']:,} | {fmt(r['seq_pct'])} | {fmt(r['mix_pct'])} | "
                     f"{fmt(r['gap_pp'], True)} |")
    dev, repeat = report["dev"], report["overlap"]["arms"]["mix"]
    lines += ["", "## 复核与范围", "",
              f"两组共 2,000 次更新、{dev['models']} 个模型时点（含共享底座）和 "
              f"{dev['cells']} 个评测单元。全部 {dev['answers']:,} 条回答从文本重新判分。"
              "另用仓库的原生生成函数独立复跑两组终点，5,120 条回答逐字一致。", "",
              f"本次混合与此前三遍全参实验前 {repeat['identical_batch_prefix']} 批输入相同。"
              "下表比较共同批次中三次全量评测和第 951 步的单项评测。这里的差值为本次单遍混合减此前三遍混合，仅用于数值复核。此前模型与分数不计入本次单遍成绩。", "",
              "| 共同批次内的全局步 | 评测范围 | 题数 | 本次混合答对 | 此前三遍混合答对 | 差值（百分点） |",
              "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in repeat["common_observations"]:
        name = "全十项" if len(r["tasks"]) == len(TASKS) else r["tasks"][0]
        lines.append(f"| {r['step']} | {name} | {r['n']} | {r['single']} | {r['previous']} "
                     f"| {fmt(r['gap_pp'], True)} |")
    lines += ["", "本次只覆盖一个训练种子、任务顺序、底座和深度。各项分数仅描述当前开发集，"
              "无法据此估计跨种子波动或循环深度的影响。测试集留出。", "",
              "[四页报告](results.pdf) · [逐任务](tasks.csv) · [同题配对](pairs.csv) · "
              "[批次表](batches.csv) · [全局进度](grid.csv) · [全部观测](observations.csv) · [审计](audit.json) · "
              "[原始记录](records.zip) · [运行日志](events.zip) · [复现说明](../REPRODUCE.md)", ""]
    return "\n".join(lines)


def html(dest, tables, raw, report):
    questions = {t: [[r["id"], r["prompt"], r["target"]] for r in rows]
                 for t, rows in inputs("dev").items()}
    answers = {f"{a}/{g}/{t}": [[r["prediction"], int(r["correct"]), int(r["format_valid"]),
                                 r["finish_reason"], r["generated_tokens"]] for r in rows]
               for (a, g, t), rows in raw.items()}
    obj = dict(names=TASKS, results=vars(tables), questions=questions, answers=answers, audit=report)
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    template = (HERE/"viewer.html").read_text(encoding="utf-8")
    require(template.count("{{DATA}}") == 1, "Missing payload slot")
    dest.write_text(template.replace("{{DATA}}", payload.replace("<", r"\u003c")), encoding="utf-8")
