"""Chinese summary and one self-contained HTML document from audited dev answers."""

from decimal import Decimal, ROUND_HALF_UP
import json

from .protocol import ARMS, HERE, TASKS
from .tables import TOTAL

NAMES = {"s": "串行 LoRA", "o": "串行 LoopLoRA", "m": "混合 LoRA"}


def fmt(x, signed=False):
    if x == "":
        return "—"
    d = Decimal(str(x)).quantize(Decimal(".01"), ROUND_HALF_UP)
    return ("+" if signed and d > 0 else "") + f"{d:.2f}".replace("-", "−")


def first_difference(label, step):
    return (label+"在共同区间内未见差异" if step is None else f"{label}首次差异出现在第 {step} 步")


def repeatability(audit):
    if not audit.get("diagnostics"):
        return []
    original, strict = (audit["diagnostics"][k]["batches"]["5"] for k in ("default", "strict"))
    return ["另外固定 m1 第 300 步的权重，使用第 5 批样本，每种计算设置在两张卡上各重复反传 4 次，每次恢复随机状态。"
            f'默认设置下有 {original["distinct_ce"]} 种前向损失、{original["distinct_gradients"]} 种梯度摘要，'
            f'开启确定性设置后有 {strict["distinct_gradients"]} 种梯度摘要。'
            "检查只计算梯度，无优化器更新。该权重比首次观测到差异的时点晚，无法识别导致整个终点差距的具体算子。", ""]


def markdown(tables, audit):
    out = ["# 六组 PEFT 的开发集结果", "",
           "Ouro-1.4B Base，训练和推理固定 d = 4，种子 101。每个终点评测相同的 2,560 道 CRG 开发题。每项 256 题，十项等权。每组均报告预定数据量用尽时的模型。", "",
           "## 终点与同一任务刚学完时的得分", "",
           "| 遍数 | 方法 | 任务刚学完 A | 最终 F | F − A（百分点） | 终点答对 | 后来答对 | 后来答错 |",
           "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in tables.summary:
        out.append(f'| {r["epochs"]} | {NAMES[r["arm"][0]]} | {fmt(r["A_pct"])}% | {fmt(r["F_pct"])}% | '
                   f'{fmt(r["F_minus_A_pp"], True)} | {r["F_correct"]:,} | {r["gained"]} | {r["lost"]} |')
    out += ["", "A 在每项任务的最后一次更新后立即测该项，再对十项取平均。F 用每组的一个终点模型同时评测全部任务。后来答对、后来答错分别统计从 A 到 F 的错转对、对转错。同题配对，F 减 A 的答对题数等于错转对减去对转错。", "",
            "## 同题对照", "",
            "| 左组 | 右组 | F 差（百分点） | 答对净差 | 仅左组答对 | 仅右组答对 | 任务较高 / 持平 / 较低 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in tables.pairs:
        if r["task"] != "all":
            continue
        def label(k):
            return NAMES[r[k][0]] + " ×" + r[k][1]
        out.append(f'| {label("left")} | {label("right")} | {fmt(r["F_delta_pp"], True)} | '
                   f'{r["F_delta_correct"]:+} | {r["left_only"]} | {r["right_only"]} | '
                   f'{r["tasks_higher"]} / {r["tasks_equal"]} / {r["tasks_lower"]} |')
    out += ["", "所有差值按左减右计算，表内各项由原始计数单独舍入。末三行比较同一方法的两次独立运行。", "",
            "## 十项任务的即时与最终 pass@1（%）", "",
            "每格按即时 A / 最终 F 排列。即时分取该任务的最后一批更新之后，最终分取全部任务训练完成之后。"
            "本实验的混合组在整批之间切换任务，保留每项最后一批后的评测。", "",
            "| 任务 | 串行 LoRA ×1 | 串行 LoopLoRA ×1 | 混合 LoRA ×1 | 串行 LoRA ×3 | 串行 LoopLoRA ×3 | 混合 LoRA ×3 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    indexed = {(r["arm"], r["task"]): r for r in tables.tasks}
    for task in TASKS:
        values = [" / ".join(fmt(indexed[a, task][k]) for k in ("A_pct","F_pct")) for a in ARMS]
        out.append(f"| `{task}` | " + " | ".join(values)+" |")
    out += ["", "![训练进度与逐任务终点](curves.png)", "", "## 任务内等量暴露", "",
            "| 每项遍数 | 方法 | 第 100 批后 | 第 200 批后 | 第 300 批后 | 最终 F |",
            "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in tables.summary:
        out.append(f'| {r["epochs"]} | {NAMES[r["arm"][0]]} | ' +
                   " | ".join(fmt(r[f"local_{i}_pct"])+("%" if i <= r["epochs"] else "") for i in (1, 2, 3))+
                   f' | {fmt(r["F_pct"])}% |')
    out += ["", "每个单元汇集了十个任务各自达到指定批数时的得分。同一档内，两条串行轨迹在第一个任务的批次和训练条件相同。任务结束后才首次应用历史保护。", "",
            "## 共用批次区间的数值检查", "",
            "| 组别 | 全局步 | 左组答对 | 右组答对 | 输出文本不同 | 正误不同 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in tables.prefix:
        out.append(f'| {r["left"]} / {r["right"]} | {r["step"]} | {r["left_correct"]} | '
                   f'{r["right_correct"]} | {r["texts_differ"]} | {r["scores_differ"]} |')
    common = audit["prefixes"]["m1_m3"]
    out += ["", f'两组混合 LoRA（m1 / m3）初始化相同，前 {common["length"]} 个批次完全相同。'
            + first_difference("梯度范数", common["first_difference_grad_norm"]) + "，"
            + first_difference("交叉熵", common["first_difference_ce"])
            + "。单遍和三遍均独立训练，跨遍数的差值可能同时包含重跑波动。", "",
            *repeatability(audit), "## 解释边界", "",
            "- 串行 LoRA 和混合 LoRA 均全程使用同一组 rank 8 因子和同一个 AdamW。该对照对齐每批样本、每任务顺序和训练量。混训采用任务间整批交错。",
            "- 串行 LoopLoRA 每项新增一组 rank 8 因子。与串行 LoRA 相比，累计容量、优化器切换和多读出 Fisher 同时改变，无法将结果单独归因于 Fisher。",
            "- 任务刚学完到训练终点，串行组剩余 0–900 或 0–2,700 步，混合组剩余 0–49 或 0–22 步。F − A 只描述这些实际间隔下的变化。",
            "- 结果来自单个数据顺序和训练种子，只有一个模型与一个深度。没有推断跨种子稳健性、循环深度效应或混训之外场景的优劣。", "",
            "## 复核与数据", "",
            f'核对 {audit["steps"]:,} 步更新，含公共底座共 {audit["checkpoints"]} 个观测时点。'
            f'从原始回答重判 {audit["dev"]["generations"]:,} 条开发集预测，'
            f'另用独立权重合并和原仓库生成入口复算 {audit["dev"]["replayed_texts"]:,} 条终点输出，文本完全一致。', "",
            "[六组汇总](summary.csv) · [任务明细](tasks.csv) · [同题配对](pairs.csv) · [全局进度](grid.csv) · "
            "[任务内进度](local.csv) · [全部观测](observations.csv) · [共同批次](prefix.csv) · "
            "[原始凭据](records.zip) · [核验摘要](audit.json) · [复现方法](../REPRODUCE.md)", ""]
    return "\n".join(out)


def html(tables, audit, answers, dev):
    payload = dict(arms=list(ARMS), names=NAMES, taskNames=list(TASKS), n=TOTAL, audit=audit,
                   **vars(tables),
                   q={t: [[row["id"], row["prompt"], row["target"]] for row in rows]
                      for t, rows in dev.items()},
                   answers={f"{a}/{g}/{t}": rows for (a, g, t), rows in answers.items()})
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Keep decoded text as text, including literal closing tags or markup in outputs.
    safe = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (HERE/"viewer.html").read_text(encoding="utf-8").replace("@@PAYLOAD@@", safe)
