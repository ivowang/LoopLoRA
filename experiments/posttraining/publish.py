"""Generate typeset stage tables solely from public CSV files."""

import argparse
from .common import atomic
from .formatting import ROOT, one, table, pct, signed
from .records import DEV, PUBLIC

OBJECTIVES = {"sft": "SFT", "rl": "GRPO"}
ORDERS = {"seq": "串行", "mixed": "混合"}
NAMES = dict(zip(DEV, ("数学", "代码", "指令", "ARC-Challenge"), strict=True), dev3="三领域均分")
TASKS = ("起点", "数学", "代码", "指令")
BENCH = dict(
    zip(
        PUBLIC,
        (
            "MATH-500",
            "GSM8K",
            "AIME 2024",
            "AIME 2025",
            "HumanEval+",
            "MBPP+",
            "LiveCodeBench v6 子集",
            "IFEval",
            "IFBench",
            "MMLU-Pro",
            "ARC-Challenge",
        ),
        strict=True,
    )
)


def points(arm):
    return ["start", *[f"{arm}-{s:03d}" for s in (64, 128, 192)]]


def matrix(rows, arm, depth):
    order, obj = arm.split("-")
    out = [
        f"### {OBJECTIVES[obj]} · {ORDERS[order]} · {depth} 轮",
        "",
        "| 步数 | 本窗口 | 数学 | 代码 | 指令 | 三领域均分 | ARC-Challenge |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for j, p in enumerate(points(arm)):
        window = TASKS[j] if j == 0 or order == "seq" else "混合"
        cells = []
        counts = 0
        for suite in DEV:
            item = one(rows, point=p, depth=depth, mode="dev", suite=suite)
            n, success = int(item["n"]), int(item["success"])
            ref = 297 if suite == DEV[-1] else 96
            if n != ref or not 0 <= success <= n or abs(100 * success / n - float(item["score"])) > 1e-7:
                raise ValueError(f"Wrong panel for {p}, {depth}, {suite}")
            if suite in DEV[:3]:
                counts += success
            cells.append(f"{pct(100 * success / n)} ({success})")
        cells.insert(3, pct(100 * counts / 288))
        out.append(f"| {64 * j} | {window} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def stage_page(rows, complete=False):
    seen = {(r["point"], int(r["depth"]), r["suite"]) for r in rows if r["mode"] == "dev"}
    sections = []
    for d in (4, 3, 2, 1):
        parts = []
        for obj in OBJECTIVES:
            arms = [f"{o}-{obj}" for o in ORDERS]
            if all((p, d, k) in seen for a in arms for p in points(a) for k in DEV):
                parts.extend([matrix(rows, arm, d) for arm in arms])
            elif complete:
                raise ValueError(f"Incomplete {obj} at depth {d}")
        if parts:
            sections.extend([f"## {d} 轮读出" + (" · 原生深度" if d == 4 else ""), *parts])
    intro = """# Ouro 三领域开发集的训练阶段与评测成绩

[协议](../ouro-pilot.md) · [逐项观察](observations.md) · [全部计数](tables/evaluations.csv) · [生成脚本](../../../experiments/posttraining/publish.py)

矩阵按推理读出轮数排列。训练一律使用原生四轮。第 0 步是共同热身后的同一套模型，每个读出轮数仅评测一次。每次评测从头生成，三领域采用贪心单答，ARC 在有效字母中单步选择。每列为通过率（%），括号内为通过题数。数学、代码、指令各 96 题，均分按这三项等权计算。ARC-Challenge 为 297 道独立的保留能力开发题。

相邻行间均为 64 次优化、768 次问题暴露。串行训练的这一窗口只含行内标明的一个领域。混合训练在每个窗口内每个领域各用 256 题。每一组的第 192 步累计见过相同的 2,304 道题。未见任务也参与评测。表格仅展示两个顺序都已完成的配对。"""
    return "\n\n".join([intro, *sections]) + "\n"


def save(name, text):
    with atomic(ROOT / (name + ".md")) as path:
        path.write_text(text)


def bounds(row):
    return f"[{signed(row['low'])}, {signed(row['high'])}]"


def paired_line(name, start, a, b, effect):
    counts = [int(x["success"]) for x in (start, a, b)]
    n = int(start["n"])
    win, loss, tie = [int(effect[k]) for k in ("win", "loss", "tie")]
    if (
        n <= 0
        or {n} != {int(x["n"]) for x in (a, b, effect)}
        or min(win, loss, tie) < 0
        or win + loss + tie != n
        or win - loss != counts[1] - counts[2]
        or abs(float(effect["diff"]) - 100 * (win - loss) / n) > 1e-7
        or any(
            abs(float(effect[k]) - float(x["score"])) > 1e-7 for k, x in (("first", a), ("second", b))
        )
    ):
        raise ValueError(f"Inconsistent paired data for {name}")
    scores = []
    for r, count in zip((start, a, b), counts, strict=True):
        if not 0 <= count <= n or abs(float(r["score"]) - 100 * count / n) > 1e-7:
            raise ValueError(f"Inconsistent numerator for {name}")
        scores.append(f"{pct(100 * count / n)} ({count})")
    return (
        f"| {name} | {n:,} | "
        + " | ".join(scores)
        + f" | {signed(effect['diff'])} | {bounds(effect)} | {win} | {loss} |"
    )


def external_page(scores, effects, complete=False):
    have = {(r["point"], r["suite"]) for r in scores if r["mode"] == "external" and int(r["depth"]) == 4}

    def result(point, k):
        return one(scores, point=point, suite=k, depth=4, mode="external")

    def comp(obj, k):
        return one(effects, objective=obj, suite=k, depth=4, mode="external")

    parts = []
    finished = {"start": "共同起点"}
    for obj, display in OBJECTIVES.items():
        seq, mix = f"seq-{obj}-192", f"mixed-{obj}-192"
        if not all((p, k) in have for k in PUBLIC for p in ("start", seq, mix)):
            if complete:
                raise ValueError(f"Incomplete external results for {obj}")
            continue
        finished.update({seq: display + " 串行", mix: display + " 混合"})
        lines = [
            f"## {display} · 串行与混合终点",
            "",
            "| 测试集 | 题数 | 共同起点 | 串行 | 混合 | 分差 | 95% 区间 | 仅串行对 | 仅混合对 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k in PUBLIC:
            lines.append(
                paired_line(BENCH[k], result("start", k), result(seq, k), result(mix, k), comp(obj, k))
            )
        parts.append("\n".join(lines))
    if not parts:
        return None
    if len(parts) == 2:
        lines = [
            "## 两个训练目标的顺序分差之差",
            "",
            "前两列为各自的串行减混合。第三列用 GRPO 的分差减去 SFT 的分差。同一道题的四次判分一起重采样。两种训练目标采用各自的学习率、采样协议和计算量。",
            "",
            "| 测试集 | GRPO 分差 | SFT 分差 | 分差之差 | 95% 区间 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for k in PUBLIC:
            x = comp("rl_gap_minus_sft_gap", k)
            if any(
                abs(float(x[field]) - float(comp(obj, k)["diff"])) > 1e-7
                for field, obj in (("first", "rl"), ("second", "sft"))
            ):
                raise ValueError("Order contrast inconsistency")
            lines.append(
                f"| {BENCH[k]} | {signed(x['first'])} | {signed(x['second'])} | {signed(x['diff'])} | {bounds(x)} |"
            )
        parts.append("\n".join(lines))
    lines = [
        "## 指令遵循的分项结果",
        "",
        "严格和宽松的题目通过率都要求该题全部约束通过。约束级通过率把整个测试集的约束合并计数。截断通过数只统计严格题目通过项。",
        "",
        "| 测试集 | 模型状态 | 严格题目 | 宽松题目 | 严格约束 | 宽松约束 | 截断通过数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ("ifeval", "ifbench"):
        for p, title in finished.items():
            x = result(p, k)
            cells = [pct(x[c]) for c in ("score", "loose", "strict_constraints", "loose_constraints")]
            lines.append(
                f"| {BENCH[k]} | {title} | " + " | ".join(cells) + f" | {x['truncated_passes']} |"
            )
    parts.append("\n".join(lines))
    intro = """# Ouro 原生四轮外部评测

[实验协议](../ouro-pilot.md) · [测试集版本与范围](../public-data.md) · [训练阶段矩阵](stages.md) · [计数和资源](tables/evaluations.csv) · [同题比较](tables/paired-effects.csv)

每项分数为百分制，括号内为通过题数。比较第 192 步的串行和混合终点。分差为串行减混合，单位为百分点。区间来自同一测试集内的 10,000 次逐题配对 bootstrap。固定训练、评测和解码配置，区间不包括重新训练的随机性，未做多重比较校正。两个目标分别在所有套件完整计分后列出。

数学使用答案框。编程要求所有指定测试均通过，LiveCodeBench 为 v6 中 2025 年 1–4 月的 182 题。指令遵循取严格题目级通过率。以上均使用贪心单答，生成上限 1,024 token。MMLU-Pro、ARC-Challenge 按零样本单步合法字母选择，ARC 用完整测试集。各项对应本地提示、解码及判分协议。"""
    return "\n\n".join([intro, *parts]) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    scores = table("evaluations")
    save("stages", stage_page(scores, args.complete))
    if args.complete or (ROOT / "tables" / "paired-effects.csv").is_file():
        if text := external_page(scores, table("paired-effects"), args.complete):
            save("external", text)
