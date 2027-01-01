"""Generate typeset stage tables solely from public CSV files."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from .common import atomic
from .figures import ROOT, one, table
from .records import DEV

OBJECTIVES = {"sft": "SFT", "rl": "GRPO"}
ORDERS = {"seq": "串行", "mixed": "混合"}
NAMES = dict(zip(DEV, ("数学", "代码", "指令", "ARC-Challenge"), strict=True), dev3="三领域均分")
TASKS = ("起点", "数学", "代码", "指令")


def pct(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def signed(x):
    v = pct(abs(float(x)))
    return v if v == "0.00" else ("+" if float(x) > 0 else "−") + v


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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    save("stages", stage_page(table("evaluations"), args.complete))
