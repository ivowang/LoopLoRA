"""Plot asymmetric letter changes without reproducing any prompts."""

import argparse
from io import BytesIO
import csv

from experiments.exposure_dynamics.figures import style, INK, BLUE, MUTED, GRID, TEAL
import matplotlib as mpl
from matplotlib.patches import Patch
from matplotlib import pyplot as plt
from .transitions import FOLDER, DOC, tables, directions

RED = "#BC523F"
GOLD = "#C67D24"


def figure(items):
    rows = directions(items)
    totals, _ = tables(items, True)
    fig = plt.figure(figsize=(12, 6.3))
    fig.text(
        0.041,
        0.95,
        "换了答案，得分也一定会变吗？",
        fontsize=18,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.041,
        0.881,
        "Ouro   /   MMLU-Pro 原序 12,032 题   /   种子 101   /   第四轮   /   固定归约   /   两组均用相同提示",
        fontsize=10.5,
        va="top",
        color=MUTED,
    )
    fig.text(
        0.041,
        0.79,
        "同一道题，从混合模型的选择看到串行模型的选择",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.665, 0.79, "至少有多少题无法复现串行所选字母", fontsize=12, fontweight="bold"
    )
    fig.legend(
        handles=[
            Patch(color=c, label=s)
            for c, s in ((RED, "仅混合正确"), (BLUE, "仅串行正确"))
        ],
        loc="upper right",
        bbox_to_anchor=(0.974, 0.97),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.text(
        0.041,
        0.737,
        "按两个模型选择的字母分组，左右柱长分别为独对题数",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.665, 0.737, "对每个字母的分数加上与题目无关的常数", color=MUTED, fontsize=10
    )
    for i, obj in enumerate(("sft", "rl")):
        y = 0.493 - 0.315 * i

        def keep(r):
            return (r["readout"], r["scope"], r["comparison"]) == ("fixed", "all", obj)

        g = [r for r in rows if keep(r)]
        (one,) = [r for r in totals if keep(r)]
        hits = sum(x["new_only"] for x in g)
        misses = sum(x["old_only"] for x in g)
        name = "SFT" if i == 0 else "GRPO"
        fig.text(0.041, y + 0.165, name, fontsize=13, fontweight="bold")
        fig.text(
            0.13,
            y + 0.165,
            f"串行多答对 {hits} 题，少答对 {misses} 题，净差 {hits - misses:+d} 题",
            fontsize=10.4,
        )
        ax = fig.add_axes([0.15, y - 0.037, 0.455, 0.166])
        ax.set_xlim(-775, 215)
        ax.set_ylim(2.6, -0.6)
        ax.axvline(0, color="#8098A6", lw=0.9)
        ax.set_xticks(
            [-600, -400, -200, 0, 200],
            ["600", "400", "200", "0", "200"] if i else [""] * 5,
            fontsize=9,
        )
        ax.set_yticks(
            [0, 1, 2],
            ["其他改选 A", "从 A 改选其他", "非 A 之间变化"],
            color=INK,
            fontsize=10,
        )
        ax.tick_params(length=0)
        ax.grid(axis="x", lw=0.6, color=GRID, zorder=0)
        for j, r in enumerate(g):
            for mult, c, k in ((-1, RED, "old_only"), (1, BLUE, "new_only")):
                n = r[k]
                ax.barh(j, n * mult, color=c, height=0.54, zorder=2)
                ax.text(
                    mult * (n + 11),
                    j,
                    str(n),
                    va="center",
                    ha="right" if mult < 0 else "left",
                    fontsize=9.8,
                    color=c,
                    fontweight="bold",
                )
        for j, (desc, n, lo) in enumerate(
            [
                ("全部改选", one["changed"], one["outside"]),
                ("对错不同的题", one["flips"], one["outside_flips"]),
            ]
        ):
            yy = y + 0.084 - 0.107 * j
            fig.text(0.665, yy + 0.033, desc, fontsize=10)
            fig.text(
                0.953,
                yy + 0.033,
                f"{lo:,} / {n:,}    {100 * lo / n:.1f}%",
                ha="right",
                fontsize=10.5,
                fontweight="bold",
                color=TEAL,
            )
            band = fig.add_axes([0.665, yy - 0.002, 0.288, 0.02])
            band.set(xlim=(0, 100), ylim=(0, 1))
            band.barh(0.5, 100, height=0.9, color=GRID)
            band.barh(0.5, 100 * lo / n, height=0.9, color=TEAL)
            band.axis("off")
    fig.add_artist(
        mpl.lines.Line2D(
            [0.635, 0.635], [0.134, 0.766], color=GRID, lw=1, transform=fig.transFigure
        )
    )
    fig.text(
        0.041,
        0.036,
        "左图只计对错不同的题。右图两行都要求选中同一具体字母，在每种选项数内分别求下界。百分比与净分差的占比无关。",
        fontsize=9.6,
        color=MUTED,
    )
    return fig


def run(check):
    with (FOLDER / "pilot-letter-counts.csv").open() as f:
        rows = list(csv.DictReader(f))
    with mpl.rc_context(style()):
        fig = figure(rows)
        b = BytesIO()
        fig.savefig(b, dpi=170, format="png", facecolor="white")
        plt.close(fig)
    dest = DOC / "figures/pilot-directions.png"
    if check:
        if b.getvalue() != dest.read_bytes():
            raise ValueError("Different rendering")
    else:
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(b.getvalue())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
