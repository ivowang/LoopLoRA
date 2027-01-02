"""Same-item errors and withheld-coefficient controls, in counts out of 512."""

from argparse import ArgumentParser
import math
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from .frontier_plot import Y, positions
from .role_figures import paint, BLUE, TEAL, MUTED, INK, GRID
from .figures import put
from .equivalence import compute
from .evidence import TABLES
from . import BUDGETS

AMBER = "#D69031"
PLUM = "#83496A"


def panels(peak):
    fig = plt.figure(figsize=(14.5, 8.6))
    tick = max(1, math.ceil(peak / 4))
    if tick >= 10:
        tick = 5 * math.ceil(tick / 5)
    elif tick > 4:
        tick = 2 * math.ceil(tick / 2)
    xmax = 4 * tick
    axes = []
    for j, budget in enumerate(BUDGETS):
        ax = fig.add_axes(
            [0.079 + j * 0.309, 0.16, 0.254, 0.565],
            xlim=(0, xmax * 1.18),
            ylim=(Y[-1] + 0.72, -0.8),
        )
        ax.set_yticks(Y, labels=positions, fontsize=9.8)
        ax.set_xticks([i * tick for i in range(5)])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for idx in (4, 10):
            ax.axhline(0.5 * (Y[idx] + Y[idx - 1]), ls="-", c=GRID, lw=0.8)
        ax.set_title(f"{budget // 1000}k", color=INK, pad=9)
        axes.append(ax)
    return fig, axes, xmax


def bars(data):
    rows = data["equivalence-full"]
    m = {(r["budget"], r["mask"]): r for r in rows}
    fig, axes, maximum = panels(max(r["fixed"] for r in rows))
    colors = BLUE, TEAL, AMBER
    labels = ("每道题任挑仍不同", "同一任务共用的增量", "两个任务共用的增量")
    put(
        fig,
        "按轮切换的对错，能否用一个统一系数复现？",
        "每行 512 题    /    左起依次收紧统一系数的选择范围    /    总长度为两项共用一个系数时，至少有多少题对错不同",
        "四位数字按循环顺序表示每轮用上一阶段（0）或更新后的（1）权重。仅比较第 2 到第 3 项的同一对权重，旧、新任务各 256 题。",
        "统一系数网格为 0、1/8、…、1。读数仅计是否答对，允许事后按题或按任务选择时用到了开发集判定。",
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=t) for c, t in zip(colors, labels, strict=True)],
        loc="upper left",
        bbox_to_anchor=(0.035, 0.853),
        ncol=3,
        frameon=False,
    )
    for ax, b in zip(axes, BUDGETS, strict=True):
        for key, y in zip(positions, Y, strict=True):
            r = m[b, key]
            left = 0
            for field, c in zip(("item", "task_cost", "shared_cost"), colors, strict=True):
                size = r[field]
                ax.barh(y, size, 0.62, left=left, color=c)
                if field == "item" and size > 0.15 * maximum:
                    ax.text(
                        size / 2,
                        y,
                        str(size),
                        color="white",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
                left += size
            ax.text(left + 0.022 * maximum, y, str(left), va="center", color=INK, fontsize=9.6)
    return fig


def control(data):
    rows = data["equivalence-grid"]
    m = {(r["budget"], r["mask"]): r for r in rows}
    fig, axes, maximum = panels(max(r["fixed"] for r in rows))
    put(
        fig,
        "拿掉替换比例相同的统一系数，用其余八档复现",
        "每行 512 题    /    两种待复现配置共用同一组候选系数    /    横轴为最少有多少题的对错无法用同一个系数复现",
        "按轮替换 k 轮，比较它与统一使用 k/4 的两种配置。先从网格删去 k/4，再对两种配置各选与之逐题最接近的一档。",
        "右侧数值为按轮切换减去被删的统一系数，两者最小不一致题数之差。正值表示按轮切换在这个八档网格上更难复现。",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=mkr, ms=7, lw=0, label=t)
            for c, mkr, t in [(PLUM, "D", "按轮切换"), (TEAL, "o", "被删的统一系数")]
        ],
        loc="upper left",
        bbox_to_anchor=(0.035, 0.853),
        ncol=2,
        frameon=False,
    )
    for ax, b in zip(axes, BUDGETS, strict=True):
        for key, y in zip(positions, Y, strict=True):
            score = m[b, key]["fixed"]
            baseline = m[b, f"u{2 * key.count('1')}"]["fixed"]
            ax.plot([score, baseline], [y, y], lw=1.8, color="#B7C6CE", zorder=1)
            ax.scatter([baseline], [y], s=52, color=TEAL, zorder=2)
            ax.scatter(
                [score],
                [y],
                s=24 if score == baseline else 38,
                marker="D",
                color=PLUM,
                zorder=3,
            )
            diff = score - baseline
            ax.text(
                maximum * 1.165,
                y,
                f"{diff:+d}" if diff else "0",
                ha="right",
                va="center",
                fontsize=9.4,
                color=MUTED,
            )
    return fig


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = compute(TABLES, True)
    for fn, label in ((bars, "equivalence"), (control, "equivalence-control")):
        dest = TABLES.parent / "figures" / (label + ".png")
        raw = paint(fn, data)
        if args.check:
            if dest.read_bytes() != raw:
                raise ValueError("Different figure")
        else:
            dest.write_bytes(raw)
