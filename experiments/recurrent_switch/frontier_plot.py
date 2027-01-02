"""Acquisition vs retention and matched-dose, paired changes from public tables."""

from argparse import ArgumentParser
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from experiments.exposure_dynamics.figures import INK, MUTED, TEAL, GRID, BLUE
from experiments.order_scale.panels import read_csv
from . import BUDGETS, MASKS
from .evidence import TABLES
from .figures import put, RED
from .frontier_math import GRID as UNIFORM
from .frontier_report import public
from .role_figures import paint

positions = sorted(MASKS[1:15], key=lambda k: (k.count("1"), -int(k, 2)))
palette = {1: BLUE, 2: RED, 3: TEAL}
Y = np.arange(14) + np.repeat([0, 0.55, 1.1], [4, 6, 4])


def efficient(points):
    """Northeast edge of the convex hull. Input in plot coordinates (x, y)."""
    candidates = []
    for p in sorted(map(tuple, points), reverse=True):
        if not candidates or p[1] > candidates[-1][1]:
            candidates.append(p)
    result = []
    for c in reversed(candidates):
        while len(result) > 1:
            a, b = result[-2:]
            if (b[0] - a[0]) * (c[1] - b[1]) < (b[1] - a[1]) * (c[0] - b[0]):
                break
            result.pop()
        result.append(c)
    return np.array(result)


def lookup(data, k, n):
    return {r[k]: r for r in data if int(r["budget"]) == n}


def cloud(pair):
    scores, masks = pair
    fig = plt.figure(figsize=(13.3, 10.1))
    put(
        fig,
        "切换轮次能达到哪些学习与保留组合？",
        "Ouro  ·  CRG 第 2 → 3 项  ·  每项 256 题  ·  右上方表示刚学的矩阵题和先前的交替题均答对更多",
        "下排表示逐轮切换相对九个统一系数的最大加权优势。正值表示存在一种任务权重使该位置占优。横线为同时 95% 题目区间。",
        "掩码从左至右对应第 1 到第 4 轮。1 使用更新后权重。灰区表示至少一种统一系数或其随机混合在两项上都能达到的分数。",
    )
    handles = [
        Line2D(
            [], [], ls="none", marker="o", ms=7, color=palette[t], label=f"换 {t} 轮"
        )
        for t in (1, 2, 3)
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="-",
            marker="D",
            ms=5,
            lw=1.4,
            markerfacecolor="white",
            color=INK,
            label="九个统一系数及随机混合的上边界",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.034, 0.856),
        frameon=False,
        ncol=4,
        fontsize=10.5,
    )
    low = min(float(r["low"]) for r in masks)
    high = max(float(r["high"]) for r in masks)
    for j, n in enumerate(BUDGETS):
        pts = lookup(scores, "policy", n)
        data = lookup(masks, "mask", n)
        x = 0.092 + j * 0.306
        ax = fig.add_axes([x, 0.534, 0.267, 0.238])

        def xy(k):
            return (float(pts[k]["new_pct"]), float(pts[k]["old_pct"]))

        ax.set_title(f"{n // 1000}k", loc="left", fontsize=13, pad=7)
        ref = np.array([xy(k) for k in UNIFORM])
        hull = efficient(ref)
        ax.fill_between(
            np.r_[0, hull[:, 0]], np.r_[hull[0, 1], hull[:, 1]], 0, color="#EEF1F3"
        )
        ax.plot(*hull.T, lw=1.5, color=INK, zorder=2)
        ax.scatter(
            *ref.T, marker="D", s=29, facecolor="white", edgecolor=INK, lw=1.1, zorder=3
        )
        for k in positions:
            ax.scatter(
                *xy(k),
                s=41,
                facecolor=palette[k.count("1")],
                edgecolor="white",
                lw=0.6,
                zorder=4,
            )
        ax.set(xlim=(-4, 104), ylim=(-4, 104), xlabel="新任务通过率（%）")
        if j == 0:
            ax.set_ylabel("旧任务通过率（%）")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(length=0, labelsize=9)
        ax.grid(color=GRID, lw=0.7, alpha=0.75)
        ax.set_axisbelow(True)

        bx = fig.add_axes([x, 0.156, 0.267, 0.282])
        bx.axvline(0, color=MUTED, lw=1)
        bx.set_axisbelow(True)
        bx.grid(axis="x", color=GRID, lw=0.6)
        for y, k in zip(Y, positions, strict=True):
            color = palette[k.count("1")]
            g, left, right = [float(data[k][q]) for q in ("gap", "low", "high")]
            bx.hlines(y, left, right, color=color, lw=1.2)
            bx.scatter(g, y, facecolor=color, edgecolor="white", lw=0.6, s=33, zorder=4)
        bx.set_ylim(Y[-1] + 0.55, -0.55)
        bx.set_xlim(low - 1, high + 1)
        bx.tick_params(length=0, labelsize=9)
        bx.set_yticks(
            Y, positions if j == 0 else [""] * 14, fontfamily="DejaVu Sans Mono"
        )
        bx.set_xlabel("最大加权优势（百分点）", labelpad=5)
        bx.xaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig


def constant(masks):
    fig = plt.figure(figsize=(13.5, 8.9))
    put(
        fig,
        "四轮的更新系数之和相同时，集中在哪几轮更有利？",
        "每格为改变位置后新增答对题数和丢掉的正确题数，颜色按净变化。两任务各 256 题，逐题对照。",
        "对照在每轮都用相同的更新系数，分别为 1/4、1/2、3/4。粗框标出任务净差的同时 95% 题目区间未覆盖零的格子。",
        "左列为更新前已训练的二进制交替，右列为刚训练的二进制矩阵。净变化按逐轮切换减统一系数计算。",
    )
    extent = max(
        1,
        max(
            abs(int(r[k + "_gain"]) - int(r[k + "_loss"]))
            for r in masks
            for k in ("old", "new")
        ),
    )
    cmap = LinearSegmentedColormap.from_list("turnover", [RED, "#F7F8FA", TEAL])
    norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
    for j, n in enumerate(BUDGETS):
        a = fig.add_axes([0.128 + j * 0.282, 0.164, 0.257, 0.605])
        a.set_xlim(0, 2)
        a.set_ylim(Y[-1] + 0.5, -0.5)
        a.set_title(f"{n // 1000}k", pad=33, fontsize=14)
        a.tick_params(length=0, pad=6)
        a.set_xticks([0.5, 1.5], ["旧任务", "新任务"])
        a.xaxis.tick_top()
        a.set_yticks(
            Y, positions if j == 0 else [""] * 14, fontfamily="DejaVu Sans Mono"
        )
        d = lookup(masks, "mask", n)
        for y, k in zip(Y, positions, strict=True):
            row = d[k]
            for i, t in enumerate(("old", "new")):
                gain, loss = int(row[t + "_gain"]), int(row[t + "_loss"])
                hit = float(row[t + "_low"]) > 0 or float(row[t + "_high"]) < 0
                a.add_patch(
                    Rectangle(
                        (i + 0.01, y - 0.47),
                        0.98,
                        0.94,
                        facecolor=cmap(norm(gain - loss)),
                        edgecolor=INK if hit else "none",
                        lw=1.25,
                    )
                )
                a.text(
                    i + 0.5,
                    y,
                    f"+{gain}   −{loss}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if abs(gain - loss) > 0.63 * extent else INK,
                )
        if j == 0:
            for i, h in enumerate((1.5, 7.05, 12.6)):
                a.text(
                    -0.69,
                    h,
                    f"{i + 1}/4",
                    va="center",
                    ha="center",
                    fontsize=11,
                    color=palette[i + 1],
                )
    c = fig.add_axes([0.744, 0.909, 0.220, 0.012])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=c,
        orientation="horizontal",
        ticks=[-extent, 0, extent],
    ).outline.set_visible(False)
    c.tick_params(length=0, labelsize=9)
    c.set_title("净增加答对题数", fontsize=9.5)
    return fig


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    public(TABLES)
    mask = read_csv(TABLES, "frontier-masks")
    scores = read_csv(TABLES, "frontier-scores")
    for name, f, v in (
        ("frontier", cloud, (scores, mask)),
        ("same-dose", constant, mask),
    ):
        raw = paint(f, v)
        path = TABLES.parent / "figures" / (name + ".png")
        if args.check:
            if path.read_bytes() != raw:
                raise ValueError("Stale: " + name)
        else:
            path.write_bytes(raw)
        print(name)
