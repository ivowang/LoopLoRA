"""Render the matched-role, shared-update and path figures from public aggregates only."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt, rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from experiments.exposure_dynamics.figures import (
    style,
    INK,
    MUTED,
    TEAL,
    GRID,
    BLUE,
    GOLD,
)
from experiments.order_scale.panels import read_csv
from . import TASKS, BUDGETS
from .evidence import TABLES
from .figures import LABELS, put, RED
from .roles import KEY, NAMES, PHASES, select, expect, validate
from .path_metrics import PARTS
from .path_tables import validate as check_paths

METRICS = {
    "success_pct": "自由生成 · 通过率（百分点）",
    "answer_logp": "正确前缀 · 对数概率（nat / token）",
}
COLORS = [TEAL, RED]
ROLES = ["学习本项时", "随后更新时"]


def paint(f, rows):
    with rc_context(style()):
        fig = f(rows)
        stream = BytesIO()
        fig.savefig(stream, dpi=165, facecolor="white")
        plt.close(fig)
        return stream.getvalue()


def box(fig):
    return fig.subplots(
        2,
        4,
        squeeze=False,
        gridspec_kw=dict(
            left=0.095, right=0.974, bottom=0.175, top=0.737, hspace=0.58, wspace=0.24
        ),
    )


def axis(ax, x, y, tag):
    ax.set_xlim(x)
    ax.set_ylim(y)
    ax.set_yticks(
        [0, 1, 2], [str(k // 1000) + "k" for k in BUDGETS] if tag else [""] * 3
    )
    ax.tick_params(length=0, labelsize=10, pad=5)
    ax.axvline(0, lw=1.1, color=MUTED, zorder=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(axis="x", color=GRID, lw=0.75, zorder=0)
    ax.set_axisbelow(True)


def spans(v):
    array = np.append(np.ravel(v), 0.0)
    expect(np.isfinite(array).all(), "Nonfinite position")
    span = np.ptp(array)
    pad = 0.09 * span if span else 1.0
    return array.min() - pad, array.max() + pad


def legend(fig, names, colors, markers):
    handles = [
        Line2D([], [], ls="none", marker=m, markersize=8, color=c, label=label)
        for label, c, m in zip(names, colors, markers, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, 0.826),
        ncol=len(names),
        frameon=False,
        columnspacing=2,
        handletextpad=0.5,
        fontsize=11,
    )


def placement(rows):
    raw = {}
    for task in TASKS:
        for key in METRICS:
            values = []
            for n in BUDGETS:
                block = []
                for phase in PHASES:
                    r = select(rows, task=task, phase=phase, metric=key, budget=n)
                    lo, v, hi = [
                        float(r[a])
                        for a in ("placement_lo", "placement", "placement_hi")
                    ]
                    expect(
                        abs(float(r["late"]) - float(r["early"]) - v) < 2e-7
                        and hi >= lo,
                        "Wrong placement sign or interval",
                    )
                    block.append((lo, v, hi))
                values.append(block)
            raw[task, key] = np.asarray(values)
    fig = plt.figure(figsize=(15.4, 9.8))
    put(
        fig,
        "相同的题，在学习和后续更新时分别换哪两轮？",
        "固定四轮计算。每个点表示后两轮换新（0011）减前两轮换新（1100）。向右表示后两轮换新时得分较高。",
        "每个点为 256 题的配对差，线段为 95% 逐题重采样区间。各图横轴范围独立，零线表示两种放置得分相同。",
        "同一行的两个点使用同一批题、不同的训练边界。它们的差值区间由同题配对另算。单个训练种子，任务按已有变化选取。",
    )
    legend(fig, ROLES, COLORS, ("o", "s"))
    grid = box(fig)
    for j, (key, unit) in enumerate(METRICS.items()):
        for i, task in enumerate(TASKS):
            ax = grid[j, i]
            v = raw[task, key]
            axis(ax, spans(v), (2.44, -0.44), i == 0)
            ax.set_title(LABELS[task], fontsize=11.7, pad=7)
            for k, color in enumerate(COLORS):
                pos = np.arange(3) + (-0.13 if not k else 0.13)
                lo, center, hi = v[:, k, :].T
                ax.hlines(pos, lo, hi, color=color, lw=1.9)
                ax.scatter(
                    center,
                    pos,
                    color=color,
                    s=48,
                    marker="os"[k],
                    edgecolor="white",
                    lw=0.5,
                    zorder=3,
                )
            if not i:
                ax.set_ylabel(unit, labelpad=11, fontsize=10.5)
    return fig


def coupled(rows):
    # The two sets of items are deliberately unpaired. The projections are identical.
    def series(task, phase, n, metric):
        r = select(rows, task=task, phase=phase, budget=n, metric=metric)
        return np.array(
            [
                [float(r[k + s]) for s in ("_lo", "", "_hi")]
                if k + "_lo" in r
                else [float(r[k])] * 3
                for k in NAMES
            ]
        )

    fig = plt.figure(figsize=(14.6, 9.6))
    put(
        fig,
        "对同一次更新，旧任务和新任务怎样变化？",
        "第 2 → 3 项使用同一对 Q/V。横轴为新学的二进制矩阵，纵轴为已学的二进制交替。越靠右上，两项得分越高。",
        "上排为真实生成，下排为给定标准前缀。横、纵线段各自在对应任务的 256 题内抽样，表示各自 95% 区间。",
        "两项使用不同的题。每格使用四轮相同的掩码设定。中间两种放置均未经专门训练，不能由此选出跨任务通用的放置。",
    )
    colors = [MUTED, TEAL, RED, INK]
    markers = ["D", "o", "s", "^"]
    legend(
        fig,
        [
            s + "  " + m
            for s, m in zip(
                ["全部旧", "前两轮新", "后两轮新", "全部新"], KEY, strict=True
            )
        ],
        colors,
        markers,
    )
    grid = fig.subplots(
        2,
        3,
        squeeze=False,
        gridspec_kw=dict(
            left=0.105, right=0.968, bottom=0.176, top=0.727, hspace=0.48, wspace=0.28
        ),
    )
    for j, key in enumerate(METRICS):
        data = [
            (
                series("binary_matrix", "acquisition", n, key),
                series("binary_alternation", "later", n, key),
            )
            for n in BUDGETS
        ]
        xlim, ylim = map(spans, zip(*data, strict=True))
        for i, (x, y) in enumerate(data):
            ax = grid[j, i]
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.set_axisbelow(True)
            ax.grid(color=GRID, lw=0.8)
            ax.tick_params(length=0, pad=5)
            ax.set_title(f"{BUDGETS[i] // 1000}k", pad=7, fontsize=12)
            for k, c in enumerate(colors):
                ax.hlines(y[k, 1], x[k, 0], x[k, 2], color=c, lw=1.45, zorder=2)
                ax.vlines(x[k, 1], y[k, 0], y[k, 2], color=c, lw=1.45, zorder=2)
                ax.scatter(
                    x[k, 1],
                    y[k, 1],
                    s=100,
                    color=c,
                    marker=markers[k],
                    edgecolor="white",
                    lw=0.8,
                    zorder=3,
                )
            if not i:
                ax.set_ylabel(
                    "旧任务通过率（%）" if not j else "旧任务对数概率", labelpad=8
                )
            if i == 1:
                ax.set_xlabel(
                    "新任务通过率（%）" if not j else "新任务对数概率（nat / token）",
                    labelpad=6,
                )
    return fig


def path_diagram(rows):
    data = {}
    for t in TASKS:
        for p in PHASES:
            block = []
            for b in BUDGETS:
                row = select(rows, phase=p, task=t, budget=b, field="answer")
                v = np.array([float(row[k]) for k in PARTS])
                total = float(row["interaction"])
                expect(abs(v.sum() - total) < 6e-8, "Did not close")
                block.append([*v, total])
            data[t, p] = np.asarray(block)
    fig = plt.figure(figsize=(15.4, 9.8))
    put(
        fig,
        "四轮同时替换，为什么和两次单独替换相加不同？",
        "每行的四项加起来等于黑色菱形。负值表示四轮同时替换时，正确答案的对数概率低于按两次单独变化相加得到的预期。",
        "单位为 nat / token，每题先对答案正文取均值，再对 256 题等权。每个子图使用自己的横轴。零线表示该项无额外变化。",
        "分解依赖加法参照。归一化前的路径项包括模型内部的输入变化、层内计算和前三轮归一化。重新投影项包含有限精度影响。",
    )
    colors = [BLUE, "#9AAAB7", GOLD, RED, INK]
    legend(
        fig,
        ["概率归一化", "重新投影", "末轮 RMSNorm", "归一化前的路径", "总交互"],
        colors,
        "ssssd",
    )
    grid = box(fig)
    for j, p in enumerate(PHASES):
        for i, t in enumerate(TASKS):
            ax = grid[j, i]
            block = data[t, p]
            right = np.maximum(0, block[:, :4])
            left = np.minimum(0, block[:, :4])
            axis(ax, spans([right.sum(1), left.sum(1)]), (2.42, -0.42), not i)
            ax.set_title(LABELS[t], pad=7, fontsize=11.7)
            if not i:
                ax.set_ylabel(ROLES[j], labelpad=11)
            for k, c in enumerate(colors[:4]):
                pos = np.where(
                    block[:, k] >= 0, right[:, :k].sum(1), left[:, :k].sum(1)
                )
                ax.barh(np.arange(3), block[:, k], height=0.39, left=pos, color=c)
            ax.scatter(
                block[:, 4],
                np.arange(3),
                color=INK,
                s=50,
                edgecolor="white",
                lw=0.7,
                marker="D",
                zorder=4,
            )
    return fig


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    validate(args.folder)
    check_paths(args.folder)
    for name, fn, table in (
        ("placement", placement, "roles"),
        ("new-and-old", coupled, "roles"),
        ("nonlinear", path_diagram, "path"),
    ):
        path = args.folder.parent / "figures" / (name + ".png")
        data = paint(fn, read_csv(args.folder, table))
        if args.check:
            expect(path.read_bytes() == data, "Stale figure " + name)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        print("verified", name)
