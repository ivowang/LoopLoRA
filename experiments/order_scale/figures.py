"""Visualize the matched scheduling study from verified public summary rows."""

import argparse
from itertools import product
from io import BytesIO
from pathlib import Path

import numpy as np
from experiments.exposure_dynamics.figures import INK, MUTED, TEAL, BLUE, GRID, style
from matplotlib import pyplot as plt, rc_context
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .panels import PUBLIC, INTERNAL, OBJECTIVES, BUDGETS, ARC, MMLU, read_csv
from .compare import MACRO
from .transfer import ART, EXTERNAL

BROWN = "#B65B2B"
PINK = "#AD496D"
LIGHT = "#F0F4F7"
TXT = {
    "math": "数学",
    "code": "代码",
    "if": "指令",
    "mean": "三域均分",
    ARC: "ARC 开发集",
    MMLU: "MMLU-Pro",
}
TARGET = {"sft": "SFT", "rl": "GRPO"}
COLUMNS = (*INTERNAL, MACRO, ARC, MMLU)
# Each pair shares its last domain. Within pair, names follow M, C, I notation.
LINES = ("CIM", "ICM", "MIC", "IMC", "MCI", "CMI", "blocked", "RR", "MIX")
BUDGET_C = ("MCI-MIX", "MCI-RR", "RR-MIX")
MARKERS = ("o", "D", "s")
COLORS = (BROWN, PINK, TEAL)
SURVEYS = {
    "math500": "MATH-500",
    "gsm8k": "GSM8K",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
    "humanevalplus": "HumanEval+",
    "mbppplus": "MBPP+",
    "livecodebench_v6": "LiveCodeBench v6",
    "ifeval": "IFEval",
    "ifbench": "IFBench",
    ART: "ARC-Challenge",
    MMLU: "MMLU-Pro",
}
SIGNED = LinearSegmentedColormap.from_list(
    "gap", ["#9F3C1A", "#DB885E", "#F7E2D5", "#F4F6F7", "#CBE7DE", "#56ABA0", "#126159"]
)


def index(rows, keys):
    d = {tuple(str(row[k]) for k in keys): row for row in rows}
    if len(rows) != len(d):
        raise ValueError("Repeated cells")
    return d


def get(d, key):
    idx = tuple(map(str, key))
    if idx not in d:
        raise ValueError("Missing comparison " + str(idx))
    return d[idx]


def columns(row, *keys):
    x = np.array([float(row[k]) for k in keys])
    if not np.isfinite(x).all():
        raise ValueError("Missing estimates")
    return x


def order_grid(means, effects, obj):
    scores = index(means, ("objective", "budget", "schedule"))
    paired = index(effects, ("objective", "budget", "contrast", "task"))
    data = np.array([columns(get(scores, (obj, 192, o)), *COLUMNS) for o in LINES])
    for i, o in enumerate(LINES[:-1]):
        diff = np.array(
            [
                float(get(paired, (obj, 192, o + "-MIX", k))["difference"])
                for k in COLUMNS
            ]
        )
        if not np.allclose(diff, data[i] - data[-1], rtol=0, atol=3e-6):
            raise ValueError("Inconsistent endpoint difference")
        data[i] = diff
    return data


def budget_data(effects, obj, name):
    d = index(effects, ("objective", "budget", "task", "contrast"))
    x = np.array(
        [
            [
                columns(get(d, (obj, n, name, c)), "difference", "lo", "hi")
                for c in BUDGET_C
            ]
            for n in BUDGETS
        ]
    )
    if (
        not np.allclose(x[:, 0, 0], x[:, 1, 0] + x[:, 2, 0], atol=2e-6, rtol=0)
        or (x[:, :, 1] > x[:, :, 2]).any()
    ):
        raise ValueError("Inconsistent scheduling decomposition")
    return x


def timeline(changes, obj, name):
    d = index(changes, ("objective", "task", "position"))
    x = np.array(
        [
            columns(
                get(d, (obj, name, i)), "own", "after", "gap", "after_lo", "after_hi"
            )
            for i in (1, 2, 3)
        ]
    )
    if (
        not np.allclose(x[:, 0] + x[:, 1], x[:, 2], atol=2e-6, rtol=0)
        or x[-1, 1] != 0
        or (x[:, 3] > x[:, 4]).any()
    ):
        raise ValueError("Inconsistent immediate and final gaps")
    return x


def effects_matrix(rows, obj, names):
    d = index(rows, ("target", "seed", "suite", "contrast"))
    x = np.array(
        [
            [
                columns(get(d, (obj, "all", k, c)), "diff", "lo", "hi")
                for c in ("MCI-MIX", "RR-MIX")
            ]
            for k in names
        ]
    )
    if (x[:, :, 1] > x[:, :, 2]).any():
        raise ValueError("Reversed effect interval")
    return x


def pair_grid(rows, obj, c):
    d = index(rows, ("target", "budget", "suite", "contrast", "readout", "pair"))
    x = np.array(
        [
            columns(
                get(d, (obj, 192, k, c, "score", "all")),
                "matched",
                "between",
                "within",
                "u",
                "lo",
                "hi",
                "same",
                "opposite",
            )
            for k in COLUMNS
        ]
    )
    if not np.allclose(
        x[:, 1] - x[:, 2], x[:, 3], rtol=0, atol=2e-6
    ) or not np.allclose(x[:, 6] - x[:, 7], x[:, 3], rtol=0, atol=2e-6):
        raise ValueError("Different paired decompositions")
    return x


def forecasts(rows, obj):
    d = index(rows, ("target", "suite", "readout", "seed"))
    return np.array(
        [
            columns(get(d, (obj, k, m, "all")), "none", "first", "last", "full")
            for k, m in [*((k, "score") for k in COLUMNS), (MMLU, "A")]
        ]
    )


def frame(title, sub, foot, note, size=(14, 8.6)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(0.042, 0.952, title, fontsize=19, va="top")
    fig.text(0.042, 0.89, sub, color=MUTED, fontsize=11, va="top")
    fig.text(0.042, 0.082, foot, fontsize=10.35, va="top")
    fig.text(0.042, 0.045, note, fontsize=9.85, color=MUTED, va="top")
    return fig


def key(fig, labels, colors=COLORS, markers=MARKERS):
    handles = [
        Line2D([], [], lw=1.8, c=c, marker=m, ms=6, label=t)
        for t, c, m in zip(labels, colors, markers, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.854),
        frameon=False,
        ncol=len(labels),
        fontsize=10.7,
        columnspacing=2.5,
    )


def fmt(x, d=1):
    if round(x, d) == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", "−")


def box(ax, x, y, color, text, weight=False, size=10.7):
    rgb = plt.matplotlib.colors.to_rgb(color)
    textcolor = "white" if np.dot([0.213, 0.715, 0.072], rgb) < 0.51 else INK
    ax.add_patch(Rectangle((x - 0.484, y - 0.475), 0.968, 0.95, fc=color, lw=0))
    ax.text(
        x,
        y,
        text,
        color=textcolor,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold" if weight else "normal",
    )


def order_table(means, effects):
    fig = frame(
        "同样学完三个领域，顺序改变了哪些成绩？",
        "Ouro  ·  每条完整轨迹 2,304 题、192 步。表内为相对 MIX 的分差（百分点），三种子等权。末行单列 MIX 通过率（%）。",
        "M、C、I 依次表示数学、代码、指令。六种分块顺序按最后一域配成三组。RR 单次更新只用一域，MIX 每步混合三域。",
        "绿色表示高于 MIX，橙色表示低于 MIX。两图使用相同色阶，三域均分只包含前三列。ARC 为开发集。",
    )
    data = [order_grid(means, effects, k) for k in OBJECTIVES]
    limit = max(1, max(np.max(np.abs(x[:-1])) for x in data))
    ys = np.array([0, 1, 2.18, 3.18, 4.36, 5.36, 6.68, 7.68, 9.02])
    for j, x in enumerate(data):
        ax = fig.add_axes([0.04 + j * 0.481, 0.161, 0.436, 0.595])
        ax.set(xlim=(-2.04, 5.68), ylim=(9.56, -0.56), xticks=[], yticks=[])
        ax.text(
            -2.0, -1.48, ("SFT", "GRPO")[j], ha="left", fontsize=14, fontweight="bold"
        )
        for i, t in enumerate(("数学", "代码", "指令", "均分", "ARC", "MMLU-Pro")):
            ax.text(
                i + 0.145 * (i >= 4),
                -1.11,
                t,
                ha="center",
                va="center",
                color=MUTED,
                fontsize=9.8 if i == 5 else 10.6,
            )
        for i, (y, row) in enumerate(zip(ys, x, strict=True)):
            if i < 6 and not i % 2:
                ax.text(
                    -2.0,
                    y + 0.5,
                    ("末 M", "末 C", "末 I")[i // 2],
                    ha="left",
                    va="center",
                    color=MUTED,
                    fontsize=10,
                )
            label = "六序均值" if i == 6 else LINES[i]
            ax.text(
                -0.61,
                y,
                label,
                ha="right",
                va="center",
                fontsize=11.0,
                fontweight="bold" if i >= 6 else "normal",
            )
            for k, v in enumerate(row):
                xx = k + 0.145 * (k >= 4)
                box(
                    ax,
                    xx,
                    y,
                    LIGHT if i == 8 else SIGNED(0.5 + v / (2 * limit)),
                    f"{v:.1f}" if i == 8 else fmt(v),
                    k == 3,
                )
    return fig


def schedule_scales(effects):
    fig = frame(
        "分块、轮换与混合的差距随题量怎样变？",
        "Ouro  ·  每域 192、384、768 道不同训练题。三个点依次对应全部领域共 576、1,152、2,304 题。纵轴为前一组减后一组（百分点）。",
        "每档总差等于另外两条曲线对应点之和。竖线为逐题配对的 95% 区间。三域均分按数学、代码、指令等权，分域重采样。",
        "每步 12 题，训练量与更新步数一起改变。MCI 按数学、代码、指令分块，RR 逐步轮换，MIX 同批混合。每列的纵轴单独设置。",
        size=(15.6, 8.2),
    )
    key(fig, ["分块 − 混合", "分块 − 轮换", "轮换 − 混合"])
    for j, k in enumerate((*INTERNAL, MACRO, MMLU)):
        v = np.stack([budget_data(effects, obj, k) for obj in OBJECTIVES])
        width = max(1.0, np.ceil(np.max(abs(v))))
        for i, x in enumerate(v):
            ax = fig.add_axes([0.072 + j * 0.186, 0.49 - 0.342 * i, 0.15, 0.245])
            ax.set(
                xlim=(-0.32, 2.32),
                ylim=(-1.05 * width, 1.05 * width),
                yticks=[-width, -width * 0.5, 0, width * 0.5, width],
                xticks=np.arange(3),
                xticklabels=["576", "1,152", "2,304"],
            )
            ax.tick_params(labelsize=9.5, pad=4)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.axhline(0, c="#839AA6", lw=1)
            if i == 0:
                ax.set_title(TXT[k], fontsize=12)
            if j == 0:
                ax.set_ylabel(
                    ("SFT", "GRPO")[i], fontsize=12.6, weight="bold", labelpad=10
                )
            for g, (c, m) in enumerate(zip(COLORS, MARKERS, strict=True)):
                xx = np.arange(3) + (g - 1) * 0.09
                ax.vlines(xx, x[:, g, 1], x[:, g, 2], lw=1.05, color=c, alpha=0.78)
                ax.plot(
                    xx,
                    x[:, g, 0],
                    color=c,
                    lw=1.8,
                    marker=m,
                    ms=6,
                    mec="white",
                    mew=0.55,
                )
    return fig


def timing(changes):
    fig = frame(
        "同一个领域排在首段、中段或末段，学完以后发生了什么？",
        "Ouro  ·  六种分块顺序，每种位置恰好出现两次。点为答对率与混合训练最终值的差（百分点）。每格使用相同的混合参照。",
        "连线两端之差是训练完其他领域后该域的净变化。排在最后时没有后续训练，两个读数必然一致。",
        "数学、代码、指令各 96 题。两种排列在首段学同一领域时复用相同权重。即时成绩来自不同训练步，不能作为一个模型的总分。",
        size=(13.8, 8.0),
    )
    key(fig, ["刚学完本域", "全部学完"], (BLUE, TEAL), ("o", "s"))
    values = np.array(
        [[timeline(changes, obj, k) for k in INTERNAL] for obj in OBJECTIVES]
    )
    width = max(2, 2 * np.ceil(abs(values[:, :, :, [0, 2]]).max() / 2))
    for i, j in product(range(2), range(3)):
        ax = fig.add_axes([0.103 + j * 0.303, 0.50 - 0.33 * i, 0.248, 0.23])
        ax.set(
            xlim=(-width * 1.1, width * 1.1),
            ylim=(2.5, -0.5),
            yticks=range(3),
            yticklabels=("首段", "中段", "末段"),
            xticks=[-width, -width / 2, 0, width / 2, width],
        )
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, c="#8EA3AE", lw=1.2)
        if i == 0:
            ax.set_title(TXT[INTERNAL[j]], fontsize=12.4, pad=9)
        if j == 0:
            ax.set_ylabel(("SFT", "GRPO")[i], fontsize=12.8, weight="bold", labelpad=12)
        for row, (own, delta, end, *_) in enumerate(values[i, j]):
            ax.plot([own, end], [row - 0.068, row + 0.068], lw=2.2, color="#A9BAC3")
            ax.scatter(own, row - 0.068, color=BLUE, s=74, ec="white", lw=0.7, zorder=3)
            ax.scatter(
                end,
                row + 0.068,
                color=TEAL,
                marker="s",
                s=65,
                ec="white",
                lw=0.7,
                zorder=3,
            )
        ax.tick_params(pad=5, labelsize=10)
    return fig


def transfer(rows):
    fig = frame(
        "开发集的差距延伸到哪些外部任务？",
        "Ouro  ·  2,304 题  ·  完整训练的分块与轮换各自减去 MIX。点和右侧数字为三种子平均差（百分点）。",
        "横线为同一批试题配对重采样的 95% 区间。各项独立计算，未校正多重比较。AIME 两年各 30 题。",
        "数学和代码按原判分程序核验，指令遵循要求整题全部约束通过。选择题只在合法字母内取最高分。各基准分别报告。",
        size=(14.0, 9.3),
    )
    key(fig, ["分块 MCI − MIX", "逐步轮换 RR − MIX"], (BROWN, TEAL), ("o", "s"))
    data = np.stack([effects_matrix(rows, k, list(SURVEYS)) for k in OBJECTIVES])
    width = max(2, 2 * np.ceil(np.max(abs(data)) / 2))
    ys = np.arange(len(SURVEYS)) + 0.29 * np.array(
        [0] * 4 + [1] * 3 + [2] * 2 + [3] * 2
    )
    for i, obj in enumerate(OBJECTIVES):
        ax = fig.add_axes([0.167 + i * 0.438, 0.146, 0.285, 0.592])
        ax.set(
            xlim=(-width * 1.04, width * 1.04),
            ylim=(ys[-1] + 0.55, -0.55),
            yticks=ys,
            yticklabels=list(SURVEYS.values()) if not i else [""] * len(ys),
            xticks=[-width, -width / 2, 0, width / 2, width],
        )
        ax.set_title(TARGET[obj], pad=10, fontsize=13, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.axvline(0, c="#83959E", lw=1.1)
        ax.tick_params(pad=6)
        for j, q in enumerate(ys):
            if j in (4, 7, 9):
                ax.axhline(q - 0.645, color=GRID, lw=1)
            for h, (v, lo, hi) in enumerate(data[i, j]):
                c, m = ((BROWN, "o"), (TEAL, "s"))[h]
                pos = q + (h - 0.5) * 0.34
                ax.plot([lo, hi], [pos, pos], color=c, lw=1.8, solid_capstyle="round")
                ax.scatter(
                    v, pos, color=c, s=43, ec="white", lw=0.6, zorder=3, marker=m
                )
                ax.text(
                    1.17 + h * 0.173,
                    q,
                    fmt(v),
                    color=c,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=10.6,
                )
        for h, name in enumerate(("MCI", "RR")):
            ax.text(
                1.17 + h * 0.173,
                1.04,
                name,
                transform=ax.transAxes,
                ha="right",
                va="center",
                color=(BROWN, TEAL)[h],
                fontsize=10.4,
                fontweight="bold",
            )
    return fig


def order_prediction(rows):
    fig = frame(
        "只知道最后学哪一域，能预测新种子上的顺序差吗？",
        "Ouro  ·  用另外两个训练种子预测被留出种子的六个相对成绩。表内为均方根误差（百分点），越低越好。",
        "比较对象是每个排列与同种子六序均值的差。未知顺序时预测为零。绿色为预测误差降低，橙色为误差升高，颜色按行内基准归一。",
        "留出训练种子，使用相同评测题。训练种子仍共享底座、热身和问题池。末行统计选择 A 的比例，其余行统计答对率。",
        size=(13.4, 7.9),
    )
    for i, obj in enumerate(OBJECTIVES):
        v = forecasts(rows, obj)
        ax = fig.add_axes([0.038 + i * 0.484, 0.161, 0.445, 0.608])
        ax.set(xlim=(-2.82, 3.57), ylim=(6.69, -0.55), xticks=[], yticks=[])
        ax.text(
            -2.78,
            -1.16,
            TARGET[obj],
            fontsize=14,
            weight="bold",
            va="center",
            ha="left",
        )
        for j, k in enumerate(("未知顺序", "只知首域", "只知末域", "完整顺序")):
            ax.text(j, -1.12, k, ha="center", va="center", fontsize=10.8, color=MUTED)
        for j, (row, title) in enumerate(
            zip(v, [*TXT.values(), "MMLU-Pro 选 A"], strict=True)
        ):
            y = j + 0.16 * (j == 6)
            ax.text(-0.67, y, title, ha="right", va="center", fontsize=11.3)
            for h, r in enumerate(row):
                color = SIGNED(
                    0.5
                    + float(np.clip((row[0] - r) / max(1e-7, row[0]), -0.9, 0.9)) * 0.52
                )
                box(ax, h, y, LIGHT if h == 0 else color, f"{r:.2f}", h == 0)
    return fig


def replication(rows):
    fig = frame(
        "同题换了对错，换个种子后还会重现吗？",
        "Ouro  ·  完整预算。左列是同种子下两种调度对错不同的比例（%）。右列是两种子都改判且同向的比例减去反向的比例（百分点）。",
        "只要一个种子下两种调度的对错相同，该题对右列的贡献就是零。右列等于跨种子跨调度的分歧率减去同调度跨种子的分歧率。",
        "各域分别统计，三个种子对取平均。横线为条件于已训练模型的逐题配对 95% 区间。负估计保留原值，两列使用不同横轴。",
        size=(14, 8.7),
    )
    key(fig, ["分块 MCI − MIX", "轮换 RR − MIX"], (BROWN, TEAL), ("o", "s"))
    z = np.stack(
        [[pair_grid(rows, o, k) for k in ("MCI-MIX", "RR-MIX")] for o in OBJECTIVES]
    )
    bounds = [
        (0, max(5, 5 * np.ceil(z[:, :, :, 0].max() / 5))),
        (
            min(-0.5, 0.5 * np.floor(z[:, :, :, 4].min() * 2)),
            max(1, 0.5 * np.ceil(z[:, :, :, 5].max() * 2)),
        ),
    ]
    for i, j in product(range(2), range(2)):
        ax = fig.add_axes([0.139 + j * 0.452, 0.486 - 0.329 * i, 0.345, 0.26])
        low, high = bounds[j]
        offset = (high - low) * 0.04
        ax.set(
            xlim=(low - offset, high + offset),
            ylim=(5.56, -0.56),
            yticks=range(6),
            yticklabels=list(TXT.values()),
        )
        ax.grid(axis="x", color=GRID, lw=0.7)
        if j == 1:
            ax.axvline(0, c="#8799A2", lw=1.2)
        if i == 0:
            ax.set_title(
                ("同种子对错不同率", "跨种子同向与反向之差")[j], fontsize=12.2, pad=8
            )
        if j == 0:
            ax.set_ylabel(("SFT", "GRPO")[i], weight="bold", fontsize=12, labelpad=9)
        for h in range(2):
            c, m = ((BROWN, "o"), (TEAL, "s"))[h]
            for q, a in enumerate(z[i, h]):
                y = q + (h - 0.5) * 0.34
                if j:
                    ax.plot(a[4:6], [y] * 2, color=c, lw=1.6, solid_capstyle="round")
                else:
                    ax.plot([0, a[0]], [y] * 2, color=c, lw=1.8, alpha=0.6)
                ax.scatter(
                    a[3 if j else 0],
                    y,
                    color=c,
                    marker=m,
                    s=34,
                    ec="white",
                    lw=0.55,
                    zorder=4,
                )
        ax.tick_params(pad=5, labelsize=10.2)
    return fig


def branch_arrays(history, directions):
    h = index(history, ("objective", "first", "seed", "start"))
    d = index(directions, ("objective", "first", "task", "readout", "pairs"))
    cells, values = [], []
    for obj in OBJECTIVES:
        for letter, task in zip("MCI", INTERNAL, strict=True):
            r = get(h, (obj, letter, "pooled", 1))
            counts = columns(
                r, "mid1_final1", "mid0_final1", "mid1_final0", "mid0_final0"
            )
            if (
                counts.min() < 0
                or counts.sum() != int(r["n_paths"])
                or counts.sum() != 2 * int(r["n"])
                or counts[1] != int(r["recovered"])
            ):
                raise ValueError("Changed path counts")
            cells.append(counts)
            values.append(
                [
                    columns(
                        get(d, (obj, letter, task, "score", kind)), "net", "lo", "hi"
                    )
                    for kind in ("same", "cross")
                ]
            )
    return np.array(cells), np.array(values)


def branches(history, directions):
    counts, z = branch_arrays(history, directions)
    fig = plt.figure(figsize=(15, 8))
    fig.text(
        0.035, 0.92, "首个领域不再训练后，中途丢掉的正确答案还会回来吗？", fontsize=19
    )
    fig.text(
        0.035,
        0.856,
        "同一首域训练 64 步后分叉，后两域的顺序对调。两条路径各再训练 128 步。每一行只看首个领域的开发题。",
        color=MUTED,
        fontsize=11.4,
    )
    left = fig.add_axes([0.143, 0.218, 0.34, 0.495])
    right = fig.add_axes([0.638, 0.218, 0.32, 0.495])
    palettes = [BLUE, TEAL, "#DA933E", "#993E59"]
    for x, name, c in zip(
        (0.035, 0.139, 0.245, 0.353),
        ("两次都对", "错后恢复", "最后才错", "两次都错"),
        palettes,
        strict=True,
    ):
        fig.text(x, 0.788, "■  " + name, fontsize=10.8, color=c)
    fig.text(0.636, 0.788, "●  同一训练种子", color=BLUE, fontsize=10.8)
    fig.text(0.804, 0.788, "◆  中间和终点换种子", color=BROWN, fontsize=10.8)
    left.set_title("刚学完时答对的路径（%）", loc="left", fontsize=12.5, pad=9)
    left.text(
        1.036,
        1.046,
        "恢复 / 中途错",
        transform=left.transAxes,
        fontsize=10.5,
        color=MUTED,
    )
    right.set_title(
        "全部题上，反超次数减持续领先次数（每百题）", loc="left", fontsize=12.5, pad=9
    )
    left.set(xlim=(0, 100), ylim=(5.5, -0.5), yticks=[], xticks=[0, 25, 50, 75, 100])
    lim = max(1.0, 1.18 * np.abs(z).max())
    right.set(xlim=(-lim, lim), ylim=(5.5, -0.5), yticks=[])
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axhline(2.5, color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10.2)
    right.axvline(0, color="#7D8E96", lw=1.2)
    for y, (count, vals) in enumerate(zip(counts, z, strict=True)):
        left.text(
            -0.05,
            y,
            TARGET[OBJECTIVES[y // 3]] + "   " + TXT[INTERNAL[y % 3]],
            ha="right",
            va="center",
            transform=left.get_yaxis_transform(),
            fontsize=11.5,
        )
        total = count.sum()
        if total:
            start = 0.0
            for v, c in zip(count * 100 / total, palettes, strict=True):
                left.barh(
                    y,
                    v,
                    height=0.62,
                    left=start,
                    color=c,
                    edgecolor="white",
                    linewidth=0.7,
                )
                if v >= 10.8:
                    left.text(
                        start + v / 2,
                        y,
                        f"{v:.1f}",
                        color="white" if c != "#DA933E" else INK,
                        va="center",
                        ha="center",
                        fontsize=10,
                    )
                start += v
        else:
            left.text(50, y, "无起点答对的路径", va="center", ha="center", color=MUTED)
        left.text(
            1.038,
            y,
            f"{count[1]:.0f} / {count[1] + count[3]:.0f}",
            transform=left.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=11.3,
            color=TEAL,
        )
        for (point, lo, hi), off, color, marker in zip(
            vals, (-0.155, 0.155), (BLUE, BROWN), ("o", "D"), strict=True
        ):
            right.plot(
                [lo, hi], [y + off] * 2, color=color, lw=1.8, solid_capstyle="round"
            )
            right.scatter(
                [point],
                [y + off],
                marker=marker,
                s=44,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
    fig.text(
        0.035,
        0.105,
        "左图合并三个种子，每道起始答对的题各有两条路径。中间和终点分别是第 128、192 步。恢复指中间错、终点重新答对。",
        fontsize=10.7,
    )
    fig.text(
        0.035,
        0.049,
        "右图包括起始答错的题。正值表示两次判断中仅一条路径答对且领先方互换的情况更多。平手计零。线段为按题配对的 95% 区间。",
        fontsize=10.3,
        color=MUTED,
    )
    return fig


def make(folder, extra):
    fx = read_csv(folder, "effects")
    yield "order", order_table(read_csv(folder, "means"), fx)
    yield "budget", schedule_scales(fx)
    yield "position", timing(read_csv(folder, "position-effects"))
    yield "order-prediction", order_prediction(read_csv(folder, "order-prediction"))
    yield "replication", replication(read_csv(folder, "seed-replication"))
    yield (
        "branches",
        branches(
            read_csv(folder, "branch-history"), read_csv(folder, "branch-directions")
        ),
    )
    yield "external", transfer(read_csv(extra, "effects"))


def render(folder, extra, check):
    target = folder.parent / "figures"
    with rc_context(style()):
        for name, fig in make(folder, extra):
            f = BytesIO()
            fig.savefig(f, dpi=170)
            plt.close(fig)
            dest = target / (name + ".png")
            if check:
                if dest.read_bytes() != f.getvalue():
                    raise ValueError("Different figure " + name)
            else:
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(f.getvalue())
            print("verified", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=PUBLIC)
    ap.add_argument("--external", type=Path, default=EXTERNAL)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    render(args.folder, args.external, args.check)
