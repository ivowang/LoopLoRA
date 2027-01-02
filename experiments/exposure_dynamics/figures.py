"""从公开计数重绘三幅图。"""

from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from .schema import BUDGETS, METHODS, TASKS, require

INK = "#183449"
MUTED = "#506779"
GRID = "#DFE7EB"
BLUE = "#22699C"
GOLD = "#DB913A"
TEAL = "#14756F"


def style():
    paths = {Path(f).name: f for f in font_manager.findSystemFonts()}
    choices = (
        "DroidSansFallbackFull.ttf",
        "NotoSansCJK-Regular.ttc",
        "SourceHanSansSC-Regular.otf",
        "PingFang.ttc",
        "msyh.ttc",
    )
    for name in choices:
        if name in paths:
            font_manager.fontManager.addfont(paths[name])
            family = font_manager.FontProperties(fname=paths[name]).get_name()
            break
    else:
        raise ValueError("绘图需要中文字体。可安装 Droid Sans Fallback 或用 --no-plots 只重算数据")
    return {
        "font.family": ["DejaVu Sans", family],
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "axes.grid": False,
        "figure.facecolor": "white",
    }


def heading(fig, title, caption):
    fig.text(0.045, 0.955, title, fontsize=17, va="top")
    fig.text(0.045, 0.89, caption, color=MUTED, va="top", fontsize=10.5)


def key(fig, labels):
    fig.legend(
        handles=[Patch(facecolor=c, label=t) for c, t in labels],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.97),
        frameon=False,
        ncol=2,
        fontsize=10.5,
    )


def disagreements(tables):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), gridspec_kw={"height_ratios": [1.6, 1]})
    fig.subplots_adjust(left=0.089, right=0.98, top=0.77, bottom=0.13, wspace=0.13, hspace=0.18)
    heading(
        fig,
        "混合与串行各自独对的题，串行刚学完时答对了多少？",
        "Ouro × CRG    前九项共 2,304 题    上排为混合对、串行错，下排为串行对、混合错。柱顶标注各自总数。",
    )
    key(fig, [(BLUE, "串行即时对"), (GOLD, "串行即时错")])
    x = np.arange(len(BUDGETS))
    for j, (arm, label) in enumerate(zip(METHODS, ("普通串行 LoRA", "静态 InfLoRA"))):
        rows = [r for r in tables["endpoints"] if r["task"] == "first9" and r["method"] == arm]
        axes[0, j].set_title(label, pad=10, fontsize=12)
        for i, (side, title, limit, step) in enumerate(
            [("mixed_only", "混合独对（题）", 900, 200), ("serial_only", "串行独对（题）", 260, 50)]
        ):
            ax = axes[i, j]
            hits = np.array([r[side + "_i1"] for r in rows])
            misses = np.array([r[side + "_i0"] for r in rows])
            ax.bar(x, hits, width=0.66, color=BLUE)
            ax.bar(x, misses, width=0.66, bottom=hits, color=GOLD)
            for xx, total in enumerate(hits + misses):
                ax.annotate(
                    str(total),
                    (xx, total),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                )
                for n, bottom, color in ((hits[xx], 0, "white"), (misses[xx], hits[xx], "#273744")):
                    if n >= limit * (0.085 if not i else 0.14):
                        ax.text(xx, bottom + n / 2, str(n), ha="center", va="center", color=color, fontsize=9)
            ax.axhline(0, lw=1, color=MUTED)
            ax.set_ylim(0, limit)
            ax.set_yticks(np.arange(0, limit, step))
            ax.grid(axis="y", color=GRID, lw=0.8)
            if j == 0:
                ax.set_ylabel(title, labelpad=8)
            ax.set_xticks(x, [str(b // 1000) for b in BUDGETS] if i else [])
            ax.set_xlim(-0.6, 8.6)
    fig.text(0.53, 0.046, "完整训练预算（千次样本暴露）", ha="center", color=MUTED)
    return fig


def signed(x):
    return f"{x:+d}".replace("-", "−") if x else "0"


def decomposition(tables):
    rows = [
        r
        for r in tables["matched"]
        if r["left_method"] == r["right_method"] == "plain" and r["task"] == "first9"
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.18, right=0.96, top=0.75, bottom=0.12, wspace=0.25)
    heading(
        fig,
        "增加预算后，多丢的题来自哪里？",
        "普通串行 LoRA    前九项    后一档减前一档    左图两项相加等于丢题总数变化。右图以两档共同即时正确的题为分母。",
    )
    key(fig, [(BLUE, "共同题上丢题数变化"), (GOLD, "进入减退出的丢题数")])
    y = np.arange(len(rows), dtype=float)
    y[-1] += 0.42
    for ax in (left, right):
        ax.set_ylim(y[-1] + 0.55, -0.55)
        ax.axvline(0, color=MUTED, lw=0.9, zorder=0.8)
        ax.axhline(7.72, color=GRID, lw=1.25)
        ax.grid(axis="x", color=GRID, lw=0.75)
    left.set_yticks(
        y, [f"{r['left_budget'] // 1000} → {r['right_budget'] // 1000}   ({r['shared']:,})" for r in rows]
    )
    left.tick_params(axis="y", pad=13)
    left.text(-0.35, 1.045, "预算 k（共同题数）", transform=left.transAxes, fontsize=10, color=MUTED)
    left.set_xlim(-105, 248)
    left.set_title("丢题数变化（题）", pad=13, fontsize=12)
    for offset, label, color in [(-0.16, "shared_delta", BLUE), (0.16, "turnover_delta", GOLD)]:
        values = [r[label] for r in rows]
        left.barh(y + offset, values, height=0.29, color=color)
        for yy, n in zip(y + offset, values):
            left.text(
                n + (5 if n >= 0 else -5),
                yy,
                signed(n),
                fontsize=9.5,
                va="center",
                ha="left" if n >= 0 else "right",
            )
    right.set_yticks([])
    right.set_xlim(-26, 21)
    right.set_title("共同题丢题率之差与 95% 配对区间（百分点）", pad=13, fontsize=11.5)
    for yy, r in zip(y, rows):
        val, lo, hi = r["shared_delta_pp"], r["shared_low"], r["shared_high"]
        right.hlines(yy, lo, hi, lw=2, color=TEAL)
        right.scatter(val, yy, s=48, color=TEAL, zorder=3)
        before = hi < 0 and lo >= -20
        right.text(
            lo - 1 if before else hi + 1,
            yy,
            f"{val:+.1f}".replace("-", "−"),
            ha="right" if before else "left",
            va="center",
            fontsize=9.5,
        )
    fig.text(
        0.045, 0.035, "最后一行跨越多档预算。区间固定任务与共同题数，在各任务内重抽配对题目。", color=MUTED
    )
    return fig


def exits(tables):
    selected = {
        (r["task"], r["stage"]): r
        for r in tables["stages"]
        if r["method"] == "plain" and r["budget"] == 256000
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    fig.subplots_adjust(left=0.223, right=0.965, top=0.735, bottom=0.19, wspace=0.12)
    heading(
        fig,
        "最终丢掉的题，第一次和最后一次转错在哪个阶段？",
        "普通串行 LoRA    256k    两图各计同一批 770 题。每格按原任务和新学完的任务分组，空白处还没有可比较的旧题。",
    )
    palette = LinearSegmentedColormap.from_list("counts", ["#EDF4F7", "#80BBC0", "#0F5D6B"])
    for j, (field, title) in enumerate(
        [("first_miss_lost", "第一次由对转错"), ("last_exit_lost", "最后一次由对转错")]
    ):
        ax = axes[j]
        ax.set_title(title, pad=33, fontsize=12)
        values = np.full((9, 9), np.nan)
        for i, t in enumerate(TASKS[:-1]):
            for k in range(i + 2, 11):
                n = values[i, k - 2] = selected[t, k][field]
                ax.text(
                    k - 2,
                    i,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if n >= 140 else INK if n else "#859DAB",
                )
        ax.imshow(values, cmap=palette, vmin=0, vmax=210, aspect="auto")
        ax.set_yticks(range(9), [] if j else [f"{i}   {t}" for i, t in enumerate(TASKS[:-1], 1)])
        ax.set_xticks(range(9), range(2, 11))
        ax.set_xticks(np.arange(0.5, 8.6), minor=True)
        ax.set_yticks(np.arange(0.5, 8.6), minor=True)
        ax.grid(which="minor", color="white", lw=1.8)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", pad=8)
        for k in range(2, 11):
            ax.text(
                k - 2,
                1.055,
                str(selected["previous", k][field]),
                transform=ax.get_xaxis_transform(),
                va="center",
                ha="center",
                fontsize=10,
                color=TEAL,
                fontweight="bold",
            )
    axes[0].text(
        -0.033, 1.055, "各阶段合计", transform=axes[0].transAxes, va="center", ha="right", color=TEAL
    )
    fig.text(0.59, 0.074, "新学完任务的序号（第 10 项为 ab）", color=MUTED, ha="center")
    return fig


def draw(folder, tables, check=False):
    with mpl.rc_context(style()):
        for builder in (disagreements, decomposition, exits):
            fig = builder(tables)
            stream = BytesIO()
            fig.savefig(stream, format="png", dpi=170, metadata={"Software": "Matplotlib"})
            plt.close(fig)
            file = folder / f"{builder.__name__}.png"
            if check:
                require(file.is_file() and file.read_bytes() == stream.getvalue(), f"请核对 {file.name}")
            else:
                folder.mkdir(exist_ok=True, parents=True)
                file.write_bytes(stream.getvalue())
