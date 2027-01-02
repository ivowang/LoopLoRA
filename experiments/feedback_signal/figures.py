"""Chinese figures assembled exclusively from the anonymous tabulations."""

from io import BytesIO
from math import sqrt
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from .schema import DOM, MAIN

INK = "#163247"
MUTED = "#536B7A"
RULE = "#D9E4EA"
TEAL = "#086B64"
SLATE = "#3C5267"
WRONG = "#D88338"
RIGHT = "#397598"
LABEL = {"math": "数学", "code": "代码", "if": "指令", "all": "三域"}


def style():
    fonts = {Path(f).name: f for f in font_manager.findSystemFonts()}
    for name in (
        "DroidSansFallbackFull.ttf",
        "NotoSansCJK-Regular.ttc",
        "SourceHanSansSC-Regular.otf",
        "PingFang.ttc",
        "msyh.ttc",
    ):
        if name in fonts:
            font_manager.fontManager.addfont(fonts[name])
            family = font_manager.FontProperties(fname=fonts[name]).get_name()
            break
    else:
        raise ValueError("请安装 Droid Sans Fallback 或思源黑体，也可用 --no-plots 只生成表格")
    return {
        "font.family": ["DejaVu Sans", family],
        "font.size": 10.5,
        "text.color": INK,
        "figure.facecolor": "white",
    }


def canvas(tables, title, subtitle):
    seeds = sorted({r["seed"] for r in tables["schedules"] if r["seed"] != "all"})
    scope = f"单种子 {seeds[0]}，阶段核对" if len(seeds) == 1 else "3 个种子等权汇总"
    fig = plt.figure(figsize=(13.2, 7.2))
    fig.text(0.04, 0.926, title, fontsize=19)
    fig.text(0.04, 0.862, f"GRPO    ·    {scope}    ·    {subtitle}", color=MUTED, fontsize=11)
    return fig, len(seeds) == 1


def panel(fig, left, width, ymin, ymax, xmin, xmax):
    ax = fig.add_axes([left, 0.15, width, 0.55])
    ax.set(xlim=(xmin, xmax), ylim=(ymax, ymin))
    ax.axis("off")
    return ax


def label(ax, x, y, text, color=INK, **kwargs):
    ax.text(x, y, text, ha="center", va="center", color=color, clip_on=False, **kwargs)


def tint(base, value):
    level = sqrt(value / 100)
    return [1 - (1 - c) * (0.06 + 0.94 * level) for c in to_rgb(base)]


def pct_text(value):
    if 0 < value < 0.05:
        return "<0.1"
    if 99.95 < value < 100:
        return ">99.9"
    return f"{value:.1f}"


def cell_text(rgb):
    # Keep the small annotations legible for all possible cell frequencies.
    luminance = sum(
        w * ((c + 0.055) / 1.055) ** 2.4 for w, c in zip((0.2126, 0.7152, 0.0722), rgb, strict=True)
    )
    if luminance < 0.18:
        return "white"
    return INK if luminance >= 0.31 else "black"


def reward_profile(tables):
    fig, partial = canvas(
        tables,
        "每题采样 8 次，有多少题组的奖励出现差异？",
        "每题的 8 条回答构成一组，完整预算下每个种子每域有 768 组",
    )
    rows = {
        (r["domain"], r["schedule"], r["steps"]): r
        for r in tables["schedules"]
        if r["seed"] == "all"
    }
    left = panel(fig, 0.146, 0.466, -0.53, 9.59, -0.5, 8.5)
    right = panel(fig, 0.653, 0.305, -0.53, 9.59, 0, 1)
    fig.text(0.146, 0.773, "完整预算下每题答对次数的分布（192 步，%）", fontsize=12.5)
    title = "按组内奖励分类（%）" if partial else "有区分信号的题组占比（%）"
    fig.text(0.653, 0.773, title, fontsize=12.5)
    for c in range(9):
        text = {0: "0 次", 8: "8 次"}.get(c, str(c))
        label(left, c, -1.12, text, SLATE if c in (0, 8) else TEAL)
    headings = ("全错", "全对", "有差异") if partial else ("48 步", "96 步", "192 步")
    for j, heading in enumerate(headings):
        label(right, 0.065 + 0.189 * j, -1.12, heading, TEAL if j == 2 else MUTED)
    label(right, 0.775, -1.12, "192 步占比", TEAL)
    for i, d in enumerate(DOM):
        first = 3.53 * i
        label(left, -2.17, first + 1, LABEL[d], fontsize=12)
        for j, name in enumerate(MAIN):
            y = first + j
            row = rows[d, name, 192]
            label(left, -1.05, y, name, MUTED)
            for c in range(9):
                pct = 100 * row[f"c{c}"] / row["groups"]
                color = tint(SLATE if c in (0, 8) else TEAL, pct)
                left.add_patch(Rectangle((c - 0.48, y - 0.46), 0.96, 0.92, fc=color))
                label(left, c, y, pct_text(pct), cell_text(color), fontsize=10)
            values = (
                [row["zero_pct"], row["full_pct"], row["varied_pct"]]
                if partial
                else [rows[d, name, n]["varied_pct"] for n in (48, 96, 192)]
            )
            for k, value in enumerate(values):
                label(
                    right,
                    0.065 + 0.189 * k,
                    y,
                    pct_text(value),
                    TEAL if k == 2 else INK,
                    weight="bold" if k == 2 else "normal",
                )
            right.barh(y, 0.416, left=0.56, height=0.34, color="#E4EDEE")
            right.barh(y, 0.416 * values[2] / 100, left=0.56, height=0.34, color=TEAL)
    fig.text(
        0.04,
        0.055,
        "答对 1 至 7 次的题组有区分信号。左图颜色越深，占比越高。"
        "右图横条为完整预算下有区分信号的题组占比，满格为 100%。",
        color=MUTED,
    )
    return fig


def paired_turnover(tables):
    fig, _ = canvas(
        tables,
        "同一道训练题，哪些调度下出现了区分信号？",
        "192 步    ·    每域每种子 768 题    ·    按种子和题目配对，全部配对为分母",
    )
    rows = {
        (r["domain"], r["left"]): r
        for r in tables["pairs"]
        if r["seed"] == "all" and r["quarter"] == "all"
    }
    peak = max(max(r["only_left_pct"], r["only_mix_pct"]) for r in rows.values())
    tick = next(x for x in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35) if peak <= 3.2 * x)
    limit = 4 * tick
    left = panel(fig, 0.151, 0.487, -0.57, 9.52, -limit, limit)
    right = panel(fig, 0.66, 0.304, -0.57, 9.52, 0, 3)
    for x, color, text in ((0.151, WRONG, "另一侧 8 次全错"), (0.326, RIGHT, "另一侧 8 次全对")):
        fig.add_artist(Rectangle((x, 0.786), 0.014, 0.021, transform=fig.transFigure, fc=color))
        fig.text(x + 0.021, 0.786, text, fontsize=10.7)
    for x in range(-limit, limit + 1, tick):
        if abs(x) > 100:
            continue
        left.axvline(x, color=MUTED if x == 0 else RULE, lw=1.1 if x == 0 else 0.7, zorder=0)
        label(left, x, 10.0, str(abs(x)), MUTED, fontsize=9.5)
    label(left, -limit / 2, -1.17, "仅 MCI 或 RR 有（%）", fontsize=11.5)
    label(left, limit / 2, -1.17, "仅 MIX 有（%）", fontsize=11.5)
    for k, text in enumerate(("两侧都有（%）", "两侧都无（%）", "净差（百分点）")):
        label(right, k + 0.5, -1.17, text, fontsize=10.5)
    for i, d in enumerate((*DOM, "all")):
        first = 2.65 * i
        if i:
            for ax in (left, right):
                ax.axhline(first - 0.825, color=RULE, lw=0.95)
        label(left, -1.38 * limit, first + 0.5, LABEL[d], fontsize=12)
        for j, name in enumerate(("MCI", "RR")):
            y = first + j
            row = rows[d, name]
            label(left, -1.145 * limit, y, name, MUTED)
            for sign, key, absent in ((-1, "only_left", "mix"), (1, "only_mix", "left")):
                zero = sign * row[f"{key}_{absent}0_pct"]
                full = sign * row[f"{key}_{absent}8_pct"]
                left.barh(y, zero, color=WRONG, height=0.59)
                left.barh(y, full, left=zero, color=RIGHT, height=0.59)
                total = row[f"{key}_pct"]
                label(
                    left,
                    sign * (total + 0.087 * limit),
                    y,
                    f"{total:.2f}",
                    fontsize=9.7,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
                )
            left.vlines(0, y - 0.295, y + 0.295, color="white", lw=1.4, zorder=3)
            label(right, 0.5, y, f"{row['both_pct']:.2f}")
            label(right, 1.5, y, f"{row['neither_pct']:.2f}")
            delta = row["net_pp"]
            text = f"{delta:+.2f}".replace("-", "−") if delta else "0.00"
            label(right, 2.5, y, text, TEAL, weight="bold")
    fig.text(
        0.04,
        0.042,
        "单侧有信号表示仅该侧答对 1 至 7 次。柱旁标出单侧占比，颜色说明另一侧的采样结果。"
        "净差为 MCI 或 RR 的信号占比减去 MIX 的信号占比。",
        color=MUTED,
        fontsize=10.3,
    )
    return fig


def render(tables):
    images = {}
    with plt.rc_context(style()):
        for name, plot in (
            ("reward-profile", reward_profile),
            ("paired-turnover", paired_turnover),
        ):
            fig = plot(tables)
            try:
                output = BytesIO()
                fig.savefig(output, format="png", dpi=180)
                images[f"{name}.png"] = output.getvalue()
            finally:
                plt.close(fig)
    return images
