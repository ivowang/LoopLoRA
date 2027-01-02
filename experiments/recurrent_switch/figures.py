"""Restore the loop intervention figures using only the released summary tables."""

import argparse
from pathlib import Path
from io import BytesIO

import numpy as np
from experiments.exposure_dynamics.figures import style, INK, MUTED, TEAL, GRID
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from experiments.order_scale.panels import read_csv
from .evidence import TABLES, audit
from . import TASKS, BUDGETS

MASKS = ("0000", "1100", "1010", "1001", "0110", "0101", "0011", "1111")
LABELS = {
    "binary_alternation": "二进制交替",
    "binary_matrix": "二进制矩阵",
    "isomorphic_strings": "字符串同构",
    "rotate_matrix": "矩阵旋转",
}
KEYS = [(k, b) for k in TASKS for b in BUDGETS]
YS = np.arange(12) + 0.33 * (np.arange(12) // 3)
RED = "#B65333"
NEUTRAL = "#F5F7F8"
HEAT = LinearSegmentedColormap.from_list(
    "q", ["#F1F5F7", "#CCE7DF", "#65B1A5", "#26817C", "#105353"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "s", ["#993820", "#DA865E", "#F7E2D5", NEUTRAL, "#CDE6DF", "#59ABA0", "#115653"]
)


def ordered(table, metric):
    sub = [r for r in table if r["metric"] == metric]
    d = {(r["task"], int(r["budget"])): r for r in sub}
    if set(d) != set(KEYS) or len(d) != len(sub):
        raise ValueError("Unexpected intervention cells")
    return [d[k] for k in KEYS]


def locations(contrasts, means):
    x = np.array(
        [[float(r["m" + m]) for m in MASKS] for r in ordered(means, "success_pct")]
    )
    e = np.array(
        [
            [float(r["early_late" + k]) for k in ("", "_lo", "_hi")]
            for r in ordered(contrasts, "success_pct")
        ]
    )
    if (
        not np.isfinite(e).all()
        or (x < 0).any()
        or (x > 100).any()
        or not np.allclose(x[:, 1] - x[:, 6], e[:, 0], atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid placement estimate")
    return x, e


def vectors(contrasts):
    values = []
    for m in ("success_pct", "answer_logp"):
        x = np.array(
            [
                [
                    float(r[k])
                    for k in ("shapley1", "shapley2", "shapley3", "shapley4", "change")
                ]
                for r in ordered(contrasts, m)
            ]
        )
        if not np.allclose(x[:, :4].sum(axis=1), x[:, 4], atol=1e-6, rtol=0):
            raise ValueError("Shapley discrepancy")
        values.append(x)
    return values


def put(fig, title, subtitle, foot, note):
    fig.text(0.039, 0.954, title, va="top", fontsize=19)
    fig.text(0.04, 0.892, subtitle, va="top", fontsize=11, color=MUTED)
    fig.text(0.04, 0.083, foot, va="top", fontsize=10.3)
    fig.text(0.04, 0.047, note, va="top", fontsize=9.8, color=MUTED)


def axes(fig, left, width):
    ax = fig.add_axes([left, 0.144, width, 0.628])
    ax.set_ylim(YS[-1] + 0.55, -0.55)
    ax.set_yticks([])
    ax.set_xticks([])
    return ax


def panel_labels(fig):
    ax = axes(fig, 0.038, 0.163)
    ax.set_xlim(0, 1)
    ax.text(0.02, -1.17, "旧任务", color=MUTED, fontsize=11, va="center")
    ax.text(0.95, -1.17, "训练量", color=MUTED, fontsize=11, va="center", ha="right")
    for i, k in enumerate(TASKS):
        y = YS[i * 3 + 1]
        p, t = TASKS[k]
        ax.text(0.02, y - 0.29, LABELS[k], fontsize=11.6, va="center")
        ax.text(
            0.02,
            y + 0.38,
            f"阶段 {t} → {t + 1}",
            fontsize=9.5,
            color=MUTED,
            va="center",
        )
        for j, n in enumerate(BUDGETS):
            ax.text(
                0.95,
                YS[3 * i + j],
                f"{n // 1000}k",
                ha="right",
                va="center",
                fontsize=10.7,
            )
        if i < 3:
            ax.axhline(y + 1.165, c=GRID, lw=1)


def tone(rgba):
    return (
        "white"
        if sum(x * y for x, y in zip(rgba[:3], [0.213, 0.715, 0.072])) < 0.51
        else INK
    )


def cell(ax, x, y, bg, text, emph=False):
    ax.add_patch(Rectangle((x - 0.488, y - 0.474), 0.976, 0.948, fc=bg, lw=0))
    ax.text(
        x,
        y,
        text,
        va="center",
        ha="center",
        color=tone(bg),
        fontsize=10.25,
        weight="bold" if emph else "normal",
    )


def equal_count(contrasts, means):
    x, e = locations(contrasts, means)
    fig = plt.figure(figsize=(14.5, 8.9))
    put(
        fig,
        "同样有两轮使用新权重，放在哪两轮？",
        "Ouro  ·  CRG  ·  串行 LoRA  |  表内为自由生成通过率（%）。四位从左到右代表第 1 至第 4 轮，1 用下一阶段权重，0 保持原权重。",
        "右侧比较 1100 减 0011，正值表示前两轮换成新权重时通过率更高。横线为 256 题配对重采样的 95% 区间。",
        "每行的首末列是未替换和全部替换，中间六列替换次数相同。只交换 Q/V，两套权重来自相邻的训练阶段，均执行四轮。",
    )
    panel_labels(fig)
    ax = axes(fig, 0.21, 0.467)
    xs = [0, 1.25, 2.25, 3.25, 4.25, 5.25, 6.25, 7.5]
    ax.set_xlim(-0.53, 8.03)
    for j, (xx, k) in enumerate(zip(xs, MASKS, strict=True)):
        ax.text(
            xx,
            -1.12,
            k,
            color=TEAL if k in ("1100", "0011") else INK,
            va="center",
            ha="center",
            fontsize=11.3,
            weight="bold" if k in ("1100", "0011") else "normal",
        )
        for bit, on in enumerate(k):
            ax.scatter(
                xx + (bit - 1.5) * 0.167,
                -1.68,
                s=20,
                clip_on=False,
                ec=TEAL if on == "1" else "#A6B7BF",
                fc=TEAL if on == "1" else "white",
                lw=0.95,
            )
        for i, yy in enumerate(YS):
            v = x[i, j]
            cell(ax, xx, yy, HEAT(v / 100), f"{v:.1f}")
    side = axes(fig, 0.715, 0.2)
    side.text(
        0.5,
        1.072,
        "前两轮 − 后两轮（百分点）",
        transform=side.transAxes,
        va="center",
        ha="center",
        fontsize=11.7,
    )
    width = max(5, 5 * np.ceil(abs(e).max() / 5))
    side.set_xlim(-width * 1.03, width * 1.03)
    side.set_xticks([-width, 0, width])
    side.tick_params(axis="x", pad=6)
    side.axvline(0, c="#96A4AD", lw=1.1)
    for i, (yy, (m, lo, hi)) in enumerate(zip(YS, e, strict=True)):
        side.axhline(yy, c=GRID, lw=0.6)
        color = TEAL if m > 0 else RED if m < 0 else MUTED
        side.plot([lo, hi], [yy] * 2, c=color, solid_capstyle="round", lw=2)
        side.scatter(m, yy, c=color, s=38, ec="white", lw=0.66, zorder=3)
        side.text(
            1.27,
            yy,
            fmt(m, 1),
            va="center",
            ha="right",
            color=color,
            transform=side.get_yaxis_transform(),
            weight="bold",
        )
    return fig


def fmt(x, d):
    if round(x, d) == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", "−")


def per_loop(contrasts):
    left, right = vectors(contrasts)
    fig = plt.figure(figsize=(14.5, 8.9))
    put(
        fig,
        "从原权重到新权重，逐轮分摊预测变化",
        "Ouro  ·  CRG  ·  串行 LoRA  |  每列给出这一轮在所有替换顺序中的平均边际变化。橙色表示下降，绿色表示上升。",
        "每组最后一列是 1111 减 0000，等于前四列未舍入数之和。两组和合计列各自按绝对极值着色。",
        "左侧按整题判分，右侧给定正确答案前缀，每题先对正文 token 求均值。各轮的 Shapley 分量含交互分摊，不能定位知识存储。",
    )
    panel_labels(fig)
    for i, data in enumerate((left, right)):
        ax = axes(fig, 0.21 + i * 0.392, 0.362)
        ax.set_xlim(-0.54, 4.74)
        title = (
            "自由生成通过率变化（百分点）",
            "正确答案平均对数概率变化（nat / token）",
        )[i]
        ax.text(
            0.5,
            1.132,
            title,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11.8,
        )
        bounds = [max(1e-7, np.max(abs(data[:, :4])))] * 4 + [
            max(1e-7, np.max(abs(data[:, 4])))
        ]
        for j in range(5):
            xx = j + 0.18 * (j == 4)
            ax.text(
                xx,
                -1.1,
                "合计" if j == 4 else f"第 {j + 1} 轮",
                color=MUTED,
                ha="center",
                va="center",
                fontsize=10.8,
            )
            for yy, value in zip(YS, data[:, j], strict=True):
                d = 1 if i == 0 else 3
                cell(
                    ax,
                    xx,
                    yy,
                    SIGNED(0.5 + value / (2 * bounds[j])),
                    fmt(value, d),
                    j == 4,
                )
    return fig


def plots(contrasts, means):
    out = {}
    with mpl.rc_context(style()):
        for name, fig in (
            ("equal-count", equal_count(contrasts, means)),
            ("per-loop", per_loop(contrasts)),
        ):
            stream = BytesIO()
            fig.savefig(stream, dpi=170, facecolor="white")
            plt.close(fig)
            out[name] = stream.getvalue()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    audit(args.folder, True)
    output = args.folder.parent / "figures"
    for name, data in plots(
        read_csv(args.folder, "contrasts"), read_csv(args.folder, "all-masks")
    ).items():
        dest = output / (name + ".png")
        if args.check:
            if dest.read_bytes() != data:
                raise ValueError("Stale figure " + name)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print("verified", name)
