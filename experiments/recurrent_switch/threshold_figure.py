"""Show which losses require changing more than one round and test scalar descriptions."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

from experiments.exposure_dynamics.figures import style, INK, TEAL, GRID, MUTED, BLUE
from matplotlib import pyplot as plt, rc_context
from experiments.order_scale.panels import emit
from .figures import panel_labels, axes, put, YS, RED, KEYS
from .threshold import TABLES, need, report

GOLD = "#B16F18"
NAVY = "#395473"


def loss_chart(rows):
    fig = plt.figure(figsize=(14.7, 9.3))
    put(
        fig,
        "只改一轮，能复现多少道旧题的错误？",
        "Ouro  ·  CRG  ·  串行 LoRA   |   每项 256 题。只取四轮都用原权重时答对、四轮都换新后答错的题，遍历所有 16 种组合。",
        "左图每道题只计一次。若单独更改任何一轮都仍正确，则至少要换两轮。右侧最后一列只要求分别换前半、后半时都答对。",
        "长条按题目数计，所有行的横轴均为 0 到 256 题。末列允许其他两轮组合出错，和最少轮数是不同的统计。掩码间没有再次训练。",
    )
    panel_labels(fig)
    ax = axes(fig, 0.219, 0.402)
    ax.set_xlim(0, 256)
    cols = [NAVY, TEAL, GOLD, "#995383"]
    for j, (name, c) in enumerate(
        zip(("1 轮", "2 轮", "3 轮", "4 轮"), cols, strict=True)
    ):
        fig.text(0.22 + 0.083 * j, 0.831, "■   " + name, fontsize=11.2, color=c)
    for i in (64, 128, 192, 256):
        ax.axvline(i, ls=":", color=GRID, lw=0.85, zorder=0)
    ax.text(0, -1.17, "能导致答错的最少替换轮数", color=MUTED, fontsize=11, va="center")
    for y, r in zip(YS, rows, strict=True):
        left = 0
        for j, color in enumerate(cols):
            count = r["min" + str(j + 1)]
            ax.barh(
                y, count, 0.62, left=left, color=color, edgecolor="white", linewidth=0.4
            )
            if count >= 15:
                ax.text(
                    left + count / 2,
                    y,
                    str(count),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=10.2,
                )
            left += count
        need(left == r["lost"], "Wrong loss total")
    for x, w, name, fn, color in (
        (0.634, 0.074, "损失总数", lambda r: r["lost"], INK),
        (0.727, 0.088, "至少换两轮", lambda r: r["lost"] - r["min1"], TEAL),
        (0.847, 0.12, "两个半段都保住", lambda r: r["joint_only"], NAVY),
    ):
        a = axes(fig, x, w)
        a.set_xlim(0, 1)
        a.text(0.5, -1.17, name, ha="center", va="center", color=MUTED, fontsize=10.8)
        for y, r in zip(YS, rows, strict=True):
            a.text(0.5, y, str(fn(r)), color=color, va="center", ha="center")
    return fig


def limits_chart(rows):
    fig = plt.figure(figsize=(14.7, 9.3))
    put(
        fig,
        "知道改了几轮，能解释每一道题的对错吗？",
        "Ouro  ·  CRG  ·  四轮自由生成   |   两种规则都允许每道题独立设参数。使用 256 道题的全部 16 种组合拟合和计分。",
        "左图统计六种换两轮的组合中既能答对、也会答错的题目。右图两种规则分别依赖替换轮数，或四个位置的加性分数是否超过阈值。",
        "右图为每种规则对 4,096 次作答最少会判错的比例。两种规则互不包含。这里给出同题拟合的误差下界，未估计新题表现。",
    )
    panel_labels(fig)
    left = axes(fig, 0.222, 0.295)
    left.set_xlim(0, 284)
    left.text(
        0,
        -1.17,
        "同为两轮，位置改变对错（题数）",
        fontsize=11,
        color=MUTED,
        va="center",
    )
    right = axes(fig, 0.581, 0.381)
    right.text(
        0, -1.17, "无法解释的最少作答比例（%）", fontsize=11, color=MUTED, va="center"
    )
    fig.text(0.579, 0.831, "●   只知道轮数", color=RED, fontsize=11.2)
    fig.text(0.736, 0.831, "◆   四个位置分别赋权", color=TEAL, fontsize=11.2)
    maximum = max(max(r["count_errors"], r["errors"]) * 100 / r["scored"] for r in rows)
    right.set_xlim(0, max(1, maximum * 1.22))
    for y, r in zip(YS, rows, strict=True):
        left.barh(y, 256, 0.52, color="#EFF3F7")
        left.barh(y, r["mixed_two"], 0.52, color=BLUE)
        left.text(
            r["mixed_two"] + 5,
            y,
            str(r["mixed_two"]),
            va="center",
            color=INK,
            fontsize=10.7,
        )
        for field, off, c, m in (
            ("count_errors", -0.18, RED, "o"),
            ("errors", 0.18, TEAL, "D"),
        ):
            b = 100 * r[field] / r["scored"]
            right.plot([0, b], [y + off] * 2, color=c, lw=1.5)
            right.scatter(b, y + off, s=35, marker=m, color=c, clip_on=False)
            right.annotate(
                f"{b:.2f}",
                (b, y + off),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=c,
                fontsize=9.4,
            )
    return fig


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    data = report(a.folder)
    emit(a.folder, "threshold", data, True)
    rows = [r for r in data if r["readout"] == "free"]
    need([(r["task"], r["budget"]) for r in rows] == KEYS, "Unknown ordering")
    with rc_context(style()):
        for name, f in (("minimum", loss_chart), ("threshold", limits_chart)):
            b = BytesIO()
            fig = f(rows)
            fig.savefig(b, dpi=170)
            plt.close(fig)
            dest = a.folder.parent / "figures" / f"{name}.png"
            if a.check:
                need(dest.read_bytes() == b.getvalue(), "Stale figure")
            else:
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(b.getvalue())
            print("verified", name)
