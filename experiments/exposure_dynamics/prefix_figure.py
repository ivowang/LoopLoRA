"""Figures for progress-matched control changes. Use only released counts."""

from io import BytesIO
import argparse

from .figures import heading, style, plt, mpl, INK, MUTED, TEAL, BLUE, GRID, Patch
from .schema import DOC, FULL, METHODS, TASKS, require
from .prefix import existing, build, validate_paths
from .report import emit

GOLD = "#F3B859"
RUST = "#A84D0D"
NAMES = ("串行 LoRA", "InfLoRA", "混合 LoRA")


def text(ax, x, y, value, **kw):
    ax.text(x, y, value, va="center", clip_on=False, **kw)


def origins(tables):
    lookup = {
        (r["method"], r["budget"]): r for r in tables["prefix-gap"] if r["task"] == "first9"
    }
    fig = plt.figure(figsize=(13.7, 6.85))
    heading(
        fig,
        "起初对错相同，终点却只有一组答对，哪一侧变了？",
        "Ouro × CRG    /    前九项共 2,304 题    /    起点取每项刚学完时与只混合相同任务的对照    /    每条仅计新增分歧",
    )
    fig.legend(
        handles=[
            Patch(facecolor=c, label=t)
            for c, t in [(BLUE, "仅串行侧改变"), (GOLD, "仅混合侧改变")]
        ],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.974),
        ncol=2,
        frameon=False,
    )
    for j, m in enumerate(METHODS):
        left = 0.082 + j * 0.475
        ax = fig.add_axes([left, 0.18, 0.30, 0.53], xlim=(0, 100), ylim=(4.62, -0.62))
        ax.set_axisbelow(True)
        ax.set_xticks([0, 25, 50, 75, 100], labels=["0", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", color=GRID)
        ax.set_yticks(range(5), labels=[f"{b // 1000}k" for b in FULL], fontsize=11)
        fig.text(left, 0.77, NAMES[j], fontsize=14, color=INK)
        fig.text(left + 0.36, 0.77, "仅混合 / 新增", fontsize=10, color=MUTED, ha="center")
        for i, b in enumerate(FULL):
            r = lookup[m, b]
            pct = r["created_mixed_pct"]
            ax.barh(i, 100 - pct, height=0.59, color=BLUE)
            ax.barh(i, pct, left=100 - pct, height=0.59, color=GOLD)
            text(
                ax,
                1.9,
                i,
                f"{100 - pct:.1f}%" if pct <= 80 else "",
                color="white",
                fontsize=10.5,
            )
            text(
                ax,
                98.1,
                i,
                f"{pct:.1f}%",
                ha="right",
                color=INK,
                fontsize=10.5 if pct >= 13 else 8,
            )
            text(
                ax,
                120,
                i,
                f"{r['via_mixed']} / {r['created']}",
                ha="center",
                color=INK,
                fontsize=11,
            )
    fig.text(
        0.045,
        0.058,
        "两侧在起点和终点的判定均来自同题。串行是同一次训练的两个阶段，混合是同一任务暴露量下两次独立训练的结果。两图分母不同。",
        color=MUTED,
        fontsize=10.2,
    )
    return fig


def reference(tables):
    freq = validate_paths(tables["prefix-paths"])
    fig = plt.figure(figsize=(13.7, 6.3))
    heading(
        fig,
        "第二项的分差如何随对照模型改变",
        "Ouro × CRG    /    binary_alternation    /    每幅图内这项训练量固定    /    点为只见过前 k 项的独立混合模型",
    )
    fig.legend(
        handles=[
            plt.Line2D([], [], color=TEAL, marker="o", label="串行 InfLoRA"),
            plt.Line2D([], [], color=RUST, marker="D", ls="", label="混合 LoRA"),
        ],
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.974),
        ncol=2,
    )
    for j, b in enumerate(FULL):
        rows = freq["inflora", b, TASKS[1]]

        def scores(side):
            return [sum(n for p, n in rows.items() if p[side][i] == "1") for i in range(9)]

        a, m = scores(0), scores(1)
        left = 0.068 + j * 0.184
        ax = fig.add_axes([left, 0.303, 0.161, 0.43], xlim=(1.5, 10.5), ylim=(0, 256))
        ax.set_xticks(range(2, 11, 2))
        ax.set_yticks([0, 64, 128, 192, 256])
        ax.grid(axis="y", color=GRID)
        if j == 0:
            ax.set_ylabel("答对题数 / 256")
        else:
            ax.set_yticklabels([])
        xs = list(range(2, 11))
        ax.plot(xs, a, color=TEAL, lw=2, ms=4.4, marker="o")
        ax.scatter(
            xs, m, color=RUST, marker="D", s=36, edgecolors="white", linewidths=0.65, zorder=4
        )
        x = left + 0.0805
        fig.text(x, 0.779, f"{b // 1000}k", ha="center", fontsize=13)
        fig.text(x, 0.184, f"串行   {a[0]} → {a[-1]}", ha="center", color=TEAL, fontsize=10.7)
        fig.text(x, 0.133, f"混合   {m[0]} → {m[-1]}", ha="center", color=RUST, fontsize=10.7)
    fig.text(
        0.045,
        0.046,
        "横轴为已经训练的任务数 k。下方对比 k = 2 和 k = 10。各档按完整十项的样本暴露量命名，单项训练量为标注值的十分之一。",
        color=MUTED,
        fontsize=10.3,
    )
    return fig


def common(tables):
    fig = plt.figure(figsize=(13.7, 6.8))
    heading(
        fig,
        "固定三组起点判定相同的题，分别观察改错与纠正",
        "Ouro × CRG    /    前九项    /    起点取进度匹配的三个模型    /    三列内用同一批题，跨预算的题目集合会变",
    )
    for j, hit in enumerate((1, 0)):
        points = {
            r["budget"]: r
            for r in tables["prefix-agreement"]
            if r["task"] == "first9" and r["initial"] == hit
        }
        left = 0.05 + j * 0.475
        fig.text(
            left,
            0.765,
            ("A   起点都答对，终点答错", "B   起点都答错，终点答对")[j],
            fontsize=13.4,
        )
        ax = fig.add_axes([left, 0.178, 0.418, 0.515], xlim=(0, 5.45), ylim=(4.6, -0.99))
        ax.axis("off")
        text(ax, 0.0, -0.79, "预算", color=MUTED)
        text(ax, 1.01, -0.79, "题数", ha="right", color=MUTED)
        for i, name in enumerate(NAMES):
            text(ax, 1.81 + i * 1.46, -0.79, name, ha="center", color=MUTED)
        for y, b in enumerate(FULL):
            r = points[b]
            n = r["questions"]
            text(ax, 0.0, y, f"{b // 1000}k")
            text(ax, 1.01, y, f"{n:,}", ha="right")
            for i, tag in enumerate(("plain", "inflora", "mixed")):
                x = 1.81 + i * 1.46
                v = r[tag + "_change"]
                t = v / n
                weight = 0.04 + 0.96 * t**0.54
                base = mpl.colors.to_rgb(BLUE)
                ax.add_patch(
                    plt.Rectangle(
                        (x - 0.70, y - 0.44),
                        1.4,
                        0.88,
                        facecolor=[1 - (1 - c) * weight for c in base],
                    )
                )
                text(
                    ax,
                    x,
                    y,
                    f"{v}   {t:.1%}",
                    ha="center",
                    color="white" if weight > 0.67 else INK,
                    fontsize=10.3,
                )
    fig.text(
        0.045,
        0.056,
        "单元格为题数和占该行起点题数的比例。颜色越深比例越高。每题可在多组同时发生变化。混合的两次判定来自各自独立训练的模型。",
        color=MUTED,
        fontsize=10.2,
    )
    return fig


def render(data):
    images = {}
    with mpl.rc_context(style()):
        for builder, name in ((origins, "origins"), (reference, "control"), (common, "common")):
            fig = builder(data)
            stream = BytesIO()
            fig.savefig(stream, format="png", dpi=170, metadata={"Software": "Matplotlib"})
            plt.close(fig)
            images["prefix-" + name] = stream.getvalue()
    return images


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    check = args.parse_args().check
    tables = build(existing())
    emit(DOC / "tables", tables, True)
    for name, content in render(tables).items():
        path = DOC / "figures" / (name + ".png")
        if check:
            require(path.read_bytes() == content, "Figure mismatch")
        else:
            path.write_bytes(content)
