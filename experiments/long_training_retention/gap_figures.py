"""Static paper figures from the paired tables. All intervals use the underlying paired contrasts."""

from pathlib import Path

import numpy as np
from .catalog import read_csv, require
from .figures import setup, NAVY, MUTED, GRID, TINT, RED, GREEN
from .analysis import TRACE, CRG

OUT = Path(__file__).resolve().parent / "report" / "learning-gaps"
SECTIONS = ("ouro-trace", "inkling-trace", "ouro-crg", "inkling-crg")
NAMES = {
    "ouro-trace": "Ouro TRACE",
    "inkling-trace": "Inkling TRACE",
    "ouro-crg": "Ouro CRG",
    "inkling-crg": "Inkling CRG",
}


def signed(x, decimals=2):
    return ("0." + "0" * decimals if abs(x) < 0.5 * 10 ** (-decimals) else f"{x:+.{decimals}f}").replace(
        "-", "−"
    )


def label(row):
    return "InfLoRA" if row["method"] == "InfLoRA" else "Multi-depth Fisher"


def gaps(plt, rows, heading, description, notes, *, macro=False, tasks=False, fixed=False):
    from matplotlib.patches import Rectangle

    n = len(rows)
    require(n >= 4 and (not tasks or n in (9, 11)), "No complete gap figure")
    height = 2.92 + 0.47 * n
    fig = plt.figure(figsize=(15.5, height), facecolor="white")
    y0, y1 = 1.02 / height, 1 - 1.48 / height
    row = (y1 - y0) / n
    fig.text(0.022, 1 - 0.37 / height, heading, size=18, weight="bold")
    fig.text(0.022, 1 - 0.73 / height, description, size=11, color=MUTED)
    fig.text(0.022, y1 + 0.17 / height, ("任务" if tasks else "底座与基准"), size=11, weight="bold")
    for name, x in zip(("M", "A", "P", "δ"), (0.201, 0.248, 0.295, 0.345), strict=True):
        fig.text(x, y1 + 0.17 / height, name, size=11, ha="right", weight="bold")
    if macro:
        fig.add_artist(Rectangle((0.012, y0), 0.976, row, facecolor=TINT, edgecolor="none", zorder=-1))
    for i, r in enumerate(rows):
        y = y1 - (i + 0.5) * row
        if tasks:
            name = r.get("task", "任务均值")
        else:
            name = NAMES[r["tag"]]
        fig.text(
            0.022,
            y,
            name,
            fontsize=10.6 if tasks else 10,
            va="center",
            weight="bold" if macro and i == n - 1 else "regular",
        )
        if tasks and i < n - 1:
            fig.text(0.154, y, str(r["n"]), size=9, color=MUTED, ha="right", va="center")
        if not tasks:
            fig.text(
                0.161,
                y,
                "LoRA" if fixed else ("Inf" if r["method"] == "InfLoRA" else "MDF"),
                size=9,
                color=MUTED,
                ha="right",
                va="center",
            )
        for x, k in zip((0.201, 0.248, 0.295, 0.345), ("M", "A", "P", "drift"), strict=True):
            s = signed(float(r[k])) if k == "drift" else f"{float(r[k]):.2f}"
            fig.text(x, y, s, ha="right", va="center", size=9.9, color=MUTED if k == "drift" else NAVY)
        require(
            abs(float(r["M_A"]) + float(r["F"]) + float(r["drift"]) - float(r["M_S"])) < 1.0e-8,
            "Figure needs reconciled scores",
        )
    if tasks:
        fig.text(0.154, y1 + 0.17 / height, "题数", size=10, color=MUTED, ha="right")
    for j, (key, lab) in enumerate((("M_A", "混合 − 即时"), ("F", "即时 − 最终"), ("M_S", "混合 − 原机最终"))):
        x0 = 0.364 + j * 0.211
        width = 0.156
        ax = fig.add_axes((x0, y0, width, y1 - y0), facecolor="none")
        fig.text(x0 + width * 0.51, y1 + 0.17 / height, lab, size=11, ha="center", weight="bold")
        vals = np.array([[float(r[k]) for k in (key, key + "_lo", key + "_hi")] for r in rows])
        require(np.isfinite(vals).all() and np.all(vals[:, 1] <= vals[:, 2]), "Missing interval")
        if tasks:
            bounds, ticks = (-20, 34), [-15, 0, 15, 30]
        elif fixed:
            bounds, ticks = ((-3, 3), [-2, 0, 2]) if not j else ((-2, 48), [0, 15, 30, 45])
        else:
            bounds, ticks = (-3, 9), [-3, 0, 3, 6, 9]
        require(np.min(vals) >= bounds[0] and np.max(vals) <= bounds[1], "Unplotted estimate or interval")
        ax.set_xlim(*bounds)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=9, length=0, pad=6)
        ax.grid(axis="x", linewidth=0.6, color=GRID)
        ax.axvline(0, color=MUTED, lw=1.0)
        for i, (v, lo, hi) in enumerate(vals):
            hue = RED if v > 1.0e-9 else GREEN if v < -1.0e-9 else MUTED
            ax.plot([lo, hi], [i, i], c=hue, lw=1.4, solid_capstyle="round")
            ax.plot([v], [i], "o" if not macro or i < n - 1 else "D", color=hue, ms=6)
            fig.text(
                x0 + width + 0.042,
                y1 - (i + 0.5) * row,
                signed(v),
                size=9.7,
                ha="right",
                va="center",
                color=hue,
            )
    fig.text(0.022, 0.43 / height, notes, fontsize=10.1, color=MUTED)
    fig.text(
        0.022,
        0.17 / height,
        "M 为混合终点，A 为顺序训练即时分，P 为同环境顺序终点，S 为原机顺序终点。δ = P − S。"
        "红色为正差，绿色为负差。横线为给定训练轨迹下的配对 95% 区间。",
        size=9.9,
        color=MUTED,
    )
    return fig


def paired_figure(plt, rows):
    names = (("A", "即时成绩变化"), ("F", "净损失减少"), ("P", "最终成绩变化"))
    fig = plt.figure(figsize=(13.4, 6.0), facecolor="white")
    fig.text(0.027, 0.925, "固定预算下，开启历史约束后的即时成绩与净遗忘", size=18, weight="bold")
    fig.text(
        0.027,
        0.859,
        "每任务新增秩 8 分支。各 Fisher 配置减相同分支结构、关闭 Fisher 的训练。"
        "标记向右分别表示即时分提高、净损失减少（−ΔF）和最终分提高。",
        size=10.9,
        color=MUTED,
    )
    y0, y1 = 0.185, 0.734
    for i, r in enumerate(rows):
        y = y1 - (i + 0.5) * (y1 - y0) / len(rows)
        if i % 2 == 0:
            fig.text(0.027, y, NAMES[r["tag"]], size=10.8, weight="bold", va="center")
        fig.text(
            0.219,
            y,
            "Final" if r["method"] == "Final Fisher" else "Multi-depth",
            size=10.5,
            va="center",
            ha="right",
        )
    for j, (k, tag) in enumerate(names):
        x0 = 0.242 + 0.253 * j
        ax = fig.add_axes((x0, y0, 0.183, y1 - y0))
        ax.set_title(tag, size=11.7, weight="bold", pad=12, color=NAVY)
        ax.set_xlim(*((-4, 5) if j == 0 else (-2, 35)))
        ax.set_xticks([-4, -2, 0, 2, 4] if j == 0 else [0, 10, 20, 30])
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.tick_params(axis="x", labelsize=9, length=0, pad=5)
        ax.axvline(0, color=MUTED, lw=1.0)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks([])
        for i, r in enumerate(rows):
            v, lo, hi = [float(r[s]) for s in (k, k + "_lo", k + "_hi")]
            if k == "F":
                v, lo, hi = -v, -hi, -lo
            require(ax.get_xlim()[0] <= lo <= hi <= ax.get_xlim()[1], "Out-of-bounds contrast")
            hue = GREEN if v > 0 else RED
            ax.plot([lo, hi], [i, i], color=hue, lw=1.5)
            ax.plot(v, i, "o" if r["method"] == "Final Fisher" else "D", color=hue, ms=6)
            fig.text(
                x0 + 0.231,
                y1 - (i + 0.5) * (y1 - y0) / len(rows),
                signed(v),
                color=hue,
                size=10.2,
                ha="right",
                va="center",
            )
    fig.text(
        0.027,
        0.063,
        "种子 11，测试集。TRACE 35.235k，CRG 48k。每项等权，末任务丢分按零计。"
        "横线为 2,000 次配对提示簇重抽的 95% 区间。",
        size=10.3,
        color=MUTED,
    )
    return fig


def main():
    from matplotlib.backends.backend_pdf import PdfPages

    plt = setup()
    summary = read_csv(OUT / "summary.csv")
    items = read_csv(OUT / "tasks.csv")
    selected = [r for r in summary if r["budget"] == "256000" and r["panel"] == "seed101-dev"]
    controls = [r for r in summary if r["method"] == "LoRA" and r["panel"] == "seed11-test"]
    paired = read_csv(OUT / "fisher.csv")
    require(len(selected) == 7 and len(controls) == 4 and len(paired) == 8, "Unexpected coverage")
    paired.sort(key=lambda r: SECTIONS.index(r["tag"]))
    with PdfPages(OUT / "task-gaps.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:

        def page(fig, name=None):
            pdf.savefig(fig)
            if name:
                fig.savefig(OUT / (name + ".png"), dpi=140, facecolor="white")
            plt.close(fig)

        page(
            gaps(
                plt,
                selected,
                "256k 训练后，混合与顺序的差距出现在哪一段",
                "开发集，种子 101。Inf 表示 InfLoRA，MDF 表示 Multi-depth Fisher，秩均为 8。"
                "Inkling TRACE 缺少同预算 InfLoRA 轨迹。",
                "三列分差单位为百分点。前两列相加再加复测差 δ 得到最右列。"
                "MDF 的即时分和最终分在 A800 复测，M、S 为原机分数。",
            ),
            "high-budget",
        )
        for r in selected:
            data = [x for x in items if all(x[k] == r[k] for k in ("tag", "panel", "method", "budget"))]
            order = TRACE if r["tag"].endswith("trace") else CRG
            require([x["task"] for x in data] == list(order), "Wrong task order")
            src = (
                "各列均用原机读出。"
                if r["method"] == "InfLoRA"
                else "A、P 为同一环境复测，M、S 为原机读出。第一列含环境差异。"
            )
            page(
                gaps(
                    plt,
                    data + [r],
                    NAMES[r["tag"]] + "   ·   " + label(r) + "   ·   256k",
                    "分项成绩与同预算混合训练的差距，按学习先后排列。各项等权，最后一项的即时分与最终分相同。",
                    "开发集，种子 101。" + src + "每行前两项分差与复测差 δ 之和等于末列。"
                    "所有任务的区间按各自提示簇计算。",
                    macro=True,
                    tasks=True,
                ),
                "trace-256k" if r["tag"] == "ouro-trace" and r["method"] == "InfLoRA" else None,
            )
        page(
            gaps(
                plt,
                controls,
                "固定预算下的顺序 LoRA 与混合 LoRA",
                "测试集，种子 11。TRACE 为 35.235k，CRG 为 48k。普通 LoRA 在完整训练期更新同一组秩 8 因子。",
                "主表原始计分。前两列相加为末列。即时差使用较细的横轴刻度，所有差值单位为百分点。",
                fixed=True,
            )
        )
        page(paired_figure(plt, paired), "same-structure")
        require(pdf.get_pagecount() == 10, "Missing figure page")


if __name__ == "__main__":
    main()
