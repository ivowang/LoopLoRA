"""Generate scientific plots from the checked numeric evidence. All changes are in score points."""

from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
from math import ceil

import numpy as np

from .catalog import read_csv, require
from .combine import REPORT

TITLES = {
    "ouro-trace": "Ouro  ·  TRACE",
    "inkling-trace": "Inkling  ·  TRACE",
    "ouro-crg": "Ouro  ·  CRG",
    "inkling-crg": "Inkling  ·  CRG",
}
NAVY, MUTED, GRID, TINT = "#122E43", "#506775", "#D8E2E7", "#EDF4F8"
BLUE, GREEN, RED, GOLD = "#1258A2", "#097660", "#B64426", "#996915"


def setup():
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import font_manager as fm, pyplot as plt

    path = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    if path.is_file():
        fm.fontManager.addfont(path)
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
            "text.color": NAVY,
            "font.size": 11,
            "axes.labelcolor": NAVY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
        }
    )
    return plt


def save(plt, fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / (name + ".png"), dpi=170, facecolor="white")
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def effect(r, key):
    label = "delta_" + key.lstrip("-")
    estimate, lo, hi = map(float, (r[label], r[label + "_lo"], r[label + "_hi"]))
    return (-estimate, -hi, -lo) if key.startswith("-") else (estimate, lo, hi)


def span(r):
    return f"{int(r['low']) // 1000}k  →  {int(r['high']) // 1000}k"


def headline(rows):
    out = []
    for tag in TITLES:
        entries = []
        for r in rows:
            if r["method"] != "fisher" or r["tag"] != tag:
                continue
            peak = "peak" in r["reason"]
            if peak or "fixed" in r["reason"] or (int(r["low"]), int(r["high"])) == (256000, 512000):
                entries.append((span(r) + ("   *" if peak else ""), r))
        if entries:
            entries.sort(key=lambda x: (not x[0].endswith("*"), int(x[1]["low"]), int(x[1]["high"])))
            out.append((TITLES[tag], entries))
    return out


def tasks(contrasts, details, focus):
    out = []
    for tag, a, b in focus:

        def matches(r):
            return (
                r["tag"] == tag
                and r["method"] == "fisher"
                and int(r["low"]) == a * 1000
                and int(r["high"]) == b * 1000
            )

        overall = [r for r in contrasts if matches(r)]
        if not overall:
            continue
        rows = [(r["task"].replace("_", " "), r) for r in details if matches(r)]
        require(
            len(overall) == 1 and len(rows) == (8 if tag.endswith("trace") else 10), "Missing task scores"
        )
        out.append((TITLES[tag] + "    " + span(overall[0]), [("任务均分", overall[0])] + rows))
    return out


def forest(plt, groups, out, name, title, note, *, gross=False):
    """Align estimates, intervals and signs on a single point scale."""
    if not groups:
        return
    cols = (
        (("loss", "逐题丢分变化"), ("-gain", "逐题得分变化取负"), ("F", "净遗忘变化   ΔF"))
        if gross
        else (("A", "即时表现   ΔA"), ("-F", "保留贡献   −ΔF"), ("P", "终点变化   ΔP"))
    )
    if name.endswith("-stages"):
        cols = (("A", "新任务即时贡献"), ("-F", "旧任务保留贡献"), ("P", "该阶段合计"))
    entries = [row for _, rows in groups for _, row in rows]
    xmax = max(abs(x) for r in entries for key, _ in cols for x in effect(r, key))
    unit = max(0.25, ceil(xmax * 2) / 4) if xmax < 4 else max(1, ceil(xmax / 2))
    n = len(entries) + 1.22 * len(groups)
    h = n * 0.365 + 2.02
    fig = plt.figure(figsize=(14.2, h))
    fig.text(0.035, 1 - 0.38 / h, title, fontsize=20)
    fig.text(0.035, 1 - 0.68 / h, note, fontsize=11, color=MUTED)
    areas = [(0.036, 0.222), (0.27, 0.216), (0.516, 0.216), (0.762, 0.216)]
    axes = [fig.add_axes([x, 0.77 / h, w, n * 0.365 / h]) for x, w in areas]
    for i, ax in enumerate(axes):
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.tick_params(axis="both", length=0, labelsize=9)
        if i == 0:
            ax.set_xlim(0, 1)
            ax.set_xticks([])
            continue
        ax.set_xlim(-2.22 * unit, 3.35 * unit)
        ax.set_xticks(np.arange(-2, 3) * unit)
        ax.set_title(cols[i - 1][1], fontsize=13, color=NAVY, pad=10)
        ax.axvline(0, color="#8BA3AF", lw=1, zorder=1)
        for x in (-2 * unit, 2 * unit):
            ax.axvline(x, color=GRID, lw=0.8, ls=":", zorder=1)
    y = 0.0
    for label, rows in groups:
        for ax in axes:
            ax.axhspan(y - 0.47, y + 0.5, color=TINT, zorder=2, lw=0)
        axes[0].text(0.018, y, label, fontsize=11, va="center")
        y += 1.18
        for j, (task, r) in enumerate(rows):
            if j % 2 and not task == "任务均分":
                for ax in axes:
                    ax.axhspan(y - 0.48, y + 0.48, color="#F8FAFC", lw=0, zorder=0)
            accent = task == "任务均分" or task.endswith("*")
            axes[0].text(0.035, y, task, va="center", fontsize=11, color=NAVY if accent else MUTED)
            for ax, (key, _) in zip(axes[1:], cols, strict=True):
                v, lo, hi = effect(r, key)
                color = (GREEN if (v < 0 if gross else v > 0) else RED) if abs(v) > 0.005 else MUTED
                ax.plot([lo, hi], [y, y], lw=1.6, color=color, alpha=0.85, zorder=3, solid_capstyle="round")
                ax.scatter(
                    [v], [y], s=36 if accent else 26, c=color, marker="D" if accent else "o", lw=0, zorder=4
                )
                text = f"{v:+.2f}" if abs(v) >= 0.005 else "0.00"
                ax.text(
                    3.31 * unit,
                    y,
                    text.replace("-", "−"),
                    ha="right",
                    va="center",
                    color=color,
                    fontsize=10.4,
                )
            y += 1
        y += 0.04
    fig.text(
        0.035,
        0.16 / h,
        "Multi-depth Fisher   /   线段为提示簇配对的逐项 95% 区间。各阶段旧项损失变化的同时区间另列于 stages.csv。"
        if name.endswith("-stages")
        else "Multi-depth Fisher   /   开发集分数差   /   线段为按提示分组的配对 95% 区间，仅反映题目抽样变化。",
        fontsize=10,
        color=MUTED,
    )
    save(plt, fig, out, name)


def curves(plt, rows, out, method, minimum, label):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    series = defaultdict(list)
    for r in rows:
        if r["method"] == method and int(r["budget"]) >= minimum * 1000:
            series[r["tag"]].append(r)
    if len(series) != 4 or not all(len(group) >= 2 for group in series.values()):
        return
    fig = plt.figure(figsize=(14, 10))
    layout = fig.add_gridspec(2, 2, left=0.074, right=0.974, bottom=0.092, top=0.84, wspace=0.18, hspace=0.39)
    method_name = "Multi-depth Fisher" if method == "fisher" else "InfLoRA"
    suffix = "长程区间" if minimum > 1 else "完整预算范围" if method == "fisher" else "已归档的早期预算"
    fig.text(0.045, 0.951, f"{method_name} 的即时与终点表现", fontsize=21)
    fig.text(
        0.045,
        0.908,
        f"{suffix}   /   各面板用本组分数范围，灰色竖线为原串行曲线最高点。",
        color=MUTED,
        fontsize=11,
    )
    marks = [
        ("A", "本机即时 A", GREEN, "s", "-"),
        ("P", "本机终点 P", BLUE, "o", "-"),
        ("S", "原机终点 S", NAVY, "o", "None"),
        ("M", "原机混合 M", MUTED, "^", "--"),
    ]
    handles = [
        Line2D(
            [],
            [],
            color=c,
            ls=line,
            marker=mark,
            ms=6,
            lw=1.8,
            markerfacecolor="none" if key == "S" else c,
            label=name,
        )
        for key, name, c, mark, line in marks
    ]
    handles.append(Line2D([], [], color=GOLD, marker="D", ms=5, lw=1.8, label="净遗忘 A − P"))
    fig.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.976, 0.989),
        fontsize=11,
        handlelength=1.85,
    )
    for cell, tag in zip(layout, TITLES, strict=True):
        stack = cell.subgridspec(2, 1, height_ratios=[1.85, 1.0], hspace=0.14)
        ax = fig.add_subplot(stack[0])
        sub = fig.add_subplot(stack[1], sharex=ax)
        panel = sorted(series[tag], key=lambda r: int(r["budget"]))
        budgets = np.array([int(r["budget"]) // 1000 for r in panel])
        x = np.log2(budgets)
        require(np.all(np.diff(x) == 1), "Curves require consecutive doublings")
        ax.set_title(TITLES[tag], loc="left", fontsize=14, pad=10)
        peak = np.flatnonzero([int(r["archived_peak"]) for r in panel])

        def values(key):
            return np.array([float(r[key]) for r in panel])

        for a, qty in [(ax, "得分"), (sub, "净遗忘")]:
            a.set_xlim(x[0] - 0.2, x[-1] + 0.2)
            a.yaxis.set_major_locator(MaxNLocator(nbins=5 if a is ax else 3, steps=[1, 2, 2.5, 5, 10]))
            a.set_ylabel(qty, labelpad=8, fontsize=10, color=MUTED)
            a.grid(axis="y", lw=0.65, color=GRID)
            a.tick_params(axis="both", length=0, labelsize=10, pad=5)
            if len(peak):
                a.axvline(x[peak[0]], color="#A5B8C1", lw=1, ls=":", zorder=0)
        for key, _, color, mark, ls in marks:
            ax.plot(
                x,
                values(key),
                color=color,
                marker=mark,
                ls=ls,
                lw=1.6 if key == "M" else 2,
                ms=7 if key == "S" else 5.2,
                markerfacecolor="none" if key == "S" else color,
                markeredgewidth=1.0 if key == "S" else 0,
                zorder={"S": 4, "M": 1}.get(key, 3),
            )
        ax.tick_params(labelbottom=False)
        ax.margins(y=0.14)
        sub.axhline(0, color="#889FAA", lw=1)
        sub.fill_between(x, values("F_lo"), values("F_hi"), facecolor=GOLD, alpha=0.15)
        sub.plot(x, values("F"), color=GOLD, lw=1.7, marker="D", ms=4.2)
        sub.set_xticks(x, labels=[f"{k}k" for k in budgets])
        sub.margins(y=0.12)
    fig.text(
        0.045,
        0.021,
        "横轴为累计监督样本暴露次数。净遗忘大于零表示后续训练后得分较低，阴影为按提示分组的配对 95% 区间。",
        fontsize=10.6,
        color=MUTED,
    )
    save(plt, fig, out, label)


def stage_groups(rows, bench):
    groups = defaultdict(list)
    for r in rows:
        if r["tag"].endswith(bench):
            groups[(r["tag"], int(r["low"]), int(r["high"]))].append(r)
    result = []
    for key in sorted(groups, key=lambda x: (list(TITLES).index(x[0]), *x[1:])):
        tag = key[0]
        cohort = sorted(groups[key], key=lambda r: int(r["stage"]))
        n = 8 if bench == "trace" else 10
        require([int(r["stage"]) for r in cohort] == list(range(1, n + 1)), "Incomplete stage comparison")
        title = TITLES[tag] + "    " + span(cohort[0])
        result.append((title, [(r["learned"].replace("_", " "), r) for r in cohort]))
    return result


def cohort_rows(rows, tag):
    panel = sorted(
        (r for r in rows if r["tag"] == tag and r["task"] == "all"), key=lambda r: int(r["budget"])
    )
    budgets = [32000, 64000, 128000, 256000] + ([] if tag == "inkling-trace" else [512000])
    require(
        [int(r["budget"]) for r in panel] == budgets
        and len({(r["common"], r["eligible"]) for r in panel}) == 1
        and all(0 < int(r["common"]) <= int(r["eligible"]) for r in panel)
        and all(0 <= int(r[k]) <= int(r["common"]) for r in panel for k in ("lost", "wrong_S")),
        "Missing long budget, changing cohort, or invalid error count",
    )
    return panel


def cohort_plot(plt, rows, out):
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(13.1, 8.0))
    fig.subplots_adjust(left=0.073, right=0.965, top=0.813, bottom=0.123, wspace=0.2, hspace=0.49)
    fig.text(0.047, 0.937, "固定已学会的题目后，终点答错的比例", fontsize=20)
    fig.text(
        0.047,
        0.891,
        "分别取从 32k 到末档、各档刚学完均答对的二值旧任务题目。标注为本机失答题数。",
        color=MUTED,
    )
    series = [cohort_rows(rows, tag) for tag in TITLES]
    ymax = ceil(
        max(100 * int(r[k]) / int(r["common"]) for rows in series for r in rows for k in ("lost", "wrong_S"))
    )
    for ax, title, panel in zip(axes.flat, TITLES.values(), series, strict=True):
        count = int(panel[0]["common"])
        ax.set_title(
            f"{title}     {count:,} / {int(panel[0]['eligible']):,} 题", loc="left", fontsize=13, pad=9
        )
        x = np.arange(len(panel))
        p = 100 * np.array([int(row["lost"]) for row in panel]) / count
        s = 100 * np.array([int(row["wrong_S"]) for row in panel]) / count
        ax.plot(x, p, marker="o", lw=2.2, color=BLUE, ms=6, label="本机终点 P")
        ax.plot(
            x, s, marker="D", color=GOLD, ls="--", lw=1.3, markerfacecolor="none", ms=7, label="原机终点 S"
        )
        for i, r in enumerate(panel):
            ax.text(
                i, max(p[i], s[i]) + 0.25, str(r["lost"]), ha="center", va="bottom", fontsize=11, color=BLUE
            )
        if len(panel) == 4:
            ax.text(4, 0.5, "未测", color=MUTED, ha="center", va="center", fontsize=10)
        ax.set_xticks(range(5), ["32k", "64k", "128k", "256k", "512k"])
        ax.set_xlim(-0.2, 4.2)
        ax.set_ylim(-0.07, ymax + 0.7)
        ax.set_yticks(range(ymax + 1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.tick_params(axis="both", length=0, pad=7)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.975),
        frameon=False,
    )
    fig.text(
        0.047,
        0.033,
        "Multi-depth Fisher   /   横轴为监督样本暴露次数。题目按本机即时得分固定，原机仅用于复核终点。各面板独立选题。",
        color=MUTED,
        fontsize=10.5,
    )
    save(plt, fig, out, "fixed-cohort")


def build(report, out):
    plt = setup()
    contrasts = read_csv(report / "contrasts.csv")
    detail = read_csv(report / "by-task.csv")
    rows = read_csv(report / "budgets.csv")
    intro = "每行的即时表现变化与保留贡献之和等于终点变化。负值减少分数，正值增加分数。"
    groups = headline(contrasts)
    forest(
        plt,
        groups,
        out,
        "changes",
        "增加训练量后的终点变化分解",
        "星号表示以原机串行最高点为参照。另列 128k → 256k 和可用的 256k → 512k。即时表现与保留贡献相加得到终点变化。",
    )
    forest(
        plt,
        groups,
        out,
        "loss-gain",
        "同一题目从刚学完到终点的丢分和得分",
        "按高预算减低预算计算。红色表示增加净遗忘，绿色表示减少净遗忘。星号表示以原机串行最高点为参照。",
        gross=True,
    )
    for bench, title, focus in [
        (
            "trace",
            "TRACE 各任务从峰值预算到 256k 的变化",
            [("ouro-trace", 64, 256), ("inkling-trace", 32, 256)],
        ),
        ("crg", "CRG 各任务从 256k 到 512k 的变化", [("ouro-crg", 256, 512), ("inkling-crg", 256, 512)]),
    ]:
        forest(plt, tasks(contrasts, detail, focus), out, bench + "-tasks", title, intro)
    forest(
        plt,
        tasks(contrasts, detail, [("ouro-trace", 64, 512)]),
        out,
        "trace-last",
        "Ouro × TRACE 的最高点预算与末档对比",
        intro,
    )
    if (report / "stages.csv").is_file():
        steps = read_csv(report / "stages.csv")
        for bench in ("trace", "crg"):
            forest(
                plt,
                stage_groups(steps, bench),
                out,
                bench + "-stages",
                bench.upper() + " 每个训练阶段对终点分差的贡献",
                "每行是学新任务时的即时分差与旧任务保留贡献，均除以任务总数。同一组内逐列求和得到整体分解。",
            )
    if (report / "fixed-cohort.csv").is_file():
        cohort_plot(plt, read_csv(report / "fixed-cohort.csv"), out)
    curves(plt, rows, out, "fisher", 1, "all-budgets")
    curves(plt, rows, out, "fisher", 16, "long-budgets")
    curves(plt, rows, out, "inflora", 1, "inflora-budgets")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=REPORT)
    cli.add_argument("--output", type=Path, default=REPORT / "figures")
    opt = cli.parse_args()
    build(opt.report, opt.output)
