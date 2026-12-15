"""Paper figures from fully audited tables. Matplotlib is only needed here."""

import argparse
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .analysis import SEEDS
from .common import DEPTHS, HERE, TASKS, read

INK, MUTE, GRID = "#162635", "#485A6A", "#DBE2E7"
SEED_PALETTE = ("#00746A", "#B85421", "#5463A6")
DEPTH_PALETTE = ("#3767A5", "#B35422", "#127B6D")
MARKERS = ("o", "s", "^")
TASK_LABELS = ("Base conversion", "Binary alternation", "Binary matrix", "Caesar cipher",
               "Cryptarithm", "Isomorphic strings", "Jugs", "Rotate matrix", "String manipulation")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": MUTE, "axes.edgecolor": "#9AAAB6",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.color": MUTE, "ytick.color": MUTE, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.linewidth": .7, "axes.axisbelow": True, "figure.facecolor": "white",
        "axes.facecolor": "white", "legend.frameon": False, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 240, "mathtext.fontset": "dejavusans",
    })


def panel(ax, letter, title, *, axis="y"):
    ax.grid(axis=axis, linewidth=.7, color=GRID)
    ax.set_title(f"({letter})   {title}", loc="left", color=INK, fontsize=10.5, weight="bold", pad=12)
    ax.tick_params(axis="both", pad=5)


def scale(ax, values, *, zero=False):
    data = [v for v in values if v is not None and math.isfinite(v)]
    if not data:
        return
    lo, hi = min(data), max(data)
    margin = max((hi-lo)*.17, .35)
    bottom = min(0., lo-margin) if zero else lo-margin
    ax.set_ylim(bottom, hi+margin)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    if bottom < 0 < hi+margin:
        ax.axhline(0, lw=.9, color="#8999A5", zorder=1)


def by_seed(ax, runs, getter):
    values = []
    for j, run in enumerate(runs):
        y = [getter(run, str(d)) for d in DEPTHS]
        values.extend(y)
        ax.plot(DEPTHS, y, color=SEED_PALETTE[j], marker=MARKERS[j], markersize=6,
                markeredgecolor="white", markeredgewidth=.7, label=f"Seed {run['seed']}",
                lw=1.9 if j == 0 else 1.35, ls=("-", "--", "-.")[j])
    scale(ax, values)


def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Creator": "LoopLoRA"})
    fig.savefig(out/f"{name}.png", metadata={"Software": "LoopLoRA"})
    plt.close(fig)


def overview(out, runs):
    fig, axes = plt.subplots(1, 3, figsize=(10.35, 3.45))
    fig.subplots_adjust(left=.062, right=.973, top=.815, bottom=.26, wspace=.39)
    a, b, c = axes
    panel(a, "a", "Net forgetting")
    panel(b, "b", "Old-task accuracy")
    panel(c, "c", "Lost on shared items")
    for axis in axes:
        axis.set_xlim(1.72, 4.28)
        axis.set_xticks(DEPTHS)
        axis.set_xlabel("Loop depth", labelpad=5)
    by_seed(a, runs, lambda r, d: r["depths"][d]["old"]["forgetting"])
    a.set_ylabel("−BWT (percentage points)")
    by_seed(c, runs, lambda r, d: r["common"]["scores"][d]["micro"])
    c.set_ylabel("Correct → wrong (%)")
    for j, (metric, name) in enumerate((("immediate_pct", "Immediate"), ("final_pct", "Final"))):
        color = (INK, "#8B5690")[j]
        points = [[r["depths"][str(d)]["old"][metric] for r in runs] for d in DEPTHS]
        means = list(map(mean, points))
        error = [[m-min(row) for row, m in zip(points, means, strict=True)],
                 [max(row)-m for row, m in zip(points, means, strict=True)]]
        b.errorbar(DEPTHS, means, yerr=error, color=color, label=name, marker=("D", "o")[j],
                   capsize=3, elinewidth=1.1, lw=1.65, markersize=5.5, markeredgewidth=.9)
    b.set_ylabel("Pass@1 (%)")
    b.yaxis.set_major_locator(MaxNLocator(nbins=5))
    b.set_ylim(0, b.get_ylim()[1]*1.08)
    handles, names = a.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.268, -.005), ncol=3,
               columnspacing=1.5, handlelength=2.5)
    handles, names = b.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.736, -.005), ncol=2,
               columnspacing=1.5, handlelength=2.5)
    save(fig, out, "depth")


def diagnostic(out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.12, 1.]})
    fig.subplots_adjust(left=.069, right=.967, top=.86, bottom=.235, wspace=.58)
    a, b = axes
    panel(a, "a", "Forgetting as new tasks arrive")
    panel(b, "b", "Final forgetting by old task", axis="x")
    a.set_ylabel("−BWT (percentage points)")
    a.set_xlabel("Number of tasks trained", labelpad=6)
    b.set_xlabel("Immediate − final pass@1 (percentage points)", labelpad=6)
    a.set_xticks(range(2, 11))
    b.set_yticks(range(9), TASK_LABELS)
    b.invert_yaxis()
    b.spines["bottom"].set_visible(False)
    b.tick_params(axis="y", labelsize=8.7)
    b.axvline(0, color="#8999A5", lw=1., zorder=1)
    yvals = []
    for j, d in enumerate(DEPTHS):
        series = [run["depths"][str(d)] for run in runs]
        y = [mean(x["trajectory"][str(k)]["forgetting"] for x in series) for k in range(2, 11)]
        yvals.extend(y)
        opts = dict(marker=MARKERS[j], color=DEPTH_PALETTE[j], markersize=5.8,
                    markeredgecolor="white", markeredgewidth=.7, label=f"d = {d}")
        a.plot(range(2, 11), y, lw=1.65, **opts)
        x = [mean(z["per_task"][t]["forgetting"] for z in series) for t in TASKS[:-1]]
        b.plot(x, [i+.19*(j-1) for i in range(9)], ls="none", **opts)
    scale(a, yvals, zero=True)
    b.set_ylim(8.6, -.6)
    b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(.5, .003), columnspacing=1.7, handlelength=2.5)
    save(fig, out, "diagnostics")


def render(out):
    style()
    runs = [read(out/f"seed{s}"/"summary.json") for s in SEEDS]
    if [r["seed"] for r in runs] != list(SEEDS):
        raise ValueError("Incomplete seed series")
    overview(out, runs)
    diagnostic(out, runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE/"report")
    args = cli.parse_args()
    render(args.out)
