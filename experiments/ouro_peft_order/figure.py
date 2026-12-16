"""Vector and raster figures from the published grid and per-task counts."""

from argparse import ArgumentParser
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .protocol import TASKS, require
from .report import fmt
from .tables import NAMES, pct

COLORS = {"s": "#3858aa", "o": "#087963", "m": "#bc570d"}
MARKERS = {"s": "s", "o": "o", "m": "^"}
DASHES = {"s": "--", "o": "-", "m": (0, (4, 1.4, 1, 1.4))}
INK, MUTED, RULE = "#122944", "#475c73", "#d8e1e7"
LABELS = ["Base conversion", "Binary alternation", "Binary matrix", "Caesar cipher", "Cryptarithm",
          "Isomorphic strings", "Water jugs", "Rotate matrix", "String manipulation", "AB"]


def read_table(root, name):
    with (root/f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax, axis):
    for name, spine in ax.spines.items():
        spine.set_visible(name in ("bottom", "left"))
        spine.set_color(RULE)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=RULE, lw=.7)
    ax.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=10)


def draw(folder):
    grid, tasks = (read_table(folder, n) for n in ("grid", "tasks"))
    macro = {a: [pct(int(x["correct"])) for x in grid if x["arm"] == a]
             for a in {x["arm"] for x in grid}}
    require(len(macro) == 6 and all(len(x) == 11 for x in macro.values()), "Incomplete grid")
    final = {(r["arm"], r["task"]): pct(int(r["F_correct"]), int(r["count"])) for r in tasks}
    for a, y in macro.items():
        require(math.isclose(y[-1], sum(final[a, t] for t in TASKS)/10), a)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "font.size": 10})
    fig = plt.figure(figsize=(12.3, 10.0), facecolor="white")
    fig.text(.055, .949, "CRG performance during and after training", fontsize=19, weight="bold")
    fig.text(.055, .916, "Ouro-1.4B Base   /   4 loops   /   10 tasks   /   256 development examples per task",
             fontsize=11, color=MUTED)
    lines = [Line2D([], [], color=COLORS[k], marker=MARKERS[k], linestyle=DASHES[k], lw=2,
                    markeredgecolor="white", markeredgewidth=.6, markersize=7, label=NAMES[k]) for k in "som"]
    fig.legend(handles=lines, frameon=False, ncols=3, loc="center left", bbox_to_anchor=(.045, .877),
               fontsize=11, handlelength=3, columnspacing=3.5)
    upper = min(100, 10*math.ceil((max(max(y) for y in macro.values())+4)/10))
    for j, epoch in enumerate((1, 3)):
        x0, width = .179+.423*j, .36
        ax = fig.add_axes([x0, .572, width, .222])
        style(ax, "y")
        ax.set_ylim(0, upper)
        ax.set_xlim(-.2, 10.2)
        ax.set_xticks(range(0, 11, 2), [f"{i*1.6*epoch:g}" for i in range(0, 11, 2)])
        ax.set_yticks(range(0, upper+1, 10))
        if not j:
            ax.set_ylabel("Mean pass@1 (%)", fontsize=11)
        ax.set_xlabel("Training examples seen (thousands)", labelpad=6)
        ax.set_title(f"{epoch} epoch{'s' if epoch > 1 else ''} per task", pad=12, fontsize=13)
        for k in "som":
            y = macro[k+str(epoch)]
            ax.plot(range(11), y, color=COLORS[k], marker=MARKERS[k], ms=6, markeredgecolor="white",
                    markeredgewidth=.7, linewidth=2., linestyle=DASHES[k])
        fig.text(x0, .491, "Final mean", size=10, color=MUTED)
        for i, k in enumerate("som"):
            fig.text(x0+.093+.093*i, .491, fmt(macro[k+str(epoch)][-1])+"%", color=COLORS[k],
                     size=11, weight="bold")
        axis = fig.add_axes([x0, .118, width, .302])
        style(axis, "x")
        axis.set_title(f"Final model  ·  {1000*epoch:,} updates", pad=10, fontsize=11)
        for i in range(0, 10, 2):
            axis.axhspan(i-.5, i+.5, color="#f3f6f9", zorder=-1)
        axis.set_xlim(-2, 102)
        axis.set_xticks([0, 20, 40, 60, 80, 100])
        axis.set_xlabel("Task pass@1 (%)", labelpad=6)
        axis.set_ylim(9.5, -.5)
        axis.set_yticks(range(10), LABELS if not j else [""]*10)
        for offset, k in zip((-.23, 0, .23), "som", strict=True):
            x = [final[k+str(epoch), t] for t in TASKS]
            axis.scatter(x, [m+offset for m in range(10)], marker=MARKERS[k], s=36,
                         color=COLORS[k], linewidth=.5, edgecolors="white", zorder=3)
    fig.text(.055, .031, "All runs use rank 8 per update. LoopLoRA retains ten branches at the endpoint. "
             "Points show single-seed observations.", fontsize=9.5, color=MUTED)
    fig.savefig(folder/"curves.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(folder/"curves.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    draw(cli.parse_args().folder)
