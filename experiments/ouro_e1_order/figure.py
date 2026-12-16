"""Paper-size vector and raster figures from the four audited CSV tables."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from .protocol import HERE, TASKS, require


def make_figure(folder, stem):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    def table(name):
        with (folder/f"{name}.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    grid = table("grid")
    local = [r for r in table("local") if r["task"] == "macro"]
    final = table("final")[:-1]
    require(len(grid) == 11 and len(local) == 3 and tuple(r["task"] for r in final) == TASKS,
            "Expected all planned curves and endpoints")
    colors = ("#00698a", "#b64d1b")
    ink, muted, faint = "#172e3d", "#435e6c", "#d9e2e7"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": ink,
                         "text.color": ink, "xtick.color": muted, "ytick.color": muted,
                         "axes.edgecolor": faint, "axes.linewidth": .7, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "E1-order"})
    fig = plt.figure(figsize=(10.55, 3.93))
    axes = [fig.add_axes(bounds) for bounds in
            ((.057, .23, .241, .555), (.351, .23, .215, .555), (.766, .23, .217, .555))]
    titles = ("A   Global progress", "B   Matched task exposure", "C   Final scores by task")
    markers = [dict(color=colors[0], marker="o", mfc="white", mew=1.1, ms=4.4, ls="-"),
               dict(color=colors[1], marker="s", mfc=colors[1], mew=.5, ms=3.9, ls=(0, (3, 2)))]
    arms = ("seq", "mix")
    tops = [float(r[a+"_pct"]) for r in grid+local for a in arms]
    upper = min(100, int((max(tops)+12)//10)*10)
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_title(titles[i], loc="left", pad=10, fontsize=9.6, fontweight="bold")
    for i, ax in enumerate(axes[:2]):
        values = grid if i == 0 else [grid[0], *local]
        x = [int(r["total_examples"])/1000 for r in grid] if i == 0 else [0, 1, 2, 3]
        for a, style in zip(arms, markers, strict=True):
            ax.plot(x, [float(r[a+"_pct"]) for r in values], lw=1.5, **style, clip_on=False)
        ax.grid(axis="y", linewidth=.65, color=faint)
        ax.set_ylim(0, upper)
        ax.set_yticks(range(0, upper+1, 10 if upper <= 60 else 20))
        ax.set_xticks(x[::2] if i == 0 else x)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Training examples seen (thousands)" if i == 0 else "Epochs completed per task",
                      labelpad=6)
        ax.margins(x=.035)
    axes[0].set_ylabel("Macro pass@1 (%)", labelpad=5)
    ax = axes[2]
    for j, r in enumerate(final):
        vals = [float(r[a+"_pct"]) for a in arms]
        ax.plot(vals, [j, j], color="#9fb2bd", lw=1.4, zorder=1)
        for v, style in zip(vals, markers, strict=True):
            ax.plot([v], [j], **style, zorder=2, clip_on=False)
    ax.grid(axis="x", linewidth=.65, color=faint)
    ax.set_yticks(range(10), [r["task"] for r in final], fontsize=8)
    ax.set_ylim(9.5, -.5)
    ax.set_xlim(-1, 101)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Pass@1 at step 3,000 (%)", labelpad=6)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], **s, lw=1.5) for s in markers]
    fig.legend(handles, ["Sequential", "Mixed"], ncol=2, bbox_to_anchor=(.99, .995),
               loc="upper right", frameon=False, fontsize=9.2, handlelength=2.3, columnspacing=1.8)
    fig.text(.018, .939, "CRG Algorithmic    /    Ouro-1.4B Base    /    Full SFT at d = 4",
             fontsize=10.4, weight="bold")
    fig.text(.018, .045,
             "Dev set, 256 prompts per task.  A averages all tasks at each global step.  "
             "B averages each task at its own epoch boundary.  C follows the sequential order.",
             fontsize=8.1, color=muted)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE/"report")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    make_figure(args.folder, args.out or args.folder/"curves")
