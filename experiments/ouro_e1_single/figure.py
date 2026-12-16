"""Vector and raster figure from the verified per-task and learning-curve tables."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from .protocol import END, GRID, HERE, TASKS, require
from .report import fmt


def plot(folder):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    def load(name):
        with (folder/f"{name}.csv").open(newline="") as src:
            return list(csv.DictReader(src))

    grid, tasks = load("grid"), load("tasks")
    require([int(r["step"]) for r in grid] == list(GRID) and
            [r["task"] for r in tasks] == [*TASKS, "macro"], "Incomplete curves")
    macro = tasks.pop()
    ink, muted, line = "#142f41", "#47616d", "#d5e0e4"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": line,
                         "axes.linewidth": .8, "xtick.color": muted, "ytick.color": muted,
                         "pdf.fonttype": 42})
    styles = dict(seq=dict(color="#006988", marker="o", ms=5, mfc="white", mew=1.25, ls="-"),
                  mix=dict(color="#ab451c", marker="s", ms=4, mew=.6, ls=(0, (3, 2))))
    fig = plt.figure(figsize=(11.1, 4.42))
    a, b, c = [fig.add_axes(box) for box in ((.06, .245, .246, .548), (.371, .245, .19, .548),
                                              (.757, .245, .223, .548))]
    fig.text(.017, .929, "CRG Algorithmic    /    Ouro-1.4B Base    /    One epoch of full SFT at d = 4",
             fontsize=11, weight="bold")
    handles = [Line2D([], [], lw=1.7, **style) for style in styles.values()]
    fig.legend(handles, ["Sequential", "Mixed"], ncol=2, bbox_to_anchor=(.995, .987),
               loc="upper right", frameon=False, fontsize=10, handlelength=2.3, columnspacing=1.6)
    labels = ("A   Matched sample count", "B   Task completion vs. end", "C   Final scores by task")
    for ax, text in zip((a, b, c), labels):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
        ax.set_title(text, fontsize=10.2, fontweight="bold", loc="left", pad=10)
    x = [int(r["examples"])/1000 for r in grid]
    h = max([float(r[k+"_pct"]) for k in styles for r in grid]+
            [float(macro[k+"_a_pct"]) for k in styles])
    top = min(100, (int((h+3)/10)+1)*10)
    for ax in a, b:
        ax.grid(axis="y", color=line, lw=.7)
        ax.set_ylim(0, top)
        ax.set_yticks(range(0, top+1, 10 if top <= 60 else 20))
    for k, style in styles.items():
        a.plot(x, [float(r[k+"_pct"]) for r in grid], lw=1.7, clip_on=False, **style)
        y = [float(macro[f"{k}_{t}_pct"]) for t in ("a", "f")]
        b.plot([0, 1], y, lw=1.7, clip_on=False, **style)
    for j, label in enumerate(("a", "f")):
        values = {k: float(macro[f"{k}_{label}_pct"]) for k in styles}
        low, high = sorted(values, key=values.get)
        gap = values[high]-values[low]
        shift = max(0., (top*.089-gap)/2)
        for k, adjust in ((low, -shift), (high, shift)):
            v = values[k]
            b.annotate(fmt(v), (j, v+adjust), color=styles[k]["color"], va="center",
                       ha="left" if j else "right", xytext=(6 if j else -6, 0),
                       textcoords="offset points", fontsize=8.7, weight="bold")
    a.set_ylabel("Macro pass@1 (%)")
    a.set_xlim(-.2, 16.35)
    a.set_xticks(x[::2], [f"{v:g}k" if v else "0" for v in x[::2]])
    a.set_xlabel("Training examples seen", labelpad=7)
    b.set_xlim(-.48, 1.48)
    b.set_xticks([0, 1], ["Task end¹", "Run end"])
    b.set_xlabel("Evaluation point", labelpad=7)
    c.grid(axis="x", color=line, lw=.7)
    c.spines["left"].set_visible(False)
    for j, row in enumerate(tasks):
        values = [float(row[k+"_f_pct"]) for k in styles]
        c.plot(values, [j, j], lw=1.6, color="#9fb1b8", zorder=1)
        for v, style in zip(values, styles.values()):
            c.plot(v, j, zorder=2, clip_on=False, **style)
    c.set_ylim(9.6, -.6)
    c.set_yticks(range(len(tasks)), TASKS, fontsize=8.25)
    c.set_xticks([0, 25, 50, 75, 100])
    c.set_xlim(-2, 102)
    c.set_xlabel(f"Pass@1 at step {END:,} (%)", labelpad=7)
    fig.text(.017, .082, "Each point in A averages the same 2,560 development questions across ten tasks.  "
             "Task order in C follows the sequential run.", fontsize=8.7, color=muted)
    fig.text(.017, .035, "¹ We average each task’s score at its own last batch.  "
             "Remaining steps range from 0 to 900 for sequential training and 0 to 49 for mixed training.",
             fontsize=8.7, color=muted)
    fig.savefig(folder/"curves.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(folder/"curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE/"report")
    plot(cli.parse_args().folder)
