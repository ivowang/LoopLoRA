"""Publication plots. Every marker is a measured task score, at its exact coordinates."""

from argparse import ArgumentParser
from pathlib import Path

from .protocol import GRID, MIX, TASKS, require
from .report import LABELS, NAMES, read_series

INK = "#132B42"
MUTED = "#455C70"
GRID_LINE = "#D9E1E9"
# The order is also the fixed continual-learning task order. Hollow diamonds and
# plus signs remain distinguishable even when Caesar and Cryptarithm coincide.
COLORS = ("#67751A", "#2C60C4", "#CD461B", "#716884", "#232C36",
          "#10826E", "#A23886", "#0089B4", "#8348C3", "#BE7520")
MARKERS = ("v", "s", "o", "D", "+", "^", ">", "X", "h", "*")
STYLES = ("-", "-", "-", (0, (3, 3)), (3, (3, 3)), "-", "-", "-", "-", "-")
WIDTHS = (1.5, 1.9, 1.9, 1.55, 1.55, 1.9, 1.75, 1.95, 1.8, 1.95)
SIZES = (5.4, 5.6, 6.3, 6.2, 6.5, 6.5, 6.7, 6.4, 7.2, 9.6)
EXPLAIN = {MIX: "Eight checkpoints from one training run",
           "cl": "Final models from eight independent runs"}


def style(i, compact=False):
    factor = .66 if compact else 1.
    return dict(color=COLORS[i], linewidth=factor*WIDTHS[i], marker=MARKERS[i], markersize=factor*SIZES[i],
                markeredgecolor=COLORS[i] if i in (3, 4) else "white",
                markeredgewidth=factor*(1.3 if i in (3, 4) else .65),
                markerfacecolor="none" if i in (3, 4) else COLORS[i],
                linestyle=STYLES[i], solid_capstyle="round")


def axes(ax, mode, values, compact=False):
    ax.set_xscale("log", base=2)
    ax.set_xlim(GRID[0]/1.16, GRID[-1]*1.16)
    ax.set_ylim(-3, 103)
    ax.set_xticks(GRID, [f"{n//1000}k" for n in GRID])
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="both", length=0, labelsize=7.2 if compact else 10.5,
                   pad=3 if compact else 7, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID_LINE, linewidth=.75)
    ax.grid(axis="x", color="#ECF0F4", linewidth=.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.get_xticklabels()[4].set_fontweight("bold")
    ax.get_xticklabels()[4].set_color(INK)
    ax.set_xlabel("Training examples seen", fontsize=8.3 if compact else 11.5, color=INK,
                  labelpad=3.5 if compact else 10)
    if not compact or mode == MIX:
        ax.set_ylabel("Dev pass@1 (%)", fontsize=8.3 if compact else 11.5, color=INK,
                      labelpad=3 if compact else 8)
    if compact:
        panel = "(a)" if mode == MIX else "(b)"
        ax.set_title(f"{panel}  {NAMES[mode]}", fontsize=9.3, weight="bold", pad=5)
    else:
        ax.text(0, 1.15, NAMES[mode], size=16.5, weight="bold", transform=ax.transAxes, ha="left")
        ax.text(0, 1.068, EXPLAIN[mode], size=10.8, color=MUTED, transform=ax.transAxes, ha="left")
    handles = {}
    for i in (0, 1, 2, 5, 6, 7, 8, 9, 3, 4):
        task = TASKS[i]
        y = [values[b][task] for b in GRID]
        line, = ax.plot(GRID, y, label=LABELS[i], **style(i, compact))
        line.set_gid(mode+"-"+task)
        require(list(line.get_xdata()) == list(GRID) and list(line.get_ydata()) == y,
                "Changed graph coordinates")
        handles[i] = line
    require(len(ax.lines) == 10, "One trace per task")
    return [handles[i] for i in range(len(TASKS))]


def draw(data, modes, compact=False):
    from matplotlib import pyplot as plt
    single = len(modes) == 1
    size = (8.6, 7.05) if single else (14.6, 6.75)
    fig = plt.figure(figsize=(7.05, 3.72) if compact else size, facecolor="white")
    for idx, mode in enumerate(modes):
        box = [.103, .338, .86, .518] if single else [.061+.495*idx, .264, .418, .588]
        if compact:
            box = [.074+.475*idx, .266, .422, .654]
        handles = axes(fig.add_axes(box), mode, data[mode], compact)
    # Legend in row-major task order.
    order = (0, 2, 4, 6, 8, 1, 3, 5, 7, 9) if single else (0, 5, 1, 6, 2, 7, 3, 8, 4, 9)
    if compact:
        fig.legend(handles=[handles[i] for i in order], loc="center", ncols=5, frameon=False,
                   bbox_to_anchor=(.51, .072), fontsize=7.25, handlelength=1.8, handletextpad=.45,
                   columnspacing=1.2, labelspacing=.57)
        return fig
    fig.legend(handles=[handles[i] for i in order], loc="center", ncols=2 if single else 5,
               bbox_to_anchor=(.51, .13 if single else .097), frameon=False, fontsize=10.5,
               handlelength=2.2, handletextpad=.58, columnspacing=4.3 if single else 2.3,
               labelspacing=.4 if single else .65)
    text = "Ouro-1.4B Base   ·   d = 4   ·   256 dev examples per task   ·   16k = one epoch"
    fig.text(.5, .019, text, color=MUTED, fontsize=9.4, ha="center")
    return fig


def render(folder, dest):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "ouro-crg",
                         "text.color": INK})
    data = read_series(folder)
    dest.mkdir(parents=True, exist_ok=True)
    for name, modes in (("curves", (MIX, "cl")), ("paper", (MIX, "cl")),
                        ("mixed", (MIX,)), ("sequential", ("cl",))):
        fig = draw(data, modes, compact=name == "paper")
        for ext, meta in (("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})):
            path = dest/f"{name}.{ext}"
            fig.savefig(path, dpi=360 if name == "paper" else 240, metadata=meta)
            if ext == "svg":
                # Separate path commands by a newline, without trailing spaces in Git.
                path.write_text("".join(line.rstrip()+"\n" for line in path.read_text().splitlines()))
        plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--dest", type=Path)
    args = cli.parse_args()
    render(args.folder, args.dest or args.folder)
