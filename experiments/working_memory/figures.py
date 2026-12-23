"""Build the paper figure and offline explorer from the checked task panel. Uses no weights."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PANELS = {"ouro-trace": "Ouro  /  TRACE", "inkling-trace": "Inkling  /  TRACE",
          "ouro-crg": "Ouro  /  CRG", "inkling-crg": "Inkling  /  CRG"}
DISPLAY = ("wm", "lora", "wm-lora", "inflora", "wm-inflora")
INK, MUTED, GRID = "#182535", "#566672", "#dbe2e5"
SINGLE, CONTROL, JOINT = "#7b579d", "#b26908", "#006c8d"


def html(data):
    template = (HERE / "trajectory-view.html").read_text(encoding="utf8")
    if template.count("__RECORDS__") != 1:
        raise ValueError("Missing or ambiguous data slot.")
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return template.replace("__RECORDS__", encoded.replace("<", r"\u003c"))


def check(series, n):
    values = series["rows"]
    if len(values) != n or any(len(row) != n for row in values):
        raise ValueError("Missing rows or columns in plot data.")
    final = mean(values[-1])
    immediate = mean(row[i] for i, row in enumerate(values))
    bwt = mean(values[-1][i] - values[i][i] for i in range(n-1))
    for k, v in (("average", final), ("immediate", immediate), ("bwt", bwt)):
        if not isclose(series[k], v, rel_tol=0., abs_tol=1e-9):
            raise ValueError("Inconsistent figure summary.")


def validate(data):
    if set(data["runs"]) != set(PANELS) or set(data["labels"]) != set(DISPLAY):
        raise ValueError("Incomplete study design in plot data.")
    for key, panel in data["runs"].items():
        size = 8 if key.endswith("trace") else 10
        if len(set(panel["order"])) != size or len(panel["order"]) != size or set(panel["series"]) != set(DISPLAY):
            raise ValueError("Incomplete comparison panel.")
        for series in panel["series"].values():
            check(series, size)


def figure(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.65))
    fig.subplots_adjust(left=.03, right=.98, top=.82, bottom=.13, wspace=.075, hspace=.51)
    fig.text(.03, .93, "Immediate and final task scores", weight="bold", fontsize=16)
    fig.text(.03, .884, "Mean over tasks at the native last readout   /   Seed 11   /   vLLM eager",
             color=MUTED, fontsize=10)
    handles = [Line2D([0], [0], marker="o", markerfacecolor="white", markeredgecolor=INK,
                      ls="none", label="Immediate"),
               Line2D([0], [0], marker="o", color=INK, ls="none", label="Final")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.97, .964), ncol=2,
               frameon=False, handletextpad=.15, columnspacing=1.0, fontsize=10)
    for ax, (key, title), index in zip(axes.flat, PANELS.items(), "ABCD", strict=True):
        ax.set_xlim(-42, 134)
        ax.set_ylim(-.65, 5.08)
        ax.set_yticks([])
        ticks = [0, 20, 40, 60, 80, 100]
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", length=0, labelsize=8, pad=1)
        ax.set_title(index + "    " + title, loc="left", pad=7, fontsize=11, color=INK, weight="bold")
        ax.vlines(ticks, -.36, 4.38, color=GRID, lw=.7, zorder=1)
        ax.hlines([1.5, 3.5], -42, 134, color=GRID, lw=.5, zorder=1)
        ax.text(117, 4.85, "Final", ha="right", va="center", fontsize=8, color=MUTED)
        ax.text(134, 4.85, "BWT", ha="right", va="center", fontsize=8, color=MUTED)
        panel = data["runs"][key]["series"]
        decimals = 2 if key.endswith("trace") else 3
        for i, name in enumerate(DISPLAY):
            y = 4-i
            item = panel[name]
            color = (SINGLE if name == "wm" else JOINT if name.startswith("wm-") else CONTROL)
            start, final = item["immediate"], item["average"]
            ax.text(-42, y, data["labels"][name], ha="left", va="center", fontsize=9, color=INK)
            ax.plot([start, final], [y, y], color=color, lw=2.4, alpha=.72, solid_capstyle="round", zorder=2)
            ax.scatter([start], [y], s=42, marker="o", facecolors="white", edgecolors=color, lw=1.3, zorder=3)
            ax.scatter([final], [y], s=23, marker="o", color=color, lw=0, zorder=4)
            ax.text(117, y, f"{final:.{decimals}f}", ha="right", va="center", color=INK, fontsize=8.6)
            ax.text(134, y, f"{item['bwt']:+.2f}", ha="right", va="center", color=MUTED, fontsize=8.6)
    fig.text(.03, .044, "TRACE: strict OP, 8 tasks.   CRG: pass@1, 10 tasks.   "
             "BWT averages final minus immediate scores over all except the last task (points).",
             color=MUTED, fontsize=9)
    for extension in ("pdf", "png"):
        meta = {"Creator": "LoopLoRA", "CreationDate": None, "ModDate": None} if extension == "pdf" else {}
        fig.savefig(out / f"immediate-final.{extension}", dpi=200, metadata=meta)
    plt.close(fig)


def main(out):
    data = json.loads((out / "trajectories.json").read_bytes())
    validate(data)
    page = html(data)
    (out / "trajectories.html").write_text(page, encoding="utf8")
    figure(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE / "report")
    main(parser.parse_args().report)
