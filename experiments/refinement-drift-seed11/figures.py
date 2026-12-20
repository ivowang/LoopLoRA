"""Paper figures built from measured endpoint and per-task tables only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .report import BASELINES, FOCUS, FOUR, HERE, TITLE

BLUE, INK, ORANGE, GRAY = "#04689c", "#172c40", "#b15811", "#637487"
NAMES = {"lora": "LoRA", "o-lora": "O-LoRA", "sd-lora": "SD-LoRA", "inflora": "InfLoRA",
         "hide-prompt": "HiDe-Prompt", "coda-prompt": "CODA-Prompt",
         "final-fisher": "Final Fisher r8", FOCUS: "Multi-depth Fisher r8", "ours-rank32": "Multi-depth Fisher r32", "without-fisher": "No Fisher",
         "fisher2": "Fisher (2)", "fisher24": "Fisher (2,4)"}
STYLES = dict(zip(FOUR, [(GRAY, "s", "--"), (ORANGE, "^", "-."), ("#865592", "D", ":"), (BLUE, "o", "-")],
                  strict=True))


def task_deltas(rows, length, arms, reference=FOCUS):
    result = {}
    for r in rows:
        if int(r["k"]) == length and r["subset"] == "all":
            key = int(r["i"]), r["arm"]
            if key in result:
                raise ValueError("Duplicate endpoint measurement.")
            result[key] = float(r["R"]) * 1000
    try:
        return np.array([[result[i, reference] - result[i, arm] for arm in arms] for i in range(1, length)])
    except KeyError as exc:
        raise ValueError("Incomplete paired task data.") from exc


def by_group(directory):
    groups = json.loads((directory / "summary.json").read_bytes())["groups"]
    with (directory / "cells.csv").open(encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    if set(groups) != set(TITLE):
        raise ValueError("Expected all four settings.")
    return {key: (groups[key], [r for r in rows if f"{r['model']}-{r['bench']}" == key]) for key in TITLE}


def combined_endpoints(data, directory):
    """Merge only the endpoint metrics. Paired analyses keep their original comparison sets."""
    extra = json.loads((directory / "summary.json").read_bytes())["groups"]
    out = data.copy()
    for bench in ("trace", "crg"):
        key = "inkling-" + bench
        original, rows = data[key]
        panel = extra[bench]
        a, b = original["arms"][FOCUS], panel["arms"][FOCUS]
        if (panel["order"] != original["order"] or panel["model"] != "inkling" or panel["bench"] != bench
                or set(panel["arms"]) != {FOCUS, "final-fisher", "fisher2", "without-fisher"}
                or a["scores"] != b["scores"]
                or a["profile"]["all"]["terminal"] != b["profile"]["all"]["terminal"]):
            raise ValueError(f"Different Inkling reference in {bench}.")
        out[key] = original | {"arms": panel["arms"] | original["arms"]}, rows
    return out


def configure():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 11,
                         "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#adbcc5",
                         "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
                         "xtick.color": INK, "ytick.color": INK, "ytick.major.size": 0, "legend.frameon": False,
                         "axes.axisbelow": True, "grid.color": "#e1e7ea", "grid.linewidth": .8,
                         "svg.hashsalt": "looplora-drift-11", "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, directory, name, preview):
    import matplotlib.pyplot as plt

    path = directory / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None, "Title": fig.get_suptitle()}, bbox_inches="tight", pad_inches=.16)
    # Matplotlib pads SVG path coordinates with an extra space before the newline.
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf8")
    if preview:
        preview.mkdir(exist_ok=True, parents=True)
        fig.savefig(preview / f"{name}.png", dpi=112, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def readouts(groups):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, FuncFormatter

    fig, all_axes = plt.subplots(2, 2, figsize=(13.8, 9.75))
    fig.subplots_adjust(left=.168, right=.985, top=.855, bottom=.09, hspace=.32, wspace=.53)
    styles = [(BLUE, "o", "Refinement R", -.26), (ORANGE, "s", "Prediction M", 0.),
              (GRAY, "^", "Terminal KL", .26)]
    for ax, (key, (group, _)) in zip(all_axes.flat, groups.items(), strict=True):
        ms = [m for m in NAMES if m in group["arms"]]
        data = [group["arms"][m]["profile"]["all"]["terminal"] for m in ms]
        y = np.arange(len(ms))
        ax.set_title(TITLE[key].replace(" ", "  ·  "))
        ax.set_xscale("log")
        for v, (color, shape, _, shift) in zip(("R", "M", "L4" if key.startswith("ouro") else "L3"),
                                               styles, strict=True):
            values = np.array([x[v] for x in data]) * 1000
            if min(values) <= 0:
                raise ValueError("Log axis requires strictly positive drift.")
            ax.scatter(values, y + shift, color=color, marker=shape, s=33, zorder=3, linewidths=0)
        ax.set_yticks(y, [NAMES[m] for m in ms])
        ax.set_ylim(len(ms) - .5, -.5)
        for n, m in enumerate(ms):
            if m in {FOCUS, "ours-rank32", "final-fisher"}:
                ax.get_yticklabels()[n].set_weight("bold")
                ax.axhspan(n - .46, n + .46, color=BLUE, alpha=.075, lw=0)
        if len(ms) == 11:
            ax.axhline(8.5, color="#adbfca", lw=.9, ls="--")
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="x", which="minor", length=2, color="#b4c0c5")
    for row in all_axes:
        xlim = min(ax.get_xlim()[0] for ax in row), max(ax.get_xlim()[1] for ax in row)
        for ax in row:
            ax.set_xlim(xlim)
    fig.suptitle("Prediction, refinement and terminal drift on old tasks", x=.02,
                 ha="left", y=.993, size=16, weight="bold")
    fig.legend(handles=[Line2D([], [], marker=s, lw=0, color=c, label=t, markersize=7) for c, s, t, _ in styles],
               ncol=3, loc="upper left", bbox_to_anchor=(.011, .96), handletextpad=.35)
    fig.text(.52, .023, "Mean over old tasks at the last checkpoint   ·   10⁻³ nats, logarithmic axis",
             ha="center", color=GRAY)
    return fig


def tasks(groups, *, baseline_rank=None, model="ouro", comparisons=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

    controls = baseline_rank is None
    rank = 8 if controls else baseline_rank
    if comparisons is None:
        comparisons = {"final-fisher": "F(4)", "fisher24": "F(2,4)", "without-fisher": "No Fisher"}
    arms = list(comparisons) if controls else BASELINES
    headers = list(comparisons.values()) if controls else ["LoRA", "O-LoRA", "SD-LoRA", "InfLoRA", "HiDe", "CODA"]
    data = {key: task_deltas(rows, len(group["order"]), arms, f"ours-rank{rank}")
            for key, (group, rows) in groups.items() if not controls or key.startswith(model + "-")}
    fig = plt.figure(figsize=(11.9, 6.1) if controls else (14.6, 10.0))
    title = f"{model.title()}   ·   Fisher calibration" if controls else f"Multi-depth Fisher r{rank} and six sequential baselines"
    fig.suptitle(f"{title}   ·   Refinement drift by old task", size=16, weight="bold",
                 x=.015, y=.995, ha="left")
    fig.text(.015, .913 if controls else .944,
             f"Multi-depth Fisher r{rank} minus each comparator   ·   Negative values indicate less drift for Multi-depth Fisher",
             color=GRAY)
    cap = max(float(np.abs(x).max()) for x in data.values())
    scale = SymLogNorm(.5, vmin=-cap, vmax=cap)
    colors = LinearSegmentedColormap.from_list("signed", ["#065686", "#8fc6df", "#f5f7f8", "#efbc8e", "#ab490b"])
    for index, (key, mat) in enumerate(data.items()):
        group = groups[key][0]
        row, column = divmod(index, 2)
        height = (.056 if controls else .031) * (len(mat) + 1)
        if controls:
            ax = fig.add_axes((.119 + .523 * column, .76 - height, .344, height))
        else:
            ax = fig.add_axes((.094 + .528 * column, .851 - .446 * row - height, .368, height))
        values = np.vstack([mat, mat.mean(0)])
        ax.set_title(TITLE[key].split()[1] if controls else TITLE[key].replace(" ", "  ·  "), pad=31)
        ax.imshow(values, cmap=colors, norm=scale, aspect="auto")
        ax.set_xticks(range(len(arms)), headers)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(values)), [t.replace("_", " ") for t in group["order"][:-1]] + ["Mean"])
        ax.tick_params(length=0, labelsize=10)
        ax.get_yticklabels()[-1].set_weight("bold")
        for i, row in enumerate(values):
            for j, val in enumerate(row):
                rgb = np.array(colors(scale(val))[:3])
                linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                luminance = float(linear @ [.2126, .7152, .0722])
                label = value_for_plot(val)
                ax.text(j, i, label, ha="center", va="center", size=10.4, weight="bold" if i == len(mat) else "normal",
                        color="#071322" if luminance > .195 else "white")
        ax.axhline(len(mat) - .5, color=INK, lw=1)
        ax.spines[:].set_visible(False)
    note = ("F denotes the Fisher calibration depths" if controls
            else "HiDe and CODA denote HiDe-Prompt and CODA-Prompt")
    fig.text(.015, .05 if controls else .031,
             f"10⁻³ nats   ·   Symmetric log color scale, linear within ±0.5   ·   {note}", color=GRAY, fontsize=10)
    return fig


def value_for_plot(x):
    if abs(x) >= 100:
        return f"{x:+.1f}"
    if 0 < abs(x) < .005:
        return f"{x:+.1g}"
    return f"{x:+.2f}"


def first_task(groups, *, model="ouro", styles=STYLES, labels=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.25))
    fig.subplots_adjust(top=.825, left=.08, right=.98, bottom=.105, hspace=.42, wspace=.18)
    if labels is None:
        labels = NAMES | {FOCUS: "Fisher (2,3,4)"}
    for j, name in enumerate((f"{model}-trace", f"{model}-crg")):
        data, cells = groups[name]
        count = len(data["order"])
        for i, (metric, label) in enumerate((("R", "Refinement"), ("M", "Prediction"))):
            ax = axes[i, j]
            ax.set_title(f"{TITLE[name].split()[1]}  ·  {label} {metric}")
            for arm, (color, marker, ls) in styles.items():
                matches = [r for r in cells if r["subset"] == "all" and int(r["i"]) == 1 and r["arm"] == arm]
                matches.sort(key=lambda r: int(r["k"]))
                xs = [int(r["k"]) for r in matches]
                ys = [float(r[metric]) * 1000 for r in matches]
                if xs != list(range(2, count + 1)) or min(ys) <= 0.:
                    raise ValueError("Unexpected first-task data.")
                ax.plot(xs, ys, color=color, marker=marker, markersize=5.5, ls=ls, lw=2.35 if arm == FOCUS else 1.6)
            ax.set_xticks(range(2, count + 1))
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.grid(axis="y")
            ax.tick_params(axis="y", which="minor", left=False)
            if j == 0:
                ax.set_ylabel("10⁻³ nats  ·  log")
    fig.suptitle(f"{model.title()}   ·   Drift from identical first-task model weights", x=.01, ha="left",
                 y=.993, size=16, weight="bold")
    fig.legend(handles=[Line2D([], [], lw=1.8, color=c, marker=s, ls=style, label=labels[a])
                        for a, (c, s, style) in styles.items()],
               ncol=4, loc="upper left", bbox_to_anchor=(.003, .955))
    fig.text(.51, .022, "Training stage   ·   C-STANCE on TRACE and base conversion on CRG", color=GRAY,
             ha="center")
    return fig


def place_labels(ax, points, names, colors):
    """Move competing labels in display coordinates. Leader lines preserve the point location."""
    from matplotlib.path import Path as Line
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    projected = ax.transData.transform(points)
    occupied = [Bbox.from_bounds(x - 4, y - 4, 8, 8) for x, y in projected]
    zero = ax.transData.transform([1., 0.])[1]
    occupied.append(Bbox.from_bounds(ax.bbox.x0, zero - 2, ax.bbox.width, 4))
    labels = []
    for (x, y), label, color in zip(projected, names, colors, strict=True):
        text = ax.text(0, 0, label, color=color, size=9.3, va="center", weight="medium", zorder=3)
        width = text.get_window_extent(renderer).width
        candidates = []
        for reach in (7, 22, 42, 70):
            for shift in (0, 13, -13, 25, -25, 40, -40, 58, -58, 77, -77, 99, -99):
                for side in (1, -1):
                    left = x + reach if side == 1 else x - width - reach
                    rect = Bbox.from_bounds(left - 2, y + shift - 7.5, width + 4, 15)
                    if (ax.bbox.contains(*rect.p0) and ax.bbox.contains(*rect.p1)
                            and not any(rect.overlaps(other) for other in occupied)):
                        cost = (shift ** 2 + reach ** 2) ** .5 + (0 if side == 1 else 1)
                        end = left - 1 if side == 1 else left + width + 1
                        leader = Line([[x, y], [end, y + shift]])
                        if any(leader.intersects_bbox(box, filled=False) for box in labels):
                            cost += 100
                        candidates.append((cost, left, shift, side, rect))
        if not candidates:
            raise ValueError(f"No label space for {label}.")
        cost, left, shift, side, rect = min(candidates, key=lambda x: x[0])
        occupied.append(rect)
        labels.append(rect)
        text.set_position(ax.transData.inverted().transform([left, y + shift]))
        if cost > 10:
            end = left - 1 if side == 1 else left + width + 1
            line = ax.transData.inverted().transform([[x, y], [end, y + shift]])
            ax.plot(*line.T, color=color, alpha=.6, lw=.7, zorder=1)


def forgetting(groups):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    short = {"lora": "LoRA", "o-lora": "O-LoRA", "sd-lora": "SD", "inflora": "InfLoRA",
             "hide-prompt": "HiDe", "coda-prompt": "CODA", "ours-rank8": "MDF 8", "ours-rank32": "MDF 32",
             "without-fisher": "No F", "final-fisher": "Final Fisher", "fisher24": "F24", "fisher2": "F2"}
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6))
    fig.subplots_adjust(top=.87, bottom=.088, left=.07, right=.99, hspace=.32, wspace=.16)
    for ax, (name, (panel, _)) in zip(axes.flat, groups.items(), strict=True):
        ax.set_title(TITLE[name].replace(" ", "  ·  "))
        ax.set_xscale("log")
        ax.axhline(0, color="#b1bec5", lw=1)
        ax.grid(axis="x")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        points, names, colors = [], [], []
        for arm in (FOCUS, "ours-rank32", *(a for a in NAMES if a not in {FOCUS, "ours-rank32"})):
            if arm not in panel["arms"]:
                continue
            data = panel["arms"][arm]
            x = data["profile"]["all"]["terminal"]["R"] * 1000
            y = -data["scores"]["BWT"]
            immediate = data["scores"]["I_old_tasks"]
            color = {FOCUS: BLUE, "ours-rank32": ORANGE, "final-fisher": "#147459"}.get(arm, "#485966")
            marker = {FOCUS: "o", "ours-rank32": "s", "final-fisher": "D"}.get(
                arm, "o" if arm in BASELINES else "^")
            points.append((x, y))
            names.append(f"{short[arm]} ({immediate:.1f})")
            colors.append(color)
            ax.scatter(x, y, color=color, marker=marker, s=38, linewidths=0, zorder=2)
        ax.margins(x=.13, y=.18)
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())
        place_labels(ax, points, names, colors)
    fig.suptitle("Refinement drift and forgetting on previously learned tasks",
                 x=.012, ha="left", y=.992, size=16, weight="bold")
    fig.text(.012, .935, "MDF = Multi-depth Fisher. Parentheses give the immediate score on the same old tasks.",
             color=GRAY)
    fig.supylabel("Forgetting   ·   −BWT (percentage points)", x=.008, fontsize=11)
    fig.supxlabel("Refinement drift R   ·   10⁻³ nats, logarithmic axis", y=.02, fontsize=11)
    return fig


def draw(directory, preview):
    configure()
    data = by_group(directory)
    combined = combined_endpoints(data, HERE.parent / "inkling-fisher-ablation-seed11/report")
    for name, func in [("readouts", readouts), ("tasks", tasks), ("first-task", first_task),
                       ("forgetting", forgetting)]:
        inputs = combined if name in ("readouts", "forgetting") else data
        save(func(inputs), directory, name, preview)
    for rank in (8, 32):
        save(tasks(data, baseline_rank=rank), directory, f"baselines-r{rank}", preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "report")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    draw(args.directory, args.preview)
