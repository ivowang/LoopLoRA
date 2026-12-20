"""Reproduce paper plots from the aggregate score, drift and task archives."""

from argparse import ArgumentParser
import csv
from importlib import import_module
import json
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np
from . import manifest

style = import_module("experiments.refinement-drift-seed11.figures")
HERE = Path(__file__).resolve().parent
ORDER = ("ouro-trace", "inkling-trace", "ouro-crg", "inkling-crg")
PAIRS = {
    "final-path": "Final Fisher  −  Final Local",
    "multi-path": "Multi-depth Fisher  −  Multi-depth Local",
    "refinement": "Multi-depth Fisher  −  Prediction-only",
}
FIELDS = {"A": "Final score", "I": "Immediate", "BWT": "BWT", "M": "Prediction M", "R": "Refinement R"}


def old_tasks(group, rows):
    tasks = group["order"][:-1]
    selected = [
        r
        for r in rows
        if r["contrast"] == "refinement" and r["model"] == group["model"] and r["bench"] == group["bench"]
    ]
    lookup = {r["task"]: r for r in selected}
    if (
        set(lookup) != set(tasks)
        or len(selected) != len(tasks)
        or any(r["reference"] != "ours-rank8" or r["subtract"] != "prediction-only" for r in selected)
    ):
        raise ValueError("Unmatched old tasks for the refinement contrast.")
    matrix = []
    for task in tasks:
        r = lookup[task]
        row = [float(r[k]) for k in ("acquired", "score", "forgetting", "M", "R", "R_without_task")]
        row[2] = -row[2]
        if not isclose(row[1] - row[0], row[2], abs_tol=1e-10) or not isclose(
            row[5], mean(float(lookup[t]["R"]) for t in tasks if t != task), abs_tol=1e-12
        ):
            raise ValueError("Inconsistent task retention or leave-one-out summary.")
        matrix.append(row[:3] + [v * 1000 for v in row[3:]])
    data = np.asarray(matrix)
    effect = group["effects"]["refinement"]
    avg = [effect["BWT"], effect["M"] * 1000, effect["R"] * 1000]
    if not np.isfinite(data).all() or not np.allclose(data.mean(axis=0)[2:5], avg, rtol=0, atol=1e-9):
        raise ValueError("Task means do not reproduce the endpoint contrast.")
    return data


def contrast(group, name, field):
    point = group["effects"][name][field]
    drift = field in ("R", "M")
    interval = group["paired"][name]["all"][field] if drift else group["score_intervals"][name][field]
    if not isclose(point, interval["delta"], abs_tol=1e-10) or not interval["upper"] >= interval["lower"]:
        raise ValueError("Invalid confidence limits.")
    return tuple((1000 if drift else 1) * interval[k] for k in ("delta", "lower", "upper"))


def text(number):
    if abs(number) < 1e-11:
        return "0"
    string = f"{number:+.2f}" if abs(number) >= 0.005 else f"{number:+.1g}"
    return string.replace("-", "−")


def axis_limits(intervals):
    """Use one symmetric range per unit, covering every point and both interval endpoints."""
    peaks = {field: np.max(np.abs(values)) for field, values in intervals.items()}
    if not np.isfinite(list(peaks.values())).all():
        raise ValueError("Nonfinite estimate or interval.")
    score = 1.09 * max(0.1, peaks["A"], peaks["I"], peaks["BWT"])
    drift = 1.3 * max(50, peaks["M"], peaks["R"])
    return {field: drift if field in ("M", "R") else score for field in FIELDS}


def highlights(groups):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 5, figsize=(13.2, 7.4))
    fig.subplots_adjust(top=0.79, bottom=0.135, left=0.155, right=0.945, wspace=0.67)
    fig.suptitle(
        "Gradient paths and the calibration target", x=0.015, y=0.99, ha="left", fontsize=18, weight="bold"
    )
    fig.text(
        0.015,
        0.931,
        "Rank 8    /    Seed 11    /    Final, immediate and BWT on a linear scale    /    "
        "M and R on a shared asinh scale",
        color=style.GRAY,
        fontsize=11,
    )
    labels = [style.TITLE[k] for k in ORDER]
    positions = [6.1 * j + i for j in range(len(PAIRS)) for i in range(len(ORDER))]
    intervals = {field: [contrast(groups[k], c, field) for c in PAIRS for k in ORDER] for field in FIELDS}
    limits = axis_limits(intervals)
    for col, (field, title) in enumerate(FIELDS.items()):
        ax = axes[col]
        ax.set_title(title, loc="center", pad=32, fontsize=12)
        ax.set_yticks(positions, labels * len(PAIRS) if col == 0 else [])
        ax.tick_params(axis="y", pad=10)
        ax.set_ylim(positions[-1] + 0.75, -0.8)
        for start in positions[::4]:
            ax.vlines(0, start - 0.58, start + 3.55, color="#93a4af", lw=0.9, zorder=1)
        values = intervals[field]
        if field in ("M", "R"):
            ax.set_xscale("asinh", linear_width=0.5)
            ax.set_xticks([-50, -2, 0, 2, 50], ["−50", "−2", "0", "2", "50"])
            ax.minorticks_off()
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.set_xlim(-limits[field], limits[field])
        ax.tick_params(axis="x", length=2, labelsize=9)
        ax.set_xlabel("10⁻³ nat" if field in ("M", "R") else "percentage points", fontsize=9.5)
        for j, (y, (x, lo, hi)) in enumerate(zip(positions, values, strict=True)):
            color = style.GRAY if abs(x) < 1e-11 else style.BLUE if x > 0 else style.ORANGE
            if col == 0 and j % 4 == 0:
                label = list(PAIRS.values())[j // 4]
                ax.text(-0.97, y - 1.02, label, transform=ax.get_yaxis_transform(), fontsize=11.5, weight="bold")
            ax.plot([lo, hi], [y, y], lw=1.65, color=color, solid_capstyle="round")
            ax.plot([lo, hi], [y, y], "|", ms=8, mew=1.2, color=color)
            ax.plot(x, y, "o", color=color, ms=5.2)
            label = text(x) if field in ("M", "R") or abs(x) < 1e-11 else f"{x:+.3f}".replace("-", "−")
            ax.text(1.035, y, label, transform=ax.get_yaxis_transform(), va="center", fontsize=9.5, color=color)
    fig.text(
        0.015,
        0.016,
        "Left minus right. Lines show 95% paired within-task bootstrap intervals for fixed runs and outputs. "
        "Some intervals fit inside the marker.",
        fontsize=10,
        color=style.GRAY,
    )
    return fig


def tasks(groups, rows):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    matrices = {k: old_tasks(groups[k], rows) for k in ORDER}
    limit = np.max(np.abs(np.concatenate(list(matrices.values()))), axis=0)
    limit = np.where(limit > 1e-11, limit, 1.0)
    colors = LinearSegmentedColormap.from_list("sign", ["#f2ba89", "#ffffff", "#87c4de"])
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), gridspec_kw={"height_ratios": [8, 10]})
    fig.subplots_adjust(top=0.815, left=0.137, right=0.985, bottom=0.115, hspace=0.38, wspace=0.45)
    fig.suptitle(
        "Old tasks    /    Multi-depth Fisher − Prediction-only", ha="left", x=0.017, y=0.991, fontsize=18, weight="bold"
    )
    fig.text(
        0.017,
        0.943,
        "Columns 1–3 in percentage points    /    Columns 4–6 in 10⁻³ nat    /    "
        "The last column omits the named task from mean ΔR.",
        fontsize=10.5,
        color=style.GRAY,
    )
    for ax, key in zip(axes.flat, ORDER, strict=True):
        mat = matrices[key]
        order = groups[key]["order"][:-1]
        full = np.vstack([mat, mat.mean(axis=0)])
        full[-1, -1] = np.nan
        ax.imshow(full / limit, vmin=-1, vmax=1, cmap=colors, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(6), ["Acquired", "Final", "BWT", "M", "R", "R w/o task"])
        ax.tick_params(axis="x", top=False, labeltop=True, bottom=False, labelbottom=False, labelsize=9.5, pad=4)
        ax.set_yticks(range(len(order) + 1), [*order, "Old-task mean"])
        ax.tick_params(axis="y", labelsize=9.5, pad=6)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_title(style.TITLE[key], fontsize=13, pad=30)
        ax.spines.bottom.set_visible(False)
        ax.axhline(len(order) - 0.5, color=style.INK, lw=0.8)
        for (i, j), x in np.ndenumerate(full):
            ax.text(
                j,
                i,
                "—" if np.isnan(x) else text(x),
                ha="center",
                va="center",
                weight="bold" if i == len(order) else "normal",
                fontsize=9.5,
            )
    fig.text(
        0.017,
        0.052,
        "BWT per task = final − acquired. The mean excludes the last task. "
        "Positive differences are blue, negative differences are orange.",
        fontsize=10,
        color=style.GRAY,
    )
    fig.text(
        0.017,
        0.027,
        "Each column uses a common zero-centered scale across the four panels. "
        "Darker cells indicate larger absolute differences in that column.",
        fontsize=10,
        color=style.GRAY,
    )
    return fig


def render(directory, preview):
    manifest.verify(directory)
    data = json.loads((directory / "summary.json").read_bytes())
    groups = data["groups"]
    if set(groups) != set(ORDER) or (data["draws"], data["seed"]) != (2000, 11):
        raise ValueError("Incomplete experiment or resampling protocol.")
    with (directory / "task-differences.csv").open() as f:
        rows = list(csv.DictReader(f))
    style.configure()
    style.save(highlights(groups), directory, "paths", preview)
    style.save(tasks(groups, rows), directory, "tasks", preview)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=manifest.BUNDLE / "report")
    parser.add_argument("--preview", type=Path)
    opts = parser.parse_args()
    render(opts.directory, opts.preview)
