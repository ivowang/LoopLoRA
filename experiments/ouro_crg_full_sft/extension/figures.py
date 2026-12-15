"""Draw paper figures from the audited four-depth tables. No checkpoint is loaded."""

import argparse
import math
from pathlib import Path
from statistics import mean

from ..audit import require
from ..common import read, sha, write
from ..figures import GRID, INK, MARKERS, MUTE, SEED_PALETTE, TASK_LABELS, scale, style
from .results import REPORT, figure_manifest
from .trace_data import DEPTHS

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

COLORS = ("#086F65", "#4962AC", "#A56517", "#9C3558")
WARM, COOL = "#BB5429", "#176E87"


def reports(suites):
    results = []
    for name in suites:
        root = REPORT/name
        path = root/"summary.json"
        require(read(root/"tables-sha256.json")[path.name] == sha(path), f"Changed {name} summary")
        result = read(path)
        require(result["suite"] == name and result["counts"]["trajectories"] == 12, "Inconsistent summary")
        results.append((name.upper(), result["primary"]))
    return results


def save(fig, output, title):
    output.parent.mkdir(parents=True, exist_ok=True)
    details = dict(Title=title, Author="Ouro-1.4B full-parameter continual learning",
                   CreationDate=None, ModDate=None)
    fig.savefig(output.with_suffix(".pdf"), metadata=details)
    fig.savefig(output.with_suffix(".png"), dpi=260)
    plt.close(fig)


def base(ax, label):
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_ylabel(label, fontsize=9.5)
    ax.set_xticks(DEPTHS)
    ax.set_xlim(.78, 4.22)
    ax.tick_params(axis="both", pad=5)


def depth_curve(data, dest):
    n = len(data)
    fig, axs = plt.subplots(1, n, figsize=(4.6*n, 4), squeeze=False)
    fig.subplots_adjust(left=.68/(4.6*n), right=.98, bottom=.255, top=.715, wspace=.31)
    for index, (name, r) in enumerate(data):
        ax = axs[0, index]
        delta = r["contrasts"]["4-1"]["metrics"]["forgetting"]
        ax.text(0, 1.41, f"{name}   ·   {len(r['order'])-1} prior tasks", transform=ax.transAxes,
                fontsize=11, weight="bold", va="bottom")
        ax.text(0, 1.27, f"Paired F(4) − F(1)   {delta['mean']:+.2f} ± {delta['sd']:.2f} pp",
                transform=ax.transAxes, fontsize=9, color=MUTE, va="bottom")
        base(ax, "Forgetting (pp)")
        raw = []
        for j, run in enumerate(r["runs"]):
            row = [run["depths"][str(d)]["metrics"]["forgetting"] for d in DEPTHS]
            raw.append(row)
            ax.plot(DEPTHS, row, color=SEED_PALETTE[j], marker=MARKERS[j], markeredgecolor="white",
                    markersize=5.5, markeredgewidth=.6, lw=1.1, ls=("-", "--", "-.")[j],
                    label=f"Seed {run['seed']}", zorder=2)
        averages = [r["depths"][str(d)]["metrics"]["forgetting"]["mean"] for d in DEPTHS]
        ax.plot(DEPTHS, averages, color=INK, marker="o", markerfacecolor="white", lw=2.1, markersize=6,
                markeredgewidth=1.8, label="Mean", zorder=3)
        values = [v for row in raw for v in row]
        pad = max((max(values)-min(values))*.16, .25)
        ax.set_ylim(min(values)-pad, max(values)+pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        if min(values) < 0 < max(values):
            ax.axhline(0, lw=.9, color="#8698A3")
        # A separate row avoids attaching a mean label to one seed's marker.
        ax.text(-.035, 1.111, "Mean", transform=ax.transAxes, va="center", ha="right", fontsize=8, color=MUTE)
        ax.plot([0, 1], [1.022, 1.022], transform=ax.transAxes, clip_on=False, lw=.9, color=GRID)
        for d, value in zip(DEPTHS, averages, strict=True):
            ax.text(d, 1.111, f"{value:.2f}", transform=ax.get_xaxis_transform(), fontsize=9,
                    weight="bold", ha="center", va="center")
        ax.set_xlabel("Fixed loop depth", labelpad=6)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.51, .011),
               handlelength=2.3, columnspacing=1.4, fontsize=8.6)
    save(fig, dest/"depth", "Forgetting at matched training and inference depths")


def response(data, dest):
    n = len(data)
    fig, axes = plt.subplots(2, n, figsize=(4.85*n, 6.5), squeeze=False,
                             gridspec_kw=dict(height_ratios=[.9, 1.22]))
    fig.subplots_adjust(left=1.26/(4.85*n), right=.97, top=.9, bottom=.09, wspace=.53, hspace=.65)
    for j, (name, report) in enumerate(data):
        ax, lower = axes[:, j]
        base(ax, "Old-task score")
        ax.set_xlabel("Fixed loop depth")
        ax.set_title(f"{name}    Acquisition and retention", loc="left", fontsize=10.2, weight="bold", pad=11)
        scores = [[report["depths"][str(d)]["metrics"][k]["mean"] for d in DEPTHS]
                  for k in ("old_immediate", "old_final")]
        for i, (label, color) in enumerate((("Immediately after learning", COOL), ("After all tasks", WARM))):
            ax.plot(DEPTHS, scores[i], color=color, label=label, marker=("o", "s")[i], lw=1.8,
                    markeredgecolor="white", markeredgewidth=.6, markersize=6)
        for d, a, b in zip(DEPTHS, *scores, strict=True):
            ax.plot([d, d], [a, b], color="#BACAD4", lw=1.15, zorder=1)
        scale(ax, scores[0]+scores[1])
        tasks = report["order"][:-1]
        per_task = report["contrasts"]["4-1"]["per_task"]
        names = TASK_LABELS if name == "CRG" else tasks
        lower.set_yticks(range(len(tasks)), names, fontsize=8.2)
        lower.set_ylim(len(tasks)-.45, -.6)
        lower.axvline(0, color=INK, lw=.85)
        lower.grid(axis="x", color=GRID, lw=.6)
        lower.set_title(f"{name}    Which tasks drive the gap?", loc="left", fontsize=10.2, weight="bold", pad=12)
        lower.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        values = []
        for y, t in enumerate(tasks):
            row = per_task[t]
            values.extend(row["values"])
            x = row["mean"]
            lower.barh(y, x, height=.49, color=WARM if x > 0 else COOL, alpha=.84)
            lower.scatter(row["values"], [y]*len(row["values"]), s=16, color=INK, edgecolor="white",
                          linewidth=.55, zorder=3)
        pad = max(.09*(max(values)-min(values)), .2)
        lower.set_xlim(min(0, min(values))-pad, max(0, max(values))+pad)
        lower.set_xlabel("F(4) − F(1) by task (pp)", labelpad=6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.55, .992), fontsize=8.7)
    save(fig, dest/"decomposition", "Old-task scores and paired task-level differences")


def history(data, dest):
    n = len(data)
    fig, axes = plt.subplots(2, n, figsize=(4.65*n, 5.55), squeeze=False)
    fig.subplots_adjust(left=.71/(4.65*n), right=.98, top=.86, bottom=.11, wspace=.32, hspace=.47)
    for j, (name, report) in enumerate(data):
        stages = list(range(2, len(report["order"])+1))
        for row, key in enumerate(("forgetting", "delta_nll")):
            ax = axes[row, j]
            ax.grid(axis="y", color=GRID, linewidth=.6)
            values = []
            for d, color in zip(DEPTHS, COLORS, strict=True):
                series = report["depths"][str(d)]["trajectory"]
                points = [series[str(k)][key]["mean"] for k in stages]
                values.extend(points)
                ax.plot(stages, points, marker=("o", "s", "^", "D")[d-1], lw=1.6, color=color,
                        markeredgewidth=.55, markeredgecolor="white", markersize=5, label=f"d = {d}")
            scale(ax, values, zero=True)
            ax.set_xticks(stages)
            ax.set_title(name+("    Score drop" if row == 0 else "    Reference loss change"),
                         loc="left", fontsize=10.2, weight="bold", pad=9)
            ax.set_ylabel("Forgetting (pp)" if row == 0 else "ΔNLL (nats/token)", fontsize=9)
            if row:
                ax.set_xlabel("Training stage", labelpad=5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(.52, .99), columnspacing=1.8)
    save(fig, dest/"history", "Evolution of old-task forgetting and teacher-forced reference loss")


def change_grid(report):
    """Each cell contributes to the same scalar paired gap. Both margins are checked independently."""
    order = report["order"]
    m = len(order)-1
    values = {}
    for row, task in enumerate(order[:-1]):
        for col in range(row, m):
            def drop(run, d):
                return run["depths"][d]["changes"][str(col+2)][task]
            values[row, col] = mean(drop(r, "4")-drop(r, "1") for r in report["runs"])/m
    target = report["contrasts"]["4-1"]
    for i in range(m):
        values[i, m] = math.fsum(values[i, col] for col in range(i, m))
        values[m, i] = math.fsum(values[row, i] for row in range(i+1))
        require(abs(values[i, m]-target["per_task"][order[i]]["mean"]/m) < 1e-10 and
                abs(values[m, i]-target["by_stage"][str(i+2)]["mean"]) < 1e-10, "Wrong task or stage total")
    values[m, m] = math.fsum(values[i, m] for i in range(m))
    require(abs(values[m, m]-target["metrics"]["forgetting"]["mean"]) < 1e-10, "Wrong total gap")
    return values


def changes(data, dest):
    panels = [(name, report["order"], change_grid(report)) for name, report in data]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.45*n, 6.5), squeeze=False)
    fig.subplots_adjust(left=1.38/(6.45*n), right=.975, top=.82, bottom=.26, wspace=.35)
    scale_max = max(.01, *(abs(v) for _, order, grid in panels for (i, k), v in grid.items()
                           if max(i, k) < len(order)-1))
    cmap = LinearSegmentedColormap.from_list("gap", [COOL, "#F2F5F6", WARM])
    for ax, (name, order, grid) in zip(axes[0], panels, strict=True):
        m = len(order)-1
        tasks = [*TASK_LABELS, "AB"] if name == "CRG" else order
        ax.text(0, 1.19, name+"   ·   F(4) − F(1) by training stage", transform=ax.transAxes,
                weight="bold", fontsize=11, va="bottom")
        ax.text(0, 1.093, "Rows track prior tasks. Columns track the task just learned.",
                transform=ax.transAxes, fontsize=8.8, color=MUTE, va="bottom")
        ax.text(0, 1.02, "More forgetting at d = 4", color=WARM, fontsize=8.3, weight="bold",
                transform=ax.transAxes, va="bottom")
        ax.text(1, 1.02, "Less forgetting at d = 4", color=COOL, fontsize=8.3, weight="bold",
                transform=ax.transAxes, ha="right", va="bottom")
        ax.set_xlim(-.5, m+.5)
        ax.set_ylim(m+.5, -.5)
        ax.set_yticks(range(m+1), [*tasks[:-1], "Total (pp)"], fontsize=8.4)
        ax.set_xticks(range(m+1), [*tasks[1:], "Total (pp)"], rotation=47, ha="right",
                      rotation_mode="anchor", fontsize=8.4)
        ax.spines["bottom"].set_visible(False)
        for (row, col), value in grid.items():
            total = max(row, col) == m
            color = INK if row == col == m else "#E3EBEF" if total else cmap(.5+.5*value/scale_max)
            ax.add_patch(Rectangle((col-.5, row-.5), 1, 1, fc=color, ec="white", lw=1.15))
            light = (row == col == m) or (not total and abs(value)/scale_max > .72)
            label = f"{value:+.2f}" if abs(value) >= .005 else "0.00"
            ax.text(col, row, label, ha="center", va="center", fontsize=7.6, color="white" if light else INK,
                    weight="bold" if total else "normal")
    fig.text(.5, .031, "Cells show contributions to the paired gap in percentage points. "
             "Totals use unrounded values.", color=MUTE, ha="center", fontsize=8.2)
    save(fig, dest/"changes", "Stage and prior-task contributions to the four-loop versus one-loop gap")


def generate(suites, dest):
    style()
    require(suites and len(suites) == len(set(suites)), "Select each benchmark only once")
    data = reports(suites)
    for draw in (depth_curve, response, history, changes):
        draw(data, dest)
    require(data == reports(suites), "Inputs changed while rendering")
    write(dest/"figures-sha256.json", figure_manifest(suites, dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=("crg", "trace"), nargs="+", default=["crg", "trace"])
    cli.add_argument("--out", type=Path, default=REPORT)
    args = cli.parse_args()
    generate(args.suite, args.out)
