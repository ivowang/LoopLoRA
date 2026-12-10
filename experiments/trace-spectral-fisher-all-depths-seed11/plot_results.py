"""Render the matched TRACE score figures from the verified experiment reports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


BUNDLE = Path(__file__).resolve().parent
STUDY = BUNDLE.parent.parent / "docs/studies/spectral-fisher-all-depths"
ORDERS = ("order1", "order2")
DEPTHS = np.arange(1, 5)
STAGES = np.arange(1, 9)
METHODS = ("fisher1234", "inflora")
NAMES = ("Ours · Fisher(1,2,3,4)", "Static InfLoRA")
COLORS = ("#0c7279", "#aa502a")
MARKERS = ("o", "s")
INK, MUTED, GRID = "#182b3c", "#526678", "#dbe4eb"
DIFFERENCE_COLORS = LinearSegmentedColormap.from_list(
    "score_difference", ["#a84427", "#f6f7f8", "#116674"]
)
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def read_report(bundle, name):
    index = json.loads((bundle / "artifacts.json").read_bytes())
    path = bundle / name
    data = path.read_bytes()
    if sha256(data).hexdigest() != index["files"][name]:
        raise ValueError(f"Report SHA-256 does not match the archive index at {path}.")
    return json.loads(data)


def scores(report, methods, tasks):
    """Return percentage scores in order, method, depth, stage, task order."""
    values = np.empty((len(ORDERS), len(methods), len(DEPTHS), 1 + len(STAGES), len(tasks)))
    for order_index, order in enumerate(ORDERS):
        for method_index, method in enumerate(methods):
            run = report["orders"][order]["runs"][method]
            for depth_index, depth in enumerate(map(str, DEPTHS)):
                view = run["views"][depth]["matrix"]
                rows = [report["frozen"][depth]["by_task"], *(view[str(stage)] for stage in STAGES)]
                values[order_index, method_index, depth_index] = [
                    [100 * row[task] for task in tasks] for row in rows
                ]
    return values


def heading(title, subtitle, *, size=(13.2, 7.2), footer=None):
    fig = plt.figure(figsize=size)
    fig.text(0.065, 0.963, title, fontsize=22, weight="bold", va="top")
    fig.text(0.065, 0.908, subtitle, fontsize=10, color=MUTED, va="top")
    if footer:
        fig.text(0.065, 0.032, footer, fontsize=9, color=MUTED, va="bottom")
    return fig


def line_legend(fig, *, y=0.865):
    handles = [
        Line2D([], [], label=name, color=color, marker=marker, linewidth=2, markersize=5)
        for name, color, marker in zip(NAMES, COLORS, MARKERS, strict=True)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.061, y), frameon=False, ncols=2)


def line_axes(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.tick_params(length=0)


def signed(value, places=1):
    if abs(value) < 0.5 * 10 ** -places:
        return f"{0:.{places}f}"
    return f"{value:+.{places}f}".replace("-", "−")


def heatmap(ax, data, rows, columns, limit):
    image = ax.pcolormesh(np.arange(len(columns) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5, data,
                          cmap=DIFFERENCE_COLORS, vmin=-limit, vmax=limit, shading="flat",
                          edgecolors="white", linewidth=0.5)
    ax.invert_yaxis()
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for row, col in np.ndindex(data.shape):
        value = data[row, col]
        red, green, blue, _ = image.cmap(image.norm(value))
        perceived_lightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        color = "white" if perceived_lightness < 0.48 else INK
        ax.text(col, row, signed(value), color=color, fontsize=7.6, ha="center", va="center")
    return image


def colorbar(fig, image, bounds, label):
    scale = fig.colorbar(image, cax=fig.add_axes(bounds), label=label)
    scale.solids.set_rasterized(False)


def paired_tasks(ax, values, labels, xlabel, limits):
    positions = np.arange(len(labels))
    ax.hlines(positions, *values, color="#a7bac7", linewidth=1.15, zorder=2)
    for x, color, marker in zip(values, COLORS, MARKERS, strict=True):
        ax.scatter(x, positions, color=color, marker=marker, s=34, edgecolors="white", linewidth=0.6, zorder=3)
    ax.axvline(0, color="#788b9a", linewidth=1, zorder=1)
    ax.set(yticks=positions, yticklabels=labels, xlabel=xlabel, xlim=limits, ylim=(len(labels) - 0.55, -0.55))
    line_axes(ax, "x")


def trajectories(values, task_orders):
    fig = heading(
        "TRACE performance across training stages",
        "Eight-task macro scores on the full test set at every checkpoint. Stage 0 is frozen Ouro-1.4B.",
        size=(14.2, 7.3),
    )
    line_legend(fig)
    axes = fig.subplots(2, 4, sharex=True, sharey=True, gridspec_kw={
        "left": 0.07, "right": 0.97, "top": 0.755, "bottom": 0.20, "wspace": 0.22, "hspace": 0.48,
    })
    stage_zero_to_eight = np.arange(9)
    macro = values.mean(axis=-1)
    for order, depth in np.ndindex(2, 4):
        ax = axes[order, depth]
        for series, color, marker in zip(macro[order, :, depth], COLORS, MARKERS, strict=True):
            ax.plot(stage_zero_to_eight, series, color=color, marker=marker, linewidth=1.8, markersize=4)
        ax.scatter(0, macro[order, 0, depth, 0], marker="D", color=INK, s=22, zorder=5)
        ax.set(
            title=f"Order {order + 1} · depth {depth + 1}",
            xticks=stage_zero_to_eight,
            yticks=[0, 15, 30, 45, 60],
            ylim=(0, 67),
            xlim=(-0.28, 8.28),
        )
        if depth == 0:
            ax.set_ylabel("TRACE score (points)")
        ax.tick_params(labelbottom=True)
        line_axes(ax)
    fig.text(0.52, 0.13, "Training stage", ha="center")
    for index, tasks in enumerate(task_orders):
        names = "   ·   ".join(f"{stage} {task}" for stage, task in zip(STAGES, tasks, strict=True))
        fig.text(0.066, 0.079 - 0.035 * index, f"Order {index + 1}    {names}", fontsize=9, color=MUTED)
    return fig


def depth_gains(values, tasks):
    fig = heading(
        "What each extra loop contributes",
        "Adjacent-depth differences use the same stage, method and full test samples.",
        size=(14.2, 10.3),
        footer="Each heatmap cell averages all eight TRACE tasks. The lower panels show the last-depth increment per task at stage 8.",
    )
    line_legend(fig, y=0.879)
    axes = fig.subplots(2, 2, gridspec_kw={
        "left": 0.115, "right": 0.905, "top": 0.77, "bottom": 0.105, "wspace": 0.28, "hspace": 0.51,
        "height_ratios": [1.12, 1.0],
    })
    increments = np.diff(values.mean(axis=-1), axis=2)[..., 1:]
    limit = 5 * np.ceil(np.abs(increments).max() / 5)
    last_step = values[:, :, 3, -1] - values[:, :, 2, -1]
    xlimits = (np.floor(last_step.min()) - 0.7, np.ceil(last_step.max()) + 0.7)
    for order in range(2):
        ax = axes[0, order]
        array = np.concatenate(increments[order], axis=0).T
        image = heatmap(ax, array, STAGES, ["1→2", "2→3", "3→4"] * 2, limit)
        ax.axvline(2.5, color=INK, linewidth=1.1)
        ax.set_ylabel("Training stage")
        ax.set_title(f"Order {order + 1} · macro score gain", loc="left", pad=25)
        ax.text(0.25, 1.025, "Ours", transform=ax.transAxes, ha="center", color=COLORS[0])
        ax.text(0.75, 1.025, "InfLoRA", transform=ax.transAxes, ha="center", color=COLORS[1])
        task_ax = axes[1, order]
        paired_tasks(task_ax, last_step[order], tasks, "Depth 4 − depth 3 (pp)", xlimits)
        task_ax.set_title(f"Order {order + 1} · final task scores", loc="left")
    colorbar(fig, image, [0.926, 0.512, 0.014, 0.235], "Macro score gain (pp)")
    return fig


def learning_components(values, tasks, task_orders):
    """Before-task score, own-stage gain and later change, averaged over tasks."""
    indices = np.arange(len(tasks))
    components = []
    for order, sequence in enumerate(task_orders):
        ordered = np.take(values[order], [tasks.index(task) for task in sequence], axis=-1)
        before = ordered[..., indices, indices]
        learned = ordered[..., indices + 1, indices]
        final = ordered[..., -1, :]
        components.append(np.stack((before, learned - before, final - learned), axis=-1).mean(axis=-2))
    components = np.stack(components)
    np.testing.assert_allclose(components.sum(axis=-1), values[..., -1, :].mean(axis=-1), atol=1e-10)
    return components


def learning_gap(values, tasks, task_orders):
    components = learning_components(values, tasks, task_orders)
    gap = components[:, 0] - components[:, 1]
    total = gap.sum(axis=-1)
    fig = heading(
        "How the final gap develops",
        "Ours minus static InfLoRA. Each task contributes its pre-task score, own-stage gain and later change.",
        size=(13.2, 10.0),
        footer="Top panels average eight tasks, including zero later change for the last one. Dashed vertical lines mark the task’s own training stage below.",
    )
    colors = ("#4a6683", "#7449a3", "#a86222")
    labels = ("Score before own stage", "Gain during own stage", "Change after own stage")
    handles = [Patch(color=color, label=label) for color, label in zip(colors, labels, strict=True)]
    handles.append(Line2D([], [], marker="D", color=INK, linestyle="none", label="Final score gap"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.061, 0.868), frameon=False, ncols=4)
    axes = fig.subplots(1, 2, sharex=True, sharey=True, gridspec_kw={
        "left": 0.093, "right": 0.957, "top": 0.781, "bottom": 0.487, "wspace": 0.17,
    })
    xmin = np.minimum(gap, 0).sum(axis=-1).min()
    xmax = np.maximum(gap, 0).sum(axis=-1).max()
    for order, ax in enumerate(axes):
        positive = np.zeros(4)
        negative = np.zeros(4)
        for term, color in zip(gap[order].T, colors, strict=True):
            offset = np.where(term < 0, negative, positive)
            ax.barh(DEPTHS, term, left=offset, height=0.36, color=color)
            for depth, base, value in zip(DEPTHS, offset, term, strict=True):
                if abs(value) >= 1.6:
                    ax.text(base + value / 2, depth, signed(value), color="white", fontsize=8,
                            ha="center", va="center", weight="medium")
            positive += np.maximum(term, 0)
            negative += np.minimum(term, 0)
        ax.scatter(total[order], DEPTHS + 0.27, marker="D", color=INK, s=29, zorder=3)
        for depth, amount in zip(DEPTHS, total[order], strict=True):
            ax.annotate(signed(amount, 2), (amount, depth + 0.27), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, weight="semibold")
        ax.axvline(0, color="#788b9a", linewidth=0.9)
        ax.set(yticks=DEPTHS, yticklabels=[f"Depth {depth}" for depth in DEPTHS], ylim=(4.62, 0.57),
               xlim=(np.floor(xmin) - 0.6, np.ceil(xmax) + 1.55), xlabel="Contribution to final score gap (pp)")
        ax.set_title(f"Order {order + 1}", loc="left")
        line_axes(ax, "x")
    line_legend(fig, y=0.421)
    examples = fig.subplots(1, 2, gridspec_kw={
        "left": 0.093, "right": 0.957, "top": 0.324, "bottom": 0.118, "wspace": 0.25,
    })
    for ax, task in zip(examples, ("ScienceQA", "MeetingBank"), strict=True):
        task_index = tasks.index(task)
        own_stage = task_orders[0].index(task) + 1
        for series, color, marker in zip(values[0, :, 3, :, task_index], COLORS, MARKERS, strict=True):
            ax.plot(np.arange(9), series, color=color, marker=marker, linewidth=1.6, markersize=4)
        ax.axvline(own_stage, color="#788b9a", linestyle="--", linewidth=1)
        ax.set(title=f"{task} · order 1, depth 4", xticks=np.arange(9), xlim=(-0.22, 8.22),
               xlabel="Training stage", ylabel="Task score (points)")
        ax.set_ylim(bottom=0)
        line_axes(ax)
    return fig


def task_gaps(values, tasks, task_orders, order):
    fig = heading(
        f"Task score gaps through training · order {order + 1}",
        "Ours minus static InfLoRA on the full test set. The outlined cell marks the task trained at that stage.",
        size=(15.1, 9.1),
        footer="All four panels and both orders share one color scale. Each column uses its native TRACE task metric.",
    )
    axes = fig.subplots(2, 2, gridspec_kw={
        "left": 0.085, "right": 0.909, "top": 0.832, "bottom": 0.152, "wspace": 0.20, "hspace": 0.58,
    })
    gaps = values[:, 0] - values[:, 1]
    limit = 10 * np.ceil(np.abs(gaps[..., 1:, :]).max() / 10)
    for depth, ax in enumerate(axes.flat):
        image = heatmap(ax, gaps[order, depth, 1:], STAGES, tasks, limit)
        for label in ax.get_xticklabels():
            label.set(rotation=29, ha="right", rotation_mode="anchor", fontsize=8.5)
        for row, task in enumerate(task_orders[order]):
            ax.add_patch(Rectangle((tasks.index(task) - 0.5, row - 0.5), 1, 1, fill=False,
                                   linewidth=1.35, edgecolor=INK, clip_on=False))
        ax.axhline(6.5, linewidth=1.1, color=INK)
        ax.set_title(f"Inference depth {depth + 1}", loc="left")
        if depth % 2 == 0:
            ax.set_ylabel("Training stage")
    colorbar(fig, image, [0.928, 0.27, 0.015, 0.44], "Task score gap (pp)")
    return fig


def fisher_readout(values, previous, tasks):
    delta = values[:, 0, :, 1:] - previous[:, 0, :, 1:]
    macro = delta.mean(axis=-1)
    final_tasks = delta[:, :, -1]
    fig = heading(
        "Adding depth 1 to Fisher calibration",
        "Fisher(1,2,3,4) minus archived Fisher(2,3,4). The methods use the same hard spectral allocation.",
        size=(13.8, 8.7),
        footer="Stage 1 compares identical adapters evaluated in separate runs. Color scales differ by column.",
    )
    axes = fig.subplots(2, 2, gridspec_kw={
        "left": 0.086, "right": 0.906, "top": 0.829, "bottom": 0.126, "wspace": 0.62, "hspace": 0.43,
    })
    macro_limit = np.ceil(np.abs(macro).max())
    task_limit = 5 * np.ceil(np.abs(final_tasks).max() / 5)
    for order, (left, right) in enumerate(axes):
        left_img = heatmap(left, macro[order].T, STAGES, DEPTHS, macro_limit)
        right_img = heatmap(right, final_tasks[order].T, tasks, DEPTHS, task_limit)
        left.set(title=f"Order {order + 1} · macro gap by stage", ylabel="Training stage")
        right.set_title(f"Order {order + 1} · final task score gap")
        if order == 1:
            for ax in (left, right):
                ax.set_xlabel("Inference depth")
    for image, x, label in ((left_img, 0.416, "Macro gap (pp)"), (right_img, 0.927, "Task gap (pp)")):
        colorbar(fig, image, [x, 0.254, 0.014, 0.45], label)
    return fig


def order_sensitivity(values, tasks):
    shift = values[1, :, :, -1] - values[0, :, :, -1]
    fig = heading(
        "How task order changes the final scores",
        "Final stage, same task and inference depth. The signed order shift is order 2 minus order 1.",
        size=(13.8, 7.0),
        footer="Mean absolute shift gives each of the eight tasks equal weight before averaging. Only the two observed orders enter this comparison.",
    )
    line_legend(fig)
    left, right = fig.subplots(1, 2, gridspec_kw={
        "left": 0.08, "right": 0.954, "top": 0.75, "bottom": 0.16, "wspace": 0.39,
    })
    for method, (color, marker) in enumerate(zip(COLORS, MARKERS, strict=True)):
        left.plot(DEPTHS, shift[method].mean(axis=-1), marker=marker, color=color, linewidth=2)
        left.plot(DEPTHS, np.abs(shift[method]).mean(axis=-1), marker=marker, markerfacecolor="white",
                  color=color, linestyle="--", linewidth=1.8)
    left.axhline(0, linewidth=0.9, color="#788b9a")
    left.set(xticks=DEPTHS, xlabel="Inference depth", ylabel="Order shift (pp)")
    left.set_title("Eight-task shift across depths", loc="left")
    left.legend(handles=[Line2D([], [], color=INK, label="Signed macro shift"),
                         Line2D([], [], color=INK, linestyle="--", label="Mean absolute task shift")],
                frameon=False, loc="upper right", fontsize=8.2)
    line_axes(left)
    last_shift = shift[:, -1]
    limits = (np.floor(last_shift.min()) - 0.7, np.ceil(last_shift.max()) + 0.7)
    paired_tasks(right, last_shift, tasks, "Order 2 − order 1 (pp)", limits)
    right.set_title("Final scores at inference depth 4", loc="left")
    return fig


def pass_at_one(report):
    tasks = report["pass_at_1"]["accuracy_tasks"]
    macro_micro = np.empty((2, 2, 4, 2))
    counts = np.empty((2, 2, len(tasks)), dtype=int)
    for order, key in enumerate(ORDERS):
        section = report["orders"][key]
        for method, name in enumerate(METHODS):
            panel = section["runs"][name]["pass_at_1"]["8"]
            for index, depth in enumerate(map(str, DEPTHS)):
                record = panel[depth]
                macro_micro[order, method, index] = [record["macro"], record["micro"]["pass_at_1"]]
            counts[order, method] = [panel["4"]["by_task"][task]["correct"] for task in tasks]
    delta = 100 * (macro_micro[:, 0] - macro_micro[:, 1])
    correct_delta = counts[:, 0] - counts[:, 1]
    fig = heading(
        "Pass@1 depends on how tasks are weighted",
        "Ours minus static InfLoRA at stage 8. Each checkpoint gets one greedy answer per test example.",
        size=(13.2, 8.3),
        footer="The accuracy subset contains 4,902 examples across five tasks per order. Other TRACE task metrics are excluded here.",
    )
    weights = ("#694497", "#146871")
    keys = ("Macro · equal task weight", "Micro · equal example weight")
    handles = [Line2D([], [], color=color, label=key, marker=marker)
               for color, key, marker in zip(weights, keys, ("o", "s"), strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.061, 0.865), frameon=False, ncols=2)
    axes = fig.subplots(2, 2, gridspec_kw={
        "left": 0.144, "right": 0.946, "top": 0.756, "bottom": 0.13, "wspace": 0.48, "hspace": 0.55,
    })
    labels = [f"{task}  ·  n={report['protocol']['samples']['full'][task]['count']:,}" for task in tasks]
    span = max(-int(correct_delta.min()), int(correct_delta.max())) * 1.22 + 1
    for order, (top, bottom) in enumerate(axes.T):
        for series, color, marker in zip(delta[order].T, weights, ("o", "s"), strict=True):
            top.plot(DEPTHS, series, color=color, marker=marker, linewidth=1.8)
        top.axhline(0, color="#788b9a", linewidth=0.9)
        top.set(xticks=DEPTHS, xlabel="Inference depth", ylabel="Pass@1 gap (pp)", xlim=(0.78, 4.27),
                ylim=(np.floor(delta.min()) - 0.7, np.ceil(delta.max()) + 0.7))
        top.set_title(f"Order {order + 1} · macro and micro", loc="left")
        line_axes(top)
        changes = correct_delta[order]
        bottom.barh(np.arange(len(tasks)), changes, color=np.where(changes >= 0, COLORS[0], COLORS[1]), height=0.56)
        bottom.axvline(0, color="#788b9a", linewidth=0.9)
        bottom.set(yticks=range(len(tasks)), yticklabels=labels, xlabel="Difference in correct answers", xlim=(-span, span))
        bottom.invert_yaxis()
        for index, change in enumerate(changes):
            direction = -1 if change < 0 else 1
            bottom.annotate(signed(change, 0), (change, index), xytext=(4 * direction, 0), textcoords="offset points",
                            ha="left" if direction > 0 else "right", va="center", fontsize=8.5)
        bottom.set_title(f"Order {order + 1} · depth 4 counts", loc="left")
        line_axes(bottom, "x")
    return fig


def fisher_geometry(geometry):
    fig = heading(
        "What the extra Fisher readout changes",
        "Identical stage-1 adapters. Two calibrated summaries and the next update in each official order.",
        size=(13.8, 9.2),
        footer="Upper panels show captured rank-24 trace, summed across Q/V projections. Lower panels normalize endpoint cost within each scoring sketch.",
    )
    methods = ("fisher234", "fisher1234")
    colors = ("#596d8a", COLORS[0])
    handles = [Patch(color=color, label=name) for color, name in zip(colors, ("Fisher(2,3,4)", "Fisher(1,2,3,4)"), strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.061, 0.87), frameon=False, ncols=2)
    axes = fig.subplots(2, 2, gridspec_kw={
        "left": 0.093, "right": 0.955, "top": 0.765, "bottom": 0.12, "wspace": 0.28, "hspace": 0.55,
    })
    coordinates = np.arange(2)
    for idx, (top, bottom) in enumerate(axes.T):
        section = geometry["orders"][ORDERS[idx]]
        first, second = (section["tasks"][f"stage_{n}"] for n in (1, 2))
        readout = section["stage_1"]["readout_1_full_trace_share"]
        top.set_title(f"Order {idx + 1} · after {first}", loc="left")
        for method, color, offset in zip(methods, colors, (-0.19, 0.19), strict=True):
            shares = 100 * np.array(section["stage_1"]["sketches"][method]["loop_block_share"])
            bars = top.bar(DEPTHS + offset, shares, width=0.36, color=color)
            top.bar_label(bars, fmt="%.1f", padding=2, color=INK, fontsize=8)
        top.text(0.985, 0.96, f"Inferred readout 1 trace share  {readout:.1%}", transform=top.transAxes,
                 ha="right", va="top", fontsize=9, color=MUTED)
        top.set(xticks=DEPTHS, xticklabels=[str(depth) for depth in DEPTHS],
                ylabel="Captured block trace (%)", xlabel="Loop block", ylim=(0, 85))
        line_axes(top)
        cost = section["stage_2"]["endpoint_cost"]
        reference = np.array([cost[scorer]["fisher234"]["cost"] for scorer in methods])
        normalized = np.array([cost[scorer]["fisher1234"]["cost"] for scorer in methods]) / reference
        bottom.axhline(1, color="#788b9a", linestyle="--", linewidth=1)
        bottom.bar(coordinates - 0.19, [1, 1], width=0.36, color=colors[0])
        bars = bottom.bar(coordinates + 0.19, normalized, width=0.36, color=colors[1])
        bottom.bar_label(bars, labels=[f"{val:.2f}×" for val in normalized], padding=7, fontsize=9, color=INK)
        bottom.set(xticks=coordinates, xticklabels=["Score with Fisher(2,3,4)", "Score with Fisher(1,2,3,4)"],
                   ylabel="Cost relative to three-readout update", ylim=(0, 2.05))
        bottom.set_title(f"Order {idx + 1} · next update on {second}", loc="left")
        line_axes(bottom)
    return fig


def render(output):
    current = read_report(BUNDLE, "report/summary.json")
    previous = read_report(BUNDLE.parent / "trace-spectral-fisher-depths-seed11", "report/four-depth-summary.json")
    task_orders = [current["orders"][order]["task_order"] for order in ORDERS]
    if (current["seed"] != previous["seed"] or current["protocol"]["samples"] != previous["protocol"]["samples"]
            or task_orders != [previous["orders"][order]["task_order"] for order in ORDERS]):
        raise ValueError("The two reports must use matched test samples, seed and task orders.")
    tasks = task_orders[0]
    values = scores(current, METHODS, tasks)
    older = scores(previous, ("fisher234",), tasks)
    geometry = json.loads((BUNDLE / "report/fisher-geometry.json").read_bytes())
    plots = (
        ("training-trajectories", trajectories, (values, task_orders)),
        ("depth-gains", depth_gains, (values, tasks)),
        ("learning-and-retention", learning_gap, (values, tasks, task_orders)),
        ("task-gaps-order1", task_gaps, (values, tasks, task_orders, 0)),
        ("task-gaps-order2", task_gaps, (values, tasks, task_orders, 1)),
        ("fisher-readout-comparison", fisher_readout, (values, older, tasks)),
        ("order-sensitivity", order_sensitivity, (values, tasks)),
        ("pass-at-one", pass_at_one, (current,)),
        ("fisher-geometry", fisher_geometry, (geometry,)),
    )
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"Title": "TRACE continual learning across four inference depths", "CreationDate": None, "ModDate": None}
    with plt.rc_context(PLOT_STYLE), PdfPages(output / "trace-visual-analysis.pdf", metadata=metadata) as pdf:
        for filename, render_figure, args in plots:
            fig = render_figure(*args)
            fig.savefig(output / f"{filename}.png", dpi=165)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Rendered {len(plots)} figures to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "figures")
    render(parser.parse_args().output)
