"""Static paper figures from the verified CSVs. One PDF page per figure."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from . import reading as r

INK = "#152F43"
MUTED = "#425D70"
GRID = "#DBE3E9"
COOL = "#106D88"
WARM = "#B64E21"
MUTE = "#758693"
BLUE = LinearSegmentedColormap.from_list("overlap", ["#F6F9FB", "#A4D7E2", "#368BAD", "#0F4266"])
DUAL = LinearSegmentedColormap.from_list("signed", ["#104568", "#75BBD1", "#F6F7F6", "#EDBA8D", "#983C18"])
DIR = (
    "Previous A",
    "Activation",
    "Final local",
    "Multi local",
    "Final, no cross",
    "Final tied",
    "Joint",
    "Prediction",
)
SHORT = ("Old A", "Act.", "Local", "M-local", "No cross", "Tied", "Joint", "Pred.")
ARMS = ("No Fisher", "LoRA", "O-LoRA", "SD-LoRA", "InfLoRA", "Multi-depth Fisher")


def paper():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "mathtext.default": "regular",
        }
    )


def heading(fig, title, subtitle):
    fig.text(0.028, 0.97, title, va="top", size=18, weight="bold")
    fig.text(0.028, 0.919, subtitle, va="top", size=11, color=MUTED)


def axis(ax, n, labels):
    ax.set_axisbelow(True)
    ax.xaxis.grid(color=GRID, linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.set_ylim(n - 0.45, -0.55)
    ax.set_yticks(range(n), labels)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10.5)


def markers(color, shape, label, hollow=False):
    return Line2D(
        [],
        [],
        marker=shape,
        color=color,
        ls="none",
        markersize=7,
        markeredgewidth=1.5,
        markerfacecolor="white" if hollow else color,
        label=label,
    )


def grid(panels, heading1, heading2, *, shape=(13.6, 8.6), widths=None, left=0.134, space=0.39, foot=0.1):
    fig, axes = plt.subplots(2, 2, figsize=shape, gridspec_kw={"width_ratios": widths or [1, 1]})
    fig.subplots_adjust(left=left, top=0.813, right=0.974, bottom=foot, wspace=space, hspace=0.39)
    heading(fig, heading1, heading2)
    for ax, p in zip(axes.flat, panels, strict=True):
        ax.set_title(p.title, loc="left", pad=10)
    return fig, axes


def old_drift(panels):
    fig, axes = grid(
        panels,
        "Old-task KL after removing eight input directions",
        "KL in nats per answer token, averaged by question and transition. Controls match edit strength and singular values before merging.",
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        x = [float(p.macro(d)["L"]) for d in r.DIRECTIONS]
        y = [float(p.macro(d + ".r")["L"]) for d in r.DIRECTIONS]
        raw = float(p.macro("raw")["L"])
        axis(ax, len(DIR), DIR)
        ax.set_xlim(0, max(raw, *x, *y) * 1.07)
        ax.axvline(raw, color=INK, linestyle=(0, (3, 3)), lw=1.3)
        ax.hlines(range(len(x)), x, y, color="#ADBDC8", lw=2.2)
        ax.scatter(y, range(len(x)), s=51, edgecolors=MUTED, facecolors="white", lw=1.5, zorder=3)
        ax.scatter(x, range(len(x)), s=46, c=COOL, lw=0, zorder=4)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    fig.legend(
        handles=[
            markers(COOL, "o", "Selected directions"),
            markers(MUTED, "o", "Mean of four rotations", True),
            Line2D([], [], color=INK, ls="--", lw=1.3, label="Unedited update"),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.003),
        frameon=False,
    )
    return fig


def generation(panels):
    fig, axes = grid(
        panels,
        "Greedy generation after the edit",
        "Score difference from the unedited endpoint, in percentage points. Bars show paired 95% intervals over development questions.",
        shape=(14.5, 10.2),
        left=0.13,
        space=0.398,
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        axis(ax, len(DIR), DIR)
        ax.axvline(0, color=INK, lw=1.2)
        for metric, shift, color, shape in [("old_score", -0.14, COOL, "o"), ("new_score", 0.14, WARM, "s")]:
            rows = [p.comparison(d, "raw", metric) for d in r.DIRECTIONS]
            x, lo, hi = [np.array(r.defined(rows, f)) for f in ("mean", "lo", "hi")]
            y = np.arange(len(x)) + shift
            ax.hlines(y, lo, hi, color=color, lw=1.65)
            ax.scatter(x, y, color=color, s=29, lw=0, marker=shape, zorder=3)
    fig.legend(
        handles=[markers(COOL, "o", "Old task"), markers(WARM, "s", "New task")],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.013),
        frameon=False,
    )
    return fig


def cells(ax, matrix, cols, rows, norm, cmap, fmt, size=10.2):
    a = np.asarray(matrix, dtype=float)
    if a.shape != (len(rows), len(cols)):
        raise ValueError("Unexpected labels.")
    im = ax.imshow(a, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10.5)
    for (i, j), v in np.ndenumerate(a):
        color = INK
        if np.isfinite(v):
            rgb = np.asarray(cmap(norm(v))[:3])
            lum = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ [
                0.2126,
                0.7152,
                0.0722,
            ]
            color = "white" if lum < 0.225 else INK
        ax.text(j, i, fmt(v) if np.isfinite(v) else "—", ha="center", va="center", fontsize=size, color=color)
    return im


def bar(fig, im, label, ticks=None):
    ax = fig.add_axes([0.355, 0.053, 0.355, 0.016])
    cbar = fig.colorbar(im, cax=ax, orientation="horizontal", ticks=ticks)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=9)
    fig.text(0.337, 0.062, label, ha="right", va="center", fontsize=10.5, color=MUTED)


def subspaces(panels):
    fig, axes = grid(
        panels,
        "Overlap of the eight-dimensional input subspaces",
        "Mean squared cosine of the principal angles, averaged equally over Q and V projections and transitions. Each pair uses the same old checkpoint.",
        shape=(14.5, 9.6),
        left=0.126,
        space=0.357,
        foot=0.145,
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        matrix = np.eye(len(r.DIRECTIONS))
        for i, d in enumerate(r.DIRECTIONS):
            for j, e in enumerate(r.DIRECTIONS[i + 1 :], i + 1):
                a = p.rows("angles", subset="all", left=d, right=e)
                if len(a) != p.n:
                    raise ValueError("Incomplete set of subspace pairs.")
                matrix[i, j] = matrix[j, i] = np.mean(r.defined(a, "overlap"))
        im = cells(ax, matrix * 100, SHORT, DIR, Normalize(0, 100), BLUE, lambda v: f"{v:.0f}", size=10)
    bar(fig, im, "Subspace overlap (%)", ticks=[0, 25, 50, 75, 100])
    return fig


def weighted_overlap(panels):
    from .alignment import proof

    fig, axes = grid(
        panels,
        "Share of each matrix’s leading sensitivity captured by other subspaces",
        "Rows supply the leading eight eigenmodes per projection. Columns supply the comparison basis. Percentages use the row spectrum as weights.",
        shape=(15.1, 9.2),
        left=0.125,
        space=0.34,
        foot=0.148,
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        _, matrix = proof(p)
        im = cells(ax, 100 * matrix, SHORT, DIR[1:], Normalize(0, 100), BLUE, lambda x: f"{x:.1f}", size=10.0)
    bar(fig, im, "Weighted overlap (%)", ticks=[0, 25, 50, 75, 100])
    return fig


def call_ratios(panels):
    fig, axes = grid(
        panels,
        "Cross-call interaction for each learned update",
        "Each column identifies the old task by stage. Values above 1 indicate constructive interaction in the local KL approximation.",
        shape=(14.0, 8.2),
        left=0.16,
        space=0.45,
        widths=[7, 9],
        foot=0.15,
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        vals = [
            [float(p.get("call_effects", arm=a, label="raw", i=i)["rho"] or "nan") for i in range(1, p.n + 1)]
            for a in r.ARMS
        ]
        im = cells(
            ax,
            vals,
            range(1, p.n + 1),
            ARMS,
            TwoSlopeNorm(vmin=0, vcenter=1, vmax=4),
            DUAL,
            lambda x: f"{x:.3f}" if abs(x - 1.0) < 0.005 else f"{x:.2f}",
        )
    bar(fig, im, r"Interaction  $\rho = J/S$", ticks=[0, 0.5, 1, 2, 3, 4])
    return fig


def factors(panels):
    fig, axes = grid(
        panels,
        "Multiplicative decomposition of old-task KL",
        "Geometric ratios to the no-Fisher trajectory on the same transitions. The first four columns multiply to the last column.",
        shape=(14.0, 9.4),
        left=0.16,
        space=0.45,
        foot=0.17,
    )
    cols = ["Energy\n$U$", "Sensitivity\n$S/U$", "Interaction\n$J/S$", "Residual\n$2L/J$", "Old KL\n$L$"]
    keys = ["U", "per_energy", "rho", "residual", "L"]
    matrices = []
    for p in panels:
        matrix = []
        for a in r.ARMS[1:]:
            row = p.get("factor_ratios", arm=a, label="raw", reference_arm=r.BASE, reference="raw")
            matrix.append([np.log2(float(row[key])) if int(row["n"]) else np.nan for key in keys])
        matrices.append(np.array(matrix))
    lim = max(2.0, np.ceil(np.nanmax(np.abs(matrices))))
    for ax, matrix in zip(axes.flat, matrices, strict=True):
        im = cells(ax, matrix, cols, ARMS[1:], Normalize(-lim, lim), DUAL, lambda x: f"{2**x:.3g}×", size=10)
        ax.axvline(3.5, color="white", lw=3)
    bar(fig, im, r"Colour scale in $\log_2$ ratios", ticks=[-lim, -lim / 2, 0.0, lim / 2, lim])
    return fig


def matched(panels):
    fig, axes = grid(
        panels,
        "Old-task KL at matched new-task likelihood gains",
        "Each value is the edited KL divided by its rotation control at the same gain. Only transitions reached by all 17 mean curves are included.",
        shape=(14.5, 9.25),
        left=0.131,
        space=0.385,
    )
    for ax, p in zip(axes.flat, panels, strict=True):
        axis(ax, len(DIR), DIR)
        ax.axvline(1, color=INK, lw=1.2, ls=(0, (3, 2)))
        supports = []
        for goal, shift, color, shape in [(0.5, -0.13, COOL, "o"), (0.8, 0.13, WARM, "s")]:
            ratios = []
            for d in r.DIRECTIONS:
                row = p.get("matched_common", goal=goal, left=d, right=d + ".r")
                ratios.append(float(row["L_left"]) / float(row["L_right"]) if int(row["n"]) else np.nan)
            supports.append(f"{row['n']}/{p.n}")
            y = np.arange(len(ratios)) + shift
            ax.scatter(ratios, y, color=color, marker=shape, s=37, lw=0, zorder=3)
        ax.set_xlim(left=0, right=max(ax.get_xlim()[1], 1.07))
        ax.set_title(
            f"50%    {supports[0]}      •      80%    {supports[1]}",
            loc="right",
            color=MUTED,
            size=10,
            weight="normal",
            pad=10,
        )
    fig.legend(
        handles=[
            markers(COOL, "o", "50% of the unedited gain"),
            markers(WARM, "s", "80% of the unedited gain"),
            Line2D([], [], color=INK, ls="--", lw=1.3, label="Same KL as the rotation control"),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.004),
        frameon=False,
    )
    return fig


def score_curves(panels):
    fig, axes = grid(
        panels,
        "Greedy task scores across five update scales",
        "Both axes show changes from the old checkpoint in percentage points. Markers follow 0, 25, 50, 75 and 100% of each update.",
        shape=(14.6, 10.0),
        left=0.108,
        space=0.265,
        foot=0.16,
    )
    styles = [
        ("raw", "Original", INK, "o", "-"),
        ("own", "Previous A", "#805C90", "s", "--"),
        ("joint.r", "Joint rotation", MUTE, "v", ":"),
        ("activation", "Activation", WARM, "^", "-."),
        ("joint", "Joint", COOL, "D", "-"),
    ]
    for ax, p in zip(axes.flat, panels, strict=True):
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.8)
        ax.axhline(0, color=MUTE, lw=1.0)
        ax.axvline(0, color=MUTE, lw=1.0)
        for key, label, col, mark, style in styles:
            rows = []
            for level in (0.0, 0.25, 0.5, 0.75, 1.0):
                items = p.rows("score_points", label=key, alpha=level)
                if len(items) != p.n:
                    raise ValueError("Incomplete score trajectory.")
                rows.append([np.mean(r.defined(items, k)) for k in ("new", "old")])
            x, y = np.asarray(rows).T
            ax.plot(x, y, color=col, ls=style, lw=1.9)
            ax.scatter(
                x[1:], y[1:], s=[21, 31, 42, 63], color=col, marker=mark, zorder=3, lw=0.65, edgecolor="white"
            )
        ax.scatter([0], [0], s=28, color=INK, lw=0, zorder=4)
        ax.margins(x=0.08, y=0.13)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in axes[1, :]:
        ax.set_xlabel("New task", labelpad=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Old task", labelpad=7)
    fig.legend(
        handles=[
            Line2D([], [], color=col, marker=mark, label=label, lw=1.8, ls=style, markersize=6)
            for _, label, col, mark, style in styles
        ],
        loc="lower center",
        ncol=len(styles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.013),
    )
    return fig


def matched_balance(panels):
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 7.45), gridspec_kw=dict(width_ratios=[1, 1, 1.23]))
    fig.subplots_adjust(left=0.245, right=0.965, top=0.77, bottom=0.188, wspace=0.19)
    heading(
        fig,
        "Old-task losses and gains at matched new-task scores",
        "Each row matches a fraction of the original gain. Coverage counts transitions where both updates reached that target.",
    )
    rows = [(p, goal, r.score_balance(p.data["score_matched"], goal)) for p in panels for goal in (0.5, 0.8)]
    y = np.array([i + (i // 2) * 0.45 for i in range(len(rows))])
    labels = [f"{p.title}    {goal:.0%}    {z['n'] if z else 0}/{p.n}" for p, goal, z in rows]
    mx = max([1.0] + [max(z[key]) for _, _, z in rows if z for key in ("loss", "recovery")])
    net = max([1.0] + [max(map(abs, z["effect"])) for _, _, z in rows if z])
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["loss", "recovery", "effect"],
            ["Points lost", "Points gained", "Net score · joint minus original"],
            strict=True,
        )
    ):
        axis(ax, len(rows), labels if not j else [])
        ax.set_title(title, pad=14)
        ax.set_ylim(y[-1] + 0.65, -0.65)
        ax.set_yticks(y, labels if not j else [])
        for t in range(1, len(y) - 1, 2):
            ax.axhline((y[t] + y[t + 1]) * 0.5, color=GRID, lw=0.8)
        if j == 2:
            ax.set_xlim(-1.10 * net, 1.10 * net)
            ax.axvline(0, color=MUTED, lw=1)
        else:
            ax.set_xlim(-0.05 * mx, 1.12 * mx)
        for i, (_, _, z) in enumerate(rows):
            if not z:
                continue
            if j == 2:
                point, lo, hi = z["effect"]
                ax.hlines(y[i], lo, hi, color=INK, lw=1.8)
                ax.scatter(point, y[i], color=INK, s=40, marker="D", zorder=3)
                ax.annotate(
                    f"{point:+.2f}",
                    (point, y[i]),
                    xytext=(0, 9),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                    textcoords="offset points",
                    ha="center",
                    size=9.5,
                    color=INK,
                )
            else:
                before, after = z[key]
                ax.hlines(y[i], before, after, color="#ADBDC8", lw=2.2)
                ax.scatter(before, y[i], s=55, edgecolors=MUTED, facecolors="white", lw=1.5, zorder=3)
                ax.scatter(after, y[i], s=42, c=COOL, lw=0, marker="s", zorder=4)
    fig.legend(
        handles=[
            markers(MUTED, "o", "Original update", True),
            markers(COOL, "s", "Joint edit"),
            Line2D(
                [],
                [],
                color=INK,
                marker="D",
                ls="-",
                lw=1.8,
                markersize=6,
                label="Net difference with paired 95% interval",
            ),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.066),
        frameon=False,
    )
    fig.text(
        0.5,
        0.033,
        "Percentage points. Losses and gains are counted separately by question. Intervals condition on the fitted weights and transitions.",
        ha="center",
        color=MUTED,
        size=10.5,
    )
    return fig


def common_anchor(panels):
    from .transfer_scores import proof

    fig, axes = plt.subplots(4, 4, figsize=(15.4, 11.8), gridspec_kw=dict(width_ratios=[1, 1, 1.16, 1.18]))
    fig.subplots_adjust(left=0.158, right=0.958, top=0.853, bottom=0.115, wspace=0.245, hspace=0.42)
    heading(
        fig,
        "Six learned updates applied to the same old checkpoint",
        "Each Q or V projection has the same update energy across methods before merging. Mean changes use the same no-Fisher checkpoint.",
    )
    columns = ("L", "loss", "old", "new")
    titles = ("Old KL  ·  nats, log scale", "Old points lost", "Old net change", "New net change")
    series = []
    for p in panels:
        _, record = proof(p)
        series.append(
            [[float(r.one(record["macro"], arm=a, mode="layer")[k]) for k in columns] for a in r.ARMS]
        )
    values = np.asarray(series)
    if not np.isfinite(values).all() or np.min(values[:, :, 0]) <= 0 or np.min(values[:, :, 1]) < 0:
        raise ValueError("Invalid transfer means.")
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, pad=14)
        col = values[:, :, j]
        for i, p in enumerate(panels):
            ax = axes[i, j]
            axis(ax, len(ARMS), ARMS if not j else [])
            if not j:
                ax.text(
                    -0.095,
                    1.065,
                    p.title,
                    ha="right",
                    color=INK,
                    size=12,
                    weight="bold",
                    transform=ax.transAxes,
                )
                ax.set_xscale("log")
                mn, mx = np.floor(np.log10(col.min())), np.ceil(np.log10(col.max()))
                ax.set_xticks([10.0**k for k in np.arange(mn, mx + 1)])
                ax.set_xlim(10 ** (mn - 0.08), 10 ** (mx + 0.12))
                ax.tick_params(axis="x", which="minor", size=0)
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            else:
                mn, mx = min(col.min(), 0), max(col.max(), 0)
                span = max(mx - mn, 0.1)
                ax.set_xlim(mn - 0.105 * span, mx + 0.265 * span)
                ax.axvline(0, color=MUTED, lw=1)
            for q, x in enumerate(col[i]):
                color, shape = [(COOL, "s"), (WARM, "D")][q - 4] if q >= 4 else (MUTE, "o")
                if j:
                    ax.hlines(q, 0, x, color=color, lw=1.5, alpha=0.72)
                ax.scatter(x, q, color=color, marker=shape, s=29, lw=0, zorder=3)
                if j:
                    ax.annotate(
                        f"{x:+.2f}" if j >= 2 else f"{x:.2f}",
                        (max(0.0, x), q),
                        xytext=(7, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=INK,
                        size=9.3,
                    )
            if i < len(panels) - 1:
                ax.tick_params(axis="x", labelbottom=False)
    fig.text(
        0.5,
        0.048,
        "KL uses a teacher-forced activation residual. Scores use BF16 greedy generation and are in percentage points.",
        ha="center",
        size=10.7,
        color=MUTED,
    )
    return fig


def history_overlap(panels):
    """Each point compares one transferred update to O-LoRA on the same transition."""
    from .history import REFERENCE, SOURCES, proof

    fig, axes = plt.subplots(4, 4, figsize=(16.6, 13.8),
                             gridspec_kw={"height_ratios": [p.n for p in panels]})
    fig.subplots_adjust(left=0.241, right=0.97, top=0.819, bottom=0.105, wspace=0.18, hspace=0.25)
    heading(
        fig,
        "Historical input overlap and old-task drift relative to O-LoRA",
        "Each ratio compares two updates at one no-Fisher checkpoint, with energy matched per projection. Values below 1 are smaller than O-LoRA.",
    )
    marks = [(COOL, "s", "InfLoRA"), (WARM, "D", "Multi-depth Fisher")]
    fig.legend(handles=[markers(*x) for x in marks], loc="upper left", frameon=False, ncol=2,
               bbox_to_anchor=(0.02, 0.887), columnspacing=1.7, handletextpad=0.3)
    columns = ["history", "activation", "joint", "L"]
    headings = ["O-LoRA history share", "Activation response", "Joint Fisher response", "Old-task KL"]
    wins = np.zeros(len(columns), dtype=int)
    for i, p in enumerate(panels):
        _, rows = proof(p)
        tasks = [f"{a}  →  {b}".replace("_", " ") for a, b in zip(p.order[:-1], p.order[1:], strict=True)]
        for j, key in enumerate(columns):
            ax = axes[i, j]
            axis(ax, p.n, tasks if j == 0 else [])
            ax.tick_params(axis="y", labelsize=10)
            ax.set_xscale("log")
            ticks = [1, 10, 100, 1000] if j == 0 else [0.001, 0.01, 0.1, 1, 10]
            ax.set_xlim((0.56, 4600) if j == 0 else (0.00065, 15.5))
            ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
            ax.tick_params(axis="x", which="minor", size=0)
            ax.tick_params(axis="x", labelbottom=(i == len(panels) - 1))
            ax.yaxis.grid(True, lw=0.52, color=GRID, alpha=0.75)
            ax.axvline(1, color=MUTED, lw=1.2, zorder=1)
            if j == 0:
                ax.text(-0.045, 1.028, p.title, transform=ax.transAxes, ha="right", va="bottom",
                        size=12, weight="bold")
            for arm, dy, (color, marker, _) in zip(SOURCES, [-0.155, 0.155], marks, strict=True):
                ratios = np.array([float(r.one(rows, i=k, arm=arm)[key]) /
                                   float(r.one(rows, i=k, arm=REFERENCE)[key]) for k in range(1, p.n+1)])
                lo, hi = ax.get_xlim()
                if not np.isfinite(ratios).all() or not (lo < ratios.min() <= ratios.max() < hi):
                    raise ValueError("Out-of-range ratio in the O-LoRA comparison.")
                wins[j] += np.count_nonzero(ratios < 1.)
                ax.scatter(ratios, np.arange(p.n) + dy, color=color, marker=marker, s=23, lw=0, zorder=3)
    for j, label in enumerate(headings):
        total = len(SOURCES)*sum(p.n for p in panels)
        axes[0, j].set_title(label, pad=31, size=12.8)
        axes[0, j].text(0.5, 1.06, f"{wins[j]} of {total} below 1", transform=axes[0, j].transAxes,
                        color=MUTED, ha="center", va="bottom", size=10.6)
    fig.text(0.5, 0.048, "Ratio to O-LoRA on each task switch  ·  Log scales  ·  The history share uses the span of all previous O-LoRA input factors.",
             size=11, color=MUTED, ha="center")
    return fig


PAGES = [
    ("directions", old_drift),
    ("generation", generation),
    ("score-curves", score_curves),
    ("matched-scores", matched_balance),
    ("matched", matched),
    ("subspaces", subspaces),
    ("weighted-subspaces", weighted_overlap),
    ("cross-calls", call_ratios),
    ("decomposition", factors),
    ("common-anchor", common_anchor),
    ("history", history_overlap),
]


def render(panels, out):
    paper()
    out.mkdir(exist_ok=True, parents=True)
    with PdfPages(
        out / "interventions.pdf", metadata={"CreationDate": None, "Title": "Frozen checkpoint interventions in looped language models"}
    ) as pdf:
        for name, plot in PAGES:
            fig = plot(panels)
            fig.savefig(out / (name + ".png"), dpi=180)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=r.OUT)
    args = parser.parse_args()
    render(r.load(args.root), args.root / "figures")
