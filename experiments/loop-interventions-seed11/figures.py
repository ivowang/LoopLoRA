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
    "Final diagonal",
    "Final tied",
    "Joint",
    "Prediction",
)
SHORT = ("Old A", "Act.", "Local", "M-local", "Diag.", "Tied", "Joint", "Pred.")
ARMS = ("No Fisher", "LoRA", "O-LoRA", "SD-LoRA", "InfLoRA", "LoopLoRA")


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
        "One frozen update per transition. Rotation controls match the pre-merge edit strength and singular values.",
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
    fig.text(
        0.028,
        0.854,
        "KL in nats per answer token, averaged by question and transition",
        size=10.5,
        color=MUTED,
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


def call_ratios(panels):
    fig, axes = grid(
        panels,
        "Cross-call interaction for each learned update",
        "Each column identifies the old task by stage. Values above 1 indicate constructive interaction in the local KL approximation.",
        shape=(14.0, 8.2),
        left=0.118,
        space=0.324,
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
            lambda x: f"{x:.2f}",
        )
    bar(fig, im, r"Interaction  $\rho = J/S$", ticks=[0, 0.5, 1, 2, 3, 4])
    return fig


def factors(panels):
    fig, axes = grid(
        panels,
        "Multiplicative decomposition of old-task KL",
        "Geometric ratios to the no-Fisher trajectory on the same transitions. The first four columns multiply to the last column.",
        shape=(14.0, 8.3),
        left=0.116,
        space=0.328,
        foot=0.154,
    )
    cols = [r"$U$", r"$S/U$", r"$J/S$", r"$2L/J$", r"KL  $L$"]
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
            f"{supports[0]}   •   {supports[1]} transitions",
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


PAGES = [
    ("directions", old_drift),
    ("generation", generation),
    ("score-curves", score_curves),
    ("matched", matched),
    ("subspaces", subspaces),
    ("cross-calls", call_ratios),
    ("decomposition", factors),
]


def render(panels, out):
    paper()
    out.mkdir(exist_ok=True, parents=True)
    with PdfPages(
        out / "interventions.pdf", metadata={"CreationDate": None, "Title": "Frozen LoopLoRA interventions"}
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
