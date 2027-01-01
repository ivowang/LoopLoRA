"""Reproducible figures; input is the public tables, no GPU or private data."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "docs" / "empirical_study" / "ouro-pilot"
FIG = ROOT / "figures"
DOMAINS = ("math", "code", "if")
LABEL = ("Math", "Code", "Instruction following", "ARC-Challenge")
NAVY = "#182c45"
TEAL = "#008470"
BLUE = "#345eae"
ORANGE = "#c55224"
GRAY = "#64748b"
FAINT = "#e9eef4"


def table(name):
    with (ROOT / "tables" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def pick(rows, **where):
    return [x for x in rows if all(str(x[k]) == str(v) for k, v in where.items())]


def one(rows, **where):
    hits = pick(rows, **where)
    if len(hits) != 1:
        raise ValueError((where, len(hits)))
    return hits[0]


def coordinates(rows, arm, suite, depth=4):
    points = ["start", *[arm + "-" + s for s in ("064", "128", "192")]]
    return np.array(
        [float(one(rows, point=p, suite=suite, depth=depth, mode="dev")["score"]) for p in points]
    )


def domain_curves(rows, arm, domain):
    observations = sorted(pick(rows, arm=arm, domain=domain), key=lambda x: int(x["step"]))
    bins = []
    for sample in observations:
        bins.extend(
            [[float(sample[key]) for key in ("reward", "all_wrong", "mixed", "all_right")]]
            * int(sample["groups"])
        )
    if len(bins) != 768:
        raise ValueError("Need 768 prompts in order")
    # One row is the exact average of four or twelve groups, both divide 48.
    return np.array(bins).reshape(16, 48, 4).mean(1)


def canvas(r, c, w, h, title, subtitle):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c8d3de",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(r, c, figsize=(w, h), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.10, top=0.77, hspace=0.47, wspace=0.28)
    fig.text(0.055, 0.955, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.055, 0.898, subtitle, fontsize=10.5, color=GRAY, va="top")
    for ax in axes.flat:
        ax.grid(axis="y", color=FAINT, lw=1)
        ax.tick_params(axis="both", labelsize=9.5, pad=6)
    return fig, axes


def legend(fig, handles):
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.86),
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        columnspacing=2.0,
        handlelength=1.6,
    )


def finish(fig, name):
    import matplotlib.pyplot as plt

    FIG.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIG / (name + ".png"), dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def depth():
    from matplotlib.patches import Patch

    sampled = table("sample-depth")
    scores = table("evaluations")
    fig, axes = canvas(
        2,
        3,
        12,
        7.9,
        "How often does a prompt produce a learning signal?",
        "Ouro-1.4B after the shared warm-up   /   96 held-out questions per domain   /   8 independent draws per question",
    )
    x = np.arange(1, 5)
    for i, name in enumerate(DOMAINS):
        rows = [one(sampled, suite=name, point="start", depth=d, upstream="all") for d in x]
        greedy = [float(one(scores, suite=name, mode="dev", depth=d, point="start")["score"]) for d in x]
        ax, bx = axes[:, i]
        ax.set_title(LABEL[i], loc="left", pad=11)
        handles = []
        for data, color, label, style, marker in (
            (greedy, BLUE, "Greedy", "-", "o"),
            ([float(r["pass1"]) for r in rows], TEAL, "Sampled pass@1", "-", "s"),
            ([float(r["pass8"]) for r in rows], NAVY, "Sampled pass@8", "--", "^"),
        ):
            (line,) = ax.plot(x, data, color=color, ls=style, marker=marker, lw=2.1, ms=5.2, label=label)
            handles.append(line)
        offset = np.zeros(4)
        for key, color, label in (
            ("all_zero", "#e0e6ed", "All fail"),
            ("variable", TEAL, "Mixed rewards"),
            ("all_one", "#e6a24b", "All pass"),
        ):
            y = np.array([float(r[key]) for r in rows])
            bx.bar(x, y, width=0.64, color=color, bottom=offset)
            handles.append(Patch(facecolor=color, label=label))
            if key == "variable":
                for j, v in enumerate(y):
                    bx.text(
                        j + 1,
                        offset[j] + v / 2 if v > 10 else offset[j] - 8,
                        f"{v:.0f}%",
                        va="center",
                        ha="center",
                        color="white" if v > 10 else NAVY,
                        fontsize=9.3,
                        fontweight="bold",
                    )
            offset += y
        for axis in (ax, bx):
            axis.set_xticks(x)
            axis.set_xlim(0.52, 4.48)
            axis.set_ylim(-2, 102)
            axis.set_yticks([0, 25, 50, 75, 100])
        bx.set_xlabel("Readout depth")
    axes[0, 0].set_ylabel("Correct (%)")
    axes[1, 0].set_ylabel("Prompt groups (%)")
    legend(fig, handles)
    finish(fig, "initial-depth")


def trajectories():
    scores = table("evaluations")
    fig, axes = canvas(
        2,
        4,
        13.4,
        7.6,
        "Which gains survive later training?",
        "Greedy development scores at depth 4   /   Shading marks the sequential exposure window   /   ARC is held out",
    )
    x = np.arange(4)
    for j, obj in enumerate(("sft", "rl")):
        for i, suite in enumerate((*DOMAINS, "arc_challenge_dev")):
            ax = axes[j, i]
            if i < 3:
                ax.axvspan(i, i + 1, facecolor="#f2ede5", alpha=0.9, zorder=-2)
            handles = []
            for order, color, label, marker in (
                ("seq", ORANGE, "Sequential", "o"),
                ("mixed", BLUE, "Mixed", "s"),
            ):
                y = coordinates(scores, order + "-" + obj, suite)
                (line,) = ax.plot(x, y, lw=2.25, ms=5.5, color=color, marker=marker, label=label)
                handles.append(line)
            if not j:
                ax.set_title(LABEL[i], loc="left", pad=12)
            ax.set_xlim(-0.1, 3.1)
            ax.set_xticks(x, labels=["0", "64", "128", "192"])
            if j:
                ax.set_xlabel("Updates")
            if i == 0:
                ax.set_ylabel(("SFT" if not j else "GRPO") + "   /   Score (%)")
    for i in range(4):
        values = [v for ax in axes[:, i] for line in ax.get_lines() for v in line.get_ydata()]
        low = max(0.0, 5 * np.floor((min(values) - 4) / 5))
        high = min(100.0, 5 * np.ceil((max(values) + 4) / 5))
        for ax in axes[:, i]:
            ax.set_ylim(low, high)
    legend(fig, handles)
    finish(fig, "stage-scores")


def online():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    data = table("online-rewards")
    fig, axes = canvas(
        2,
        3,
        12,
        7.8,
        "Where does GRPO get nonzero relative advantages?",
        "Online rewards by domain exposure   /   16 bins of 48 matched prompts   /   Each prompt contributes 8 completions",
    )
    x = np.arange(24, 768, 48)
    handles = []
    for j, (arm, lab) in enumerate((("seq-rl", "Sequential"), ("mixed-rl", "Mixed"))):
        for i, name in enumerate(DOMAINS):
            ax = axes[j, i]
            y = 100 * domain_curves(data, arm, name)
            for color, label, index in (
                ("#e0e6ed", "All fail", 1),
                (TEAL, "Mixed rewards", 2),
                ("#e6a24b", "All pass", 3),
            ):
                ax.bar(x, y[:, index], width=46, bottom=y[:, 1:index].sum(axis=1), color=color)
                if j + i == 0:
                    handles.append(Patch(color=color, label=label))
            ax.plot(x, y[:, 0], color=NAVY, lw=2.1, marker=".", ms=5.3)
            if not j:
                ax.set_title(LABEL[i], loc="left", pad=9)
            if i == 0:
                ax.set_ylabel(lab + "   /   %")
            ax.set_xlim(0, 768)
            ax.set_ylim(0, 102)
            ax.set_xticks([0, 192, 384, 576, 768])
            if j:
                ax.set_xlabel("Domain prompts seen")
    handles.append(Line2D([0], [0], color=NAVY, lw=2, label="Mean reward (%)"))
    legend(fig, handles)
    finish(fig, "training-rewards")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=("depth", "trajectories", "online"))
    for name in p.parse_args().names:
        {"depth": depth, "trajectories": trajectories, "online": online}[name]()
