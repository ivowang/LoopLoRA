"""Reproducible figures; input is the public tables, no GPU or private data."""

import argparse

import numpy as np

from .formatting import ROOT, table, pick, one, signed

FIG = ROOT / "figures"
DOMAINS = ("math", "code", "if")
LABEL = ("Math", "Code", "Instruction following", "ARC-Challenge")
NAVY = "#182c45"
TEAL = "#008470"
BLUE = "#345eae"
ORANGE = "#c55224"
GRAY = "#64748b"
FAINT = "#e9eef4"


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


def interval(cells, suite, obj, mode, d):
    x = one(cells, suite=suite, objective=obj, mode=mode, depth=d)
    lo, v, hi = (float(x[f]) for f in ("low", "diff", "high"))
    if not lo - 1e-6 <= v <= hi + 1e-6:
        raise ValueError("Point and interval disagree")
    return lo, v, hi


def contributions(rows, suite, obj):
    x = one(rows, suite=suite, objective=obj, depth=4)
    vs = [float(x[f + "_diff"]) for f in ("pre", "gain", "remaining", "final")]
    if abs(sum(vs[:3]) - vs[-1]) > 1e-6:
        raise ValueError("Nonadditive contributions")
    return vs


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
        "How often do eight draws yield different rewards?",
        "Ouro-1.4B after the shared warm-up   /   96 held-out questions per domain   /   8 independent draws per question",
    )
    x = np.arange(1, 5)
    for i, name in enumerate(DOMAINS):
        rows = [one(sampled, suite=name, point="start", depth=d, upstream="all") for d in x]
        greedy = [
            float(one(scores, suite=name, mode="dev", depth=d, point="start")["score"]) for d in x
        ]
        ax, bx = axes[:, i]
        ax.set_title(LABEL[i], loc="left", pad=11)
        handles = []
        for data, color, label, style, marker in (
            (greedy, BLUE, "Greedy", "-", "o"),
            ([float(r["pass1"]) for r in rows], TEAL, "Sampled pass@1", "-", "s"),
            ([float(r["pass8"]) for r in rows], NAVY, "Sampled pass@8", "--", "^"),
        ):
            (line,) = ax.plot(
                x, data, color=color, ls=style, marker=marker, lw=2.1, ms=5.2, label=label
            )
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


def depth_gaps():
    from matplotlib.lines import Line2D

    fig, axes = canvas(
        2,
        3,
        12.4,
        8.2,
        "Does the order gap change with readout depth?",
        "End of training   /   Sequential minus mixed in percentage points   /   95% paired question bootstrap intervals",
    )
    cells = table("paired-effects")
    handles = []
    ds = np.arange(1, 5)
    domains = ("dev3", *DOMAINS, "arc_challenge_dev")
    colors = (BLUE, ORANGE)
    titles = ("Three-domain mean", *LABEL)
    for j, ax in enumerate(axes.flat):
        if j == 5:
            suite = "dev3"
            ax.set_title("Mean order gap, GRPO − SFT", loc="left", pad=9, fontsize=11.5)
            groups = [("rl_gap_minus_sft_gap", TEAL, "D", 0)]
        else:
            suite = domains[j]
            ax.set_title(titles[j], loc="left", pad=9, fontsize=11.5)
            groups = [("sft", colors[0], "o", -0.075), ("rl", colors[1], "s", 0.075)]
        ax.axhline(0, color=GRAY, lw=1, ls=(0, (3, 3)))
        for obj, color, marker, offset in groups:
            lo, y, hi = np.array([interval(cells, suite, obj, "dev", d) for d in ds]).T
            err = np.maximum(0, np.array([y - lo, hi - y]))
            ax.errorbar(
                ds + offset,
                y,
                yerr=err,
                color=color,
                elinewidth=1.1,
                capsize=3,
                marker=marker,
                lw=1.75,
                ms=5.4,
            )
        ax.set_xticks(ds)
        ax.set_xlim(0.65, 4.35)
        if j >= 3:
            ax.set_xlabel("Readout depth")
        if not j % 3:
            ax.set_ylabel("Gap (pp)")
    lo, hi = [min(a.get_ylim()[0] for a in axes.flat), max(a.get_ylim()[1] for a in axes.flat)]
    lim = 5 * np.ceil(max(-lo, hi) / 5)
    for ax in axes.flat:
        ax.set_ylim(-lim, lim)
    for color, name, marker in (
        (BLUE, "SFT", "o"),
        (ORANGE, "GRPO", "s"),
        (TEAL, "Difference of gaps", "D"),
    ):
        handles.append(Line2D([0], [0], color=color, lw=2, marker=marker, label=name))
    legend(fig, handles)
    finish(fig, "depth-gaps")


def decomposition():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    rows = table("gap-decomposition")
    fig, axes = canvas(
        1,
        2,
        11.6,
        5.9,
        "Where does the final order gap arise?",
        "Depth 4   /   Each bar is a sequential-minus-mixed contrast in the same time window   /   Bars sum to the diamond",
    )
    fig.subplots_adjust(top=0.70, left=0.075, right=0.975, bottom=0.12, wspace=0.16)
    palette = (BLUE, ORANGE, TEAL)
    titles = ("Before window", "Gain in window", "Change afterwards")
    x = np.arange(3)
    for j, (obj, title) in enumerate((("sft", "SFT"), ("rl", "GRPO"))):
        ax = axes[0, j]
        values = np.array([contributions(rows, k, obj) for k in DOMAINS])
        ax.set_title(title, loc="left", pad=9)
        ax.axhline(0, color=GRAY, lw=0.9)
        for i, color in enumerate(palette):
            ax.bar(x + (i - 1) * 0.19, values[:, i], color=color, width=0.17)
        ax.scatter(
            x, values[:, -1], marker="D", s=54, color=NAVY, edgecolor="white", lw=1, zorder=3
        )
        ax.set_xticks(x, labels=["Math", "Code", "Instructions"])
        ax.set_xlim(-0.53, 2.53)
        if not j:
            ax.set_ylabel("Gap (pp)")
    lim = 5 * np.ceil(max(abs(v) for a in axes.flat for v in a.get_ylim()) / 5)
    for ax in axes.flat:
        ax.set_ylim(-lim, lim)
    handles = [Patch(color=c, label=t) for c, t in zip(palette, titles, strict=True)]
    handles.append(Line2D([0], [0], ls="", marker="D", color=NAVY, label="Final gap"))
    legend(fig, handles)
    finish(fig, "gap-components")


PUBLIC_LABELS = (
    "MATH-500",
    "GSM8K",
    "AIME 2024",
    "AIME 2025",
    "HumanEval+",
    "MBPP+",
    "LCB 2025 slice",
    "IFEval",
    "IFBench",
    "MMLU-Pro",
    "ARC-Challenge",
)


def external():
    from .records import PUBLIC

    cells = table("paired-effects")
    names = PUBLIC_LABELS
    fig, axes = canvas(
        1,
        3,
        13.5,
        7.3,
        "How do the two schedules compare on held-out suites?",
        "Sequential minus mixed in percentage points   /   Depth 4   /   95% paired question bootstrap intervals",
    )
    fig.subplots_adjust(left=0.155, right=0.965, bottom=0.105, top=0.775, wspace=0.22)
    colors = (BLUE, ORANGE, TEAL)
    y = np.arange(len(PUBLIC))
    bound = 0
    for j, (obj, title) in enumerate(
        (("sft", "SFT"), ("rl", "GRPO"), ("rl_gap_minus_sft_gap", "GRPO gap − SFT gap"))
    ):
        ax = axes[0, j]
        ax.grid(False)
        ax.axvline(0, lw=1.2, color=GRAY, ls="--")
        ax.set_title(title, pad=14, fontsize=12)
        for b, e in ((-0.5, 3.5), (6.5, 8.5)):
            ax.axhspan(b, e, facecolor="#f2f6fb", zorder=-3)
        for h in (3.5, 6.5, 8.5):
            ax.axhline(h, lw=0.8, color=FAINT)
        lo, v, hi = np.array([interval(cells, k, obj, "external", 4) for k in PUBLIC]).T
        ax.hlines(y, lo, hi, color=colors[j], lw=2)
        ax.scatter(v, y, s=38, color=colors[j], edgecolor="white", lw=0.7, zorder=4)
        bound = max(bound, max(abs(lo)), max(abs(hi)))
        ax.set_yticks(y, labels=names if j == 0 else [""] * len(y))
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_xlabel("Difference (pp)" if j == 2 else "Order gap (pp)")
    lim = 5 * np.ceil((bound + 1) / 5)
    for ax in axes.flat:
        ax.set_xlim(-lim, lim)
    finish(fig, "external-gaps")


def gain_arrays(rows, arm):
    from .records import PUBLIC

    out = []
    for k in (*DOMAINS, *PUBLIC):
        r = one(rows, arm=arm, depth=4, mode="dev" if k in DOMAINS else "external", suite=k)
        if abs(float(r["first"]) - float(r["second"]) - float(r["diff"])) > 1e-6:
            raise ValueError("Mismatch between scores and changes")
        out.append([float(r[key]) for key in ("low", "diff", "high")])
    return np.array(out).T


def improvements():
    from matplotlib.lines import Line2D

    rows = table("versus-start")
    labels = ("Math · dev", "Code · dev", "Instructions · dev", *PUBLIC_LABELS)
    objectives = [("sft", "SFT")]
    if any(x["arm"] == "mixed-rl" and x["mode"] == "external" for x in rows):
        objectives.append(("rl", "GRPO"))
    n = len(objectives)
    fig, axes = canvas(
        1,
        n,
        12.4 if n == 2 else 10.6,
        8.6,
        "How much changed from the common start?",
        "Depth 4   /   Endpoint minus warm-up in percentage points   /   95% paired question bootstrap intervals",
    )
    fig.subplots_adjust(
        left=0.192 if n == 2 else 0.214, right=0.96, bottom=0.085, top=0.745, wspace=0.12
    )
    bound = 0
    y = np.arange(len(labels))
    styles = (("seq", "Sequential", ORANGE, "o", -0.155), ("mixed", "Mixed", BLUE, "s", 0.155))
    for i, (obj, title) in enumerate(objectives):
        ax = axes[0, i]
        ax.grid(False)
        ax.axvline(0, lw=1.1, color=GRAY, ls="--")
        ax.set_title(title, fontsize=12, pad=10)
        for b, e in ((-0.5, 2.5), (6.5, 9.5), (11.5, 13.5)):
            ax.axhspan(b, e, facecolor="#f0f4f9", zorder=-3)
        for arm, _, color, marker, offset in styles:
            lo, v, hi = gain_arrays(rows, arm + "-" + obj)
            bound = max(bound, max(abs(lo)), max(abs(hi)))
            ax.hlines(y + offset, lo, hi, color=color, lw=1.6)
            ax.scatter(
                v, y + offset, color=color, s=31, marker=marker, edgecolor="white", lw=0.6, zorder=4
            )
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(y, labels=labels if not i else [""] * len(labels))
        ax.set_xlabel("Score change (pp)")
    lim = 5 * np.ceil((bound + 0.5) / 5)
    for ax in axes.flat:
        ax.set_xlim(-lim, lim)
    legend(fig, [Line2D([0], [0], color=c, marker=m, lw=1.6, label=t) for _, t, c, m, _ in styles])
    finish(fig, "versus-start")


def gap_grid(rows, suite, obj):
    seq, mix = (
        np.stack([coordinates(rows, o + "-" + obj, suite, d) for d in range(1, 5)])
        for o in ("seq", "mixed")
    )
    if not np.array_equal(seq[:, 0], mix[:, 0]):
        raise ValueError("Different starts")
    return (seq - mix)[:, 1:]


def time_depth():
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    rows = table("evaluations")
    objectives = [("sft", "SFT")]
    if any(x["point"] == "mixed-rl-192" for x in rows):
        objectives.append(("rl", "GRPO"))
    size = len(objectives)
    grids = [[gap_grid(rows, suite, obj) for suite in DOMAINS] for obj, _ in objectives]
    fig, axes = canvas(
        size,
        3,
        12.2,
        4.9 if size == 1 else 8.3,
        "Sequential minus mixed across training and depth",
        "Development scores in percentage points   /   Outlined column marks the end of the sequential task window",
    )
    fig.subplots_adjust(
        left=0.074,
        right=0.88,
        bottom=0.155 if size == 1 else 0.1,
        top=0.70 if size == 1 else 0.80,
        hspace=0.32,
        wspace=0.21,
    )
    palette = LinearSegmentedColormap.from_list("order", [BLUE, "#f8f9fc", ORANGE])
    limit = max(1, np.ceil(np.max(np.abs(grids))))
    for j, (_, label) in enumerate(objectives):
        for i, suite in enumerate(DOMAINS):
            ax = axes[j, i]
            ax.grid(False)
            ax.spines["bottom"].set_visible(False)
            values = grids[j][i]
            cmap = ax.imshow(
                values,
                cmap=palette,
                vmin=-limit,
                vmax=limit,
                aspect="auto",
                interpolation="nearest",
            )
            for (r, c), value in np.ndenumerate(values):
                ax.text(
                    c,
                    r,
                    signed(round(float(value), 6)),
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if abs(value) > 0.64 * limit else NAVY,
                )
            ax.add_patch(Rectangle((i - 0.48, -0.475), 0.96, 3.95, fill=False, ec=NAVY, lw=1.45))
            ax.set_xticks([0, 1, 2], labels=["64", "128", "192"])
            ax.set_yticks(range(4), labels=["1", "2", "3", "4"])
            if not j:
                ax.set_title(LABEL[i], loc="left", pad=10)
            if not i:
                ax.set_ylabel(label + "   /   Readout depth")
            if j == size - 1:
                ax.set_xlabel("Updates")
    cax = fig.add_axes([0.907, 0.19 if size == 1 else 0.165, 0.012, 0.465 if size == 1 else 0.56])
    cbar = fig.colorbar(cmap, cax=cax)
    cbar.outline.set_visible(False)
    cax.set_title("Gap (pp)", fontsize=9.5, pad=10)
    finish(fig, "time-depth")


def arc_coordinates(rows, arm, depth, key):
    states = ["start", *[f"{arm}-{i:03d}" for i in (64, 128, 192)]]
    cells = [one(rows, point=p, depth=depth, subset="all") for p in states]
    for v in cells:
        if (
            int(v["n"]) != 293
            or abs(float(v["accuracy"]) - 100 * int(v["four_correct"]) / 1172) > 1e-6
        ):
            raise ValueError("Wrong ARC rotation panel")
    return np.array([float(r[key]) for r in cells])


def arc_order():
    rows = table("arc-rotation")
    fig, axes = canvas(
        2,
        3,
        12.4,
        7.8,
        "How stable are choices when options move?",
        "ARC development set   /   293 four-option questions   /   Four cyclic orders per question   /   Shading marks the code window",
    )
    x = np.arange(4)
    for j, depth in enumerate((3, 4)):
        for i, (key, title) in enumerate(
            (
                ("accuracy", "Accuracy across orders"),
                ("wrong_D", "Chose D when D was wrong"),
                ("invariant", "Same content in all orders"),
            )
        ):
            ax = axes[j, i]
            ax.axvspan(1, 2, facecolor="#f2ede5", zorder=-2)
            handles = []
            for arm, color, label, marker, style in (
                ("seq-sft", ORANGE, "SFT sequential", "o", "-"),
                ("mixed-sft", BLUE, "SFT mixed", "s", "-"),
                ("seq-rl", TEAL, "GRPO sequential", "^", "--"),
                ("mixed-rl", "#80449b", "GRPO mixed", "D", "--"),
            ):
                y = arc_coordinates(rows, arm, depth, key)
                (line,) = ax.plot(
                    x,
                    y,
                    color=color,
                    marker=marker,
                    linestyle=style,
                    lw=1.9,
                    ms=5.8,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    label=label,
                )
                handles.append(line)
            if not j:
                ax.set_title(title, loc="left", pad=10, fontsize=11.5)
            if i == 0:
                ax.set_ylabel(f"Depth {depth}    /    %")
            if j:
                ax.set_xlabel("Updates")
            ax.set_xticks(x, labels=["0", "64", "128", "192"])
            ax.set_xlim(-0.08, 3.08)
    for col in axes.T:
        v = np.concatenate([x.get_ydata() for a in col for x in a.lines])
        low = max(0, 5 * np.floor((min(v) - 2) / 5))
        high = min(100, 5 * np.ceil((max(v) + 2) / 5))
        for a in col:
            a.set_ylim(low, high)
    legend(fig, handles)
    finish(fig, "arc-order")


def repeat_points(gaps, summary, obj, t):
    from .agreement import VERSIONS

    info = one(summary, objective=obj, step=t, suite="dev3")
    counts = [(info["primary_" + k], info["stable_" + k]) for k in ("seq", "mixed")]
    exact = [
        float(one(gaps, version=v, step=t, objective=obj)["gap"]) * 288 / 100 for v in VERSIONS
    ]
    net = [round(x) for x in exact]
    if (
        not np.allclose(net, exact, rtol=0, atol=1e-6)
        or (min(net), max(net)) != (info["min_net"], info["max_net"])
        or net[0] != counts[0][0] - counts[1][0]
        or any(not 0 <= stable <= initial for initial, stable in counts)
    ):
        raise ValueError("Inconsistent paired counts")
    return net, counts


def repeats():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from .agreement import persistence

    gaps = table("decode-gaps")
    summary = persistence(True)
    fig, axes = canvas(
        1,
        2,
        12.1,
        6.3,
        "Which differences persist across decodes?",
        "Same weights and 288 development questions   /   Depth 4   /   Each point is a pair of decodes with the same training objective",
    )
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.71, wspace=0.23)
    a, b = axes[0]
    a.set_title("Net questions correct", loc="left", pad=10)
    b.set_title("Correct on one schedule only", loc="left", pad=10)
    names = []
    bound = total = 0
    pairs = [(k, t) for k in ("sft", "rl") for t in (64, 128, 192)]
    yy = [0, 1, 2, 3.4, 4.4, 5.4]
    marks = [
        ("o", NAVY, "Primary"),
        ("s", BLUE, "New GPU"),
        ("D", ORANGE, "Forward order"),
        ("^", TEAL, "Reverse order"),
    ]
    for y, (key, t) in zip(yy, pairs, strict=True):
        net, counts = repeat_points(gaps, summary, key, t)
        names.append(("SFT" if key == "sft" else "GRPO") + f"    {t:>3d}")
        bound = max(bound, *map(abs, net))
        for i, (marker, c, _) in enumerate(marks):
            a.scatter(
                net[i],
                y + (i - 1.5) * 0.175,
                marker=marker,
                s=42,
                c=c,
                edgecolor="white",
                lw=0.6,
                zorder=5,
            )
        for direction, (primary, stable), c in zip((1, -1), counts, (TEAL, BLUE), strict=True):
            total = max(total, primary)
            b.barh(y, direction * primary, color=c, alpha=0.22, height=0.52)
            b.barh(y, direction * stable, color=c, height=0.52)
            b.text(
                direction * (primary + 0.7),
                y,
                f"{stable}/{primary}",
                ha="left" if direction == 1 else "right",
                va="center",
                fontsize=9,
                color=NAVY,
            )
    for ax in (a, b):
        ax.set_ylim(6, -0.6)
        ax.grid(False)
        ax.grid(axis="x", color=FAINT, lw=0.9)
        ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
        ax.axhline(2.7, color="#ccd7e0", lw=0.85)
    a.set_yticks(yy, labels=names)
    b.set_yticks([])
    a.set_xlim(-bound - 1, bound + 1)
    b.set_xlim(-total - 8, total + 8)
    b.xaxis.set_major_formatter(lambda v, pos: str(abs(int(v))))
    a.set_xlabel("Sequential minus mixed (questions)")
    b.set_xlabel("Mixed only     /     Sequential only")
    handles = [Line2D([], [], ls="", marker=m, color=c, label=label) for m, c, label in marks]
    handles.extend(
        [
            Patch(color=GRAY, label="All four decodes"),
            Patch(color=GRAY, alpha=0.22, label="Primary total"),
        ]
    )
    legend(fig, handles)
    finish(fig, "decode-agreement")


def gap_pair(rows, key, objective, mode):
    r = one(rows, objective=objective, mode=mode, suite=key, step=192)
    raw, fixed, delta = (float(r[k]) for k in ("second", "first", "diff"))
    if abs(fixed - raw - delta) > 1e-7:
        raise ValueError("Inconsistent shift in order gap")
    return raw, fixed


def fixed_gaps():
    from .records import PUBLIC
    from matplotlib.lines import Line2D

    rows = table("fixed-pairs")
    tasks = ("dev3", *DOMAINS, "arc_challenge_dev", *PUBLIC)
    labels = (
        "3-domain mean",
        "Math",
        "Code",
        "Instructions",
        "ARC dev",
        "MATH-500",
        "GSM8K",
        "AIME 2024",
        "AIME 2025",
        "HumanEval+",
        "MBPP+",
        "LCB 2025 slice",
        "IFEval",
        "IFBench",
        "MMLU-Pro",
        "ARC test",
    )
    fig, axes = canvas(
        1,
        2,
        12.4,
        8.4,
        "How sensitive is the order gap to numerical settings?",
        "Sequential minus mixed accuracy (pp)   /   Same four-round checkpoints   /   Greedy decoding",
    )
    fig.subplots_adjust(left=0.155, top=0.792, bottom=0.08, wspace=0.13)
    values = {
        obj: [gap_pair(rows, k, obj, "dev" if j < 5 else "external") for j, k in enumerate(tasks)]
        for obj in ("sft", "rl")
    }
    extent = max(5, 2 * np.ceil((np.max(np.abs(list(values.values()))) + 0.45) / 2))
    for j, (obj, title) in enumerate((("sft", "SFT"), ("rl", "GRPO"))):
        ax = axes[0, j]
        ax.set_title(title, loc="left", fontsize=12, pad=8)
        ax.grid(False, axis="y")
        ax.grid(axis="x", color=FAINT)
        ax.axvline(0, lw=1, color=GRAY)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(len(tasks) - 0.5, -0.5)
        ax.set_yticks(np.arange(len(tasks)), labels if not j else [""] * len(tasks))
        ax.axhspan(-0.5, 4.5, color="#eff5fb", zorder=-3)
        for y in (4.5, 8.5, 11.5, 13.5):
            ax.axhline(y, color="#cbd5df", lw=0.9)
        for y, (raw, control) in enumerate(values[obj]):
            ax.plot([raw, control], [y, y], color="#8a9aaa", lw=2)
            ax.scatter([raw], [y], s=32, color=BLUE, zorder=3)
            ax.scatter(
                [control],
                [y],
                s=86,
                marker="s",
                facecolor="none",
                edgecolor=ORANGE,
                lw=1.65,
                zorder=4,
            )
        ax.set_xlabel("Order gap (pp)")
    legend(
        fig,
        [
            Line2D([], [], color=BLUE, marker="o", ls="", label="Primary decode"),
            Line2D(
                [],
                [],
                color=ORANGE,
                marker="s",
                markerfacecolor="none",
                ls="",
                label="Fixed reductions",
            ),
        ],
    )
    finish(fig, "fixed-gaps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    funcs = (
        depth,
        trajectories,
        online,
        depth_gaps,
        decomposition,
        external,
        time_depth,
        improvements,
        arc_order,
        repeats,
        fixed_gaps,
    )
    options = {f.__name__: f for f in funcs}
    p.add_argument("names", nargs="+", choices=options)
    for name in p.parse_args().names:
        options[name]()
