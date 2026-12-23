"""Build the paper figure and offline explorer from the checked task panel. Uses no weights."""
import argparse
import json
from math import ceil, isclose, isfinite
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
    fig.text(.03, .044, "TRACE uses strict OP over 8 tasks.   CRG uses pass@1 over 10 tasks.   "
             "BWT averages final minus immediate scores for all but the last task (points).",
             color=MUTED, fontsize=9)
    for extension in ("pdf", "png"):
        meta = {"Creator": "LoopLoRA", "CreationDate": None, "ModDate": None} if extension == "pdf" else {}
        fig.savefig(out / f"immediate-final.{extension}", dpi=200, metadata=meta)
    plt.close(fig)


def interval_row(panel, adapter, effect, *, treatment=None):
    """Bind the estimated interval and contributions to the two displayed trajectories."""
    joint, base = (panel["series"][arm] for arm in (treatment or "wm-" + adapter, adapter))
    n = len(panel["order"])
    final, instant, bwt = (joint[k] - base[k] for k in ("average", "immediate", "bwt"))
    later = bwt * (n - 1) / n
    lo, hi = (effect["A"][k] for k in ("prompt_lower", "prompt_upper"))
    if (not (isfinite(lo) and isfinite(hi) and lo <= hi)
            or not isclose(instant + later, final, abs_tol=1e-9, rel_tol=0.)
            or any(not isclose(effect[k]["delta"], v, abs_tol=1e-9, rel_tol=0.)
                   for k, v in (("A", final), ("I", instant), ("BWT", bwt)))):
        raise ValueError("Invalid paired interval or mismatched comparison.")
    return lo, hi, final, instant, later


def intervals(data, paired):
    if paired["draws"] != 2000 or paired["seed"] != 11:
        raise ValueError("Different resampling design.")
    result = {}
    for key in PANELS:
        item = paired["settings"][key]
        panel = data["runs"][key]
        if panel["order"] != item["order"]:
            raise ValueError("Paired differences use a different task order.")
        result[key] = {}
        for adapter in ("inflora", "lora"):
            for arm in ("wm-" + adapter, "wm"):
                pair = f"{arm}/{adapter}"
                result[key][pair] = interval_row(panel, adapter, item["intervals"][pair], treatment=arm)
    return result


def comparison(data, out):
    import matplotlib.pyplot as plt

    rows = []
    for adapter in ("inflora", "lora"):
        for key, title in PANELS.items():
            rows.append((data["labels"][adapter], title, data["intervals"][key][f"wm-{adapter}/{adapter}"]))
    limit = 2 * max(1, ceil(max(abs(x) for _, _, row in rows for x in row[:3]) / 2))
    fig, ax = plt.subplots(figsize=(11.8, 6.65))
    fig.subplots_adjust(left=.24, right=.58, top=.785, bottom=.195)
    fig.text(.032, .927, "Final score change after adding working memory", weight="bold", fontsize=16)
    fig.text(.032, .883, "Joint training minus the same adapter alone   /   Matched vLLM eager   /   Percentage points",
             color=MUTED, fontsize=10)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-.6, 8.55)
    ax.set_yticks([])
    ticks = [i * limit / 4 for i in range(-4, 5)]
    ax.set_xticks(ticks, [f"{v:+g}" if v else "0" for v in ticks])
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.vlines(ticks, -.43, 8.35, color=GRID, lw=.7, zorder=0)
    ax.vlines(0, -.43, 8.35, color=MUTED, lw=1.0, zorder=1)
    ax.axhline(4, -.61, 2.14, lw=.8, color=GRID, clip_on=False)
    trans = ax.get_yaxis_transform()
    for x, label, ha in [(-.61, "Adapter", "left"), (-.385, "Setting", "left"),
                         (.5, "Final difference", "center"), (1.32, "Estimate  [95% interval]", "center"),
                         (1.87, "Immediate", "right"), (2.15, "Later", "right")]:
        ax.text(x, 9.02, label, weight="bold", color=INK, ha=ha, fontsize=9.5, transform=trans)
    for i, (name, title, (lo, hi, delta, instant, later)) in enumerate(rows):
        y = 8 - i - (i >= 4)
        color = "#007260" if delta >= 0 else "#b23a42"
        if i % 4 == 0:
            ax.text(-.61, y, name, color=INK, weight="bold", va="center", fontsize=10, transform=trans)
        ax.text(-.385, y, title, color=INK, va="center", fontsize=9.1, transform=trans)
        ax.hlines(y, lo, hi, color=color, lw=1.55, zorder=2)
        ax.vlines([lo, hi], y-.105, y+.105, color=color, lw=1.25, zorder=2)
        ax.scatter(delta, y, s=39, color=color, lw=0, zorder=3)
        ax.text(1.32, y, f"{delta:+.3f}  [{lo:+.3f}, {hi:+.3f}]", color=INK, fontsize=9.3,
                ha="center", va="center", transform=trans)
        for x, v in ((1.87, instant), (2.15, later)):
            ax.text(x, y, f"{v:+.3f}", color=MUTED, ha="right", va="center", fontsize=9.3, transform=trans)
    fig.text(.032, .089, "Final difference = immediate difference + later contribution.  "
             "Later is the BWT difference weighted by 7/8 on TRACE and 9/10 on CRG.", color=MUTED, fontsize=9)
    fig.text(.032, .052, "95% paired intervals resample prompt clusters within tasks (2,000 draws).  "
             "Checkpoints and decoded answers are fixed.  Training seed 11.", color=MUTED, fontsize=9)
    for ext in ("pdf", "png"):
        meta = {"Creator": "LoopLoRA", "CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(out / f"joint-effects.{ext}", dpi=200, metadata=meta)
    plt.close(fig)


def main(out):
    data = json.loads((out / "trajectories.json").read_bytes())
    validate(data)
    data["intervals"] = intervals(data, json.loads((out / "paired.json").read_bytes()))
    page = html(data)
    (out / "trajectories.html").write_text(page, encoding="utf8")
    figure(data, out)
    comparison(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=HERE / "report")
    main(parser.parse_args().report)
