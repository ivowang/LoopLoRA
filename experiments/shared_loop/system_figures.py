"""Read only published CSVs to illustrate queue assignment and measured vLLM behavior."""
import argparse
from collections import defaultdict
from math import ceil, fsum, isfinite

from .figures import ROOT, read_csv, equal, plotting, INK, MUTED, OLD, NEW, GRID, PLUS, MINUS
from .paper_figures import _axes, _header, _write

PHASES = {"train": ("Training", "#24668a"), "audit": ("Dev audit", "#bd570f"),
          "evaluate": ("New evaluations", "#168375"), "control": ("Baseline reevaluation", "#765c94")}
WINDOWS = {"inkling_crg1": "Inkling   /   CRG", "inkling_trace1": "Inkling   /   TRACE   1",
           "inkling_trace2": "Inkling   /   TRACE   2", "ouro_crg1": "Ouro   /   CRG",
           "ouro_trace1": "Ouro   /   TRACE"}


def ledger(rows, span):
    prior = [0]*4
    total = 0
    for record in sorted(rows, key=lambda r: int(r["start"])):
        card, a, b, sec = (int(record[k]) for k in ("gpu", "start", "end", "seconds"))
        if (card not in range(4) or record["kind"] not in PHASES or sec != b-a
                or not prior[card] <= a < b <= int(span["elapsed"])):
            raise ValueError("Invalid queue timeline.")
        prior[card] = b
        total += sec
    equal(total, span["assigned"])
    equal(4*int(span["elapsed"]), span["total"])
    rate = 100 * total / int(span["total"])
    equal(rate, span["assigned_pct"])
    return rate


def sample_stats(values):
    cards = defaultdict(list)
    for r in values:
        cards[int(r["gpu"])].append(r)
    if set(cards) != set(range(4)) or any(int(r["n"]) <= 0 for r in values):
        raise ValueError("Missing device samples.")
    def mean(rows, key):
        return fsum(int(r["n"])*float(r[key]) for r in rows) / sum(int(r["n"]) for r in rows)
    return dict(gpu=mean(values, "util_pct"), cpu=mean(values, "cpu_pct")/100,
                watts=mean(values, "power_w"), switch=len(values) > 4,
                per_card=[mean(cards[i], "util_pct") for i in range(4)])


def utilization(plt):
    from matplotlib.patches import Patch
    jobs = read_csv("queue-jobs.csv")
    total, = (r for r in read_csv("queue-times.csv") if r["phase"] == "all")
    rate = ledger(jobs, total)
    hours = int(total["elapsed"])/3600
    samples = read_csv("timing-nvml.csv")
    if set(r["window"] for r in samples) != set(WINDOWS):
        raise ValueError("Unexpected NVML observation windows.")
    fig = plt.figure(figsize=(13.1, 8.6))
    _header(fig, "GPU assignment and actual device activity",
            "Four A800 GPUs    ·    Complete training and evaluation run above, five sampled evaluation windows below")
    fig.text(.029, .852, "A     Queue assignment", weight="bold", size=12)
    fig.text(.967, .852, f"{rate:.2f}% of {4*hours:.2f} GPU-hours assigned", ha="right", size=11, weight="bold")
    ax = fig.add_axes([.102, .621, .848, .181])
    ax.set_yticks(range(4), [f"GPU {i}" for i in range(4)])
    ax.set_xlim(0, hours)
    ax.set_ylim(3.6, -.6)
    ax.set_xticks([*range(0, 22, 3), hours], [*map(str, range(0, 22, 3)), f"{hours:.1f} h"])
    ax.tick_params(length=0, labelsize=10, pad=6)
    for gpu in range(4):
        ax.barh(gpu, hours, height=.66, color="#e8eef2")
    for r in jobs:
        ax.barh(int(r["gpu"]), int(r["seconds"])/3600, left=int(r["start"])/3600,
                height=.66, color=PHASES[r["kind"]][1], linewidth=0)
    ax.grid(axis="x", color="white", lw=.8, alpha=.8)
    legend = [Patch(facecolor=color, label=label) for label, color in
              [*PHASES.values(), ("Unassigned", "#e8eef2")]]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.527, .54), frameon=False,
               fontsize=9.9, ncol=5, handlelength=1.1)
    fig.text(.029, .448, "B     GPU utilization during evaluation", weight="bold", size=12)
    fig.text(.967, .448, "Bar = four-GPU mean     ·     Circles = individual device means",
             color=MUTED, ha="right", size=10)
    ax = fig.add_axes([.222, .156, .448, .228])
    ys = list(range(len(WINDOWS)))
    data = [sample_stats([r for r in samples if r["window"] == key]) for key in WINDOWS]
    names = [name + ("   *" if row["switch"] else "") for name, row in zip(WINDOWS.values(), data, strict=True)]
    _axes(ax, ys, (0, 100), [0, 20, 40, 60, 80, 100], names)
    ax.set_xticklabels([str(i)+"%" for i in range(0, 101, 20)])
    cols = [.73, .838, .945]
    for pos, title in zip(cols, ["GPU busy", "Power", "CPU cores"], strict=True):
        fig.text(pos, .401, title, color=MUTED, weight="bold", ha="right", size=9.4)
    for y, row in enumerate(data):
        color = OLD if y < 3 else NEW
        ax.barh(y, row["gpu"], height=.47, color=color, alpha=.82)
        for j, x in enumerate(row["per_card"]):
            ax.plot(x, y+(j-1.5)*.082, marker="o", mfc="white", mec=INK, ms=4.6, mew=.85)
        for x, value in zip(cols, [f"{row['gpu']:.2f}%", f"{row['watts']:.1f} W", f"{row['cpu']:.2f}"], strict=True):
            ax.text((x-.222)/.448, y, value, ha="right", va="center", size=10.6,
                    transform=ax.get_yaxis_transform(), weight="bold" if x == cols[0] else "normal")
    fig.text(.029, .069, "Each window spans 270 seconds at 4 Hz.   *   A process changed during sampling.    "
             "NVML reports kernel activity, not percent of peak FLOPs.", color=MUTED, size=9.2)
    fig.text(.029, .039, "Assignment covers all phases, including initialization.   CPU cores are process CPU time per wall second.   "
             "Sampled windows are not phase averages.", color=MUTED, size=9.2)
    _write(plt, fig, ROOT, "gpu-utilization")


def workloads():
    for model in ("inkling", "ouro"):
        modes = ("original", "task", "pool") if model == "inkling" else ("original", "pool")
        for bench in ("crg", "trace"):
            for arm in ("lag-sd-lora", "protect-sd-lora"):
                for mode in modes:
                    yield model, bench, arm, mode


def matched(speed, scored):
    def indexed(rows, expected):
        lookup = {tuple(r[k] for k in ("model", "bench", "arm", "mode")): r for r in rows}
        if set(lookup) != set(expected) or len(lookup) != len(rows):
            raise ValueError("Missing or duplicate scheduling measurement.")
        return lookup

    stats = indexed(speed, workloads())
    changed = [key for key in workloads() if key[-1] != "original"]
    scores = indexed([r for r in scored if r["comparison"] == "original"], changed)
    rows = []
    for key in changed:
        a, b, outcome = stats[(*key[:3], "original")], stats[key], scores[key]
        if (not int(a["requests"]) == int(b["requests"]) == int(outcome["pairs"]) > 0
                or not all(0 < float(run["seconds"]) < float("inf") for run in (a, b))):
            raise ValueError("Mismatched timing windows.")
        equal(a["speedup"], 1.)
        equal(float(a["seconds"]) / float(b["seconds"]), b["speedup"])
        equal(b["text_change_pct"], outcome["text_pct"])
        text, score, delta = (float(outcome[c]) for c in ("text_pct", "score_pct", "score_delta"))
        pairs = {k: (float(a[k]), float(b[k])) for k in ("requests_per_step", "gpu_pct")}
        if (not 0 <= score <= text <= 100 or not isfinite(delta) or abs(delta) > 100
                or not all(0 < n <= 128 for n in pairs["requests_per_step"])
                or not all(0 <= pct <= 100 for pct in pairs["gpu_pct"])):
            raise ValueError("Invalid score, activity or batch measurement.")
        rows.append(dict(key=key, speedup=float(b["speedup"]), text_pct=text,
                         score_pct=score, score_delta=delta, **pairs))
    return rows


def queues(plt):
    rows = matched(read_csv("throughput.csv"), read_csv("scheduling-scores.csv"))
    fig = plt.figure(figsize=(14.6, 8.9))
    _header(fig, "vLLM scheduling on the same development prompts",
            "Each row compares one scheduler with its original queue on the same GPU and checkpoint.    "
            "Arrows show original → alternative.")
    labels = {"lag-sd-lora": "Lag + SD", "protect-sd-lora": "Protected SD",
              "task": "Per task", "pool": "Pooled"}
    cols = (.029, .157, .25, .397, .709, .797, .88, .966)
    for i, (x, label) in enumerate(zip(cols, ("Model / suite", "Adapter", "Queue", "Requests / step",
                                                "GPU busy", "Text Δ", "Score Δ", "Mean Δ"), strict=True)):
        fig.text(x, .845, label, ha="left" if i < 3 else "right", color=MUTED,
                 weight="bold", size=9.8)
    fig.text(.506, .845, "Speedup", ha="center", weight="bold", size=9.8, color=MUTED)
    ax = fig.add_axes([.418, .183, .176, .64])
    group = list(dict.fromkeys(row["key"][:2] for row in rows))
    ys = [i + .51 * group.index(row["key"][:2]) for i, row in enumerate(rows)]
    upper = max(1.5, ceil(max(r["speedup"] for r in rows)*2.55)/2)
    _axes(ax, ys, (0, upper))
    ax.axvline(1, lw=1.2, color=INK, ls=(0, (3, 2)), zorder=1)
    for y, row in zip(ys, rows, strict=True):
        m, b, arm, mode = row["key"]
        color = OLD if mode == "task" else NEW
        speedup = row["speedup"]
        ax.barh(y, speedup, color=color, height=.40)
        ax.text(speedup+.025*upper, y, f"{speedup:.2f}×", va="center", color=INK, weight="bold")
        first = arm == "lag-sd-lora" and (m == "ouro" or mode == "task")
        if first:
            ax.plot([(.029-.418)/.176, (.966-.418)/.176], [y-.56]*2, lw=.8, color=GRID,
                    transform=ax.get_yaxis_transform(), clip_on=False)
        batch, gpu = row["requests_per_step"], row["gpu_pct"]
        values = [f"{m.title()} / {b.upper()}" if first else "", labels[arm], labels[mode],
                  f"{batch[0]:.1f} → {batch[1]:.1f}", f"{gpu[0]:.1f} → {gpu[1]:.1f}%",
                  f"{row['text_pct']:.2f}%", f"{row['score_pct']:.2f}%", f"{row['score_delta']:+.3f}"]
        for i, (x, label) in enumerate(zip(cols, values, strict=True)):
            c = color if i == 2 else INK
            if i == 7 and abs(row["score_delta"]) >= .0005:
                c = PLUS if row["score_delta"] > 0 else MINUS
            ax.text((x-.418)/.176, y, label, ha="left" if i < 3 else "right", va="center",
                    transform=ax.get_yaxis_transform(), color=c, weight="bold" if i == 0 else "normal")
    fig.text(.029, .093, "Speedup = original time / new time over two passes.   Each pass uses four copies "
             "of each prompt.   GPU busy is NVML activity.   The dashed line marks 1×.", color=MUTED, size=9.5)
    fig.text(.029, .055, "Text Δ and Score Δ give the share of request pairs with any difference.   "
             "Mean Δ is the signed, task-balanced score change in points.   No test scores are replaced.",
             color=MUTED, size=9.5)
    _write(plt, fig, ROOT, "queue-comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queues", action="store_true", help="Compare measured queue alternatives.")
    (queues if parser.parse_args().queues else utilization)(plotting())
