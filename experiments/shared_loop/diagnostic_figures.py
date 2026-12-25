"""Paired test-score diagnostics and dev-only reliance on learned branches."""
import argparse
from math import ceil, floor, isfinite

from .figures import ROOT, read_csv, equal, plotting, INK, MUTED, OLD, NEW
from .paper_figures import CONTRASTS, NAMES, _axes, _header, _write, extent
from .result_view import pairs

SETTINGS = (("ouro", "trace"), ("inkling", "trace"), ("ouro", "crg"), ("inkling", "crg"))
ARMS = ("lag", "lag-lora", "lag-sd-lora", "lag-inflora")
REMOVALS = ("no_previous", "no_shared", "no_host")
RULES = ("strict", "trimmed", "strict_minus_trimmed")
EFFECTS = ("lag/lora", "lag-lora/lora", "lag-inflora/inflora", "protect-sd-lora/sd-lora",
           "lag-sd-lora/sd-lora", "lag-sd-lora/protect-sd-lora")


def interval(row, field):
    v, lo, hi = [float(row[k]) for k in (field, "lower", "upper")]
    if not all(map(isfinite, (v, lo, hi))) or lo > hi:
        raise ValueError("Invalid paired score interval.")
    return v, lo, hi


def removals(rows):
    cols = ("model", "bench", "arm", "removal")
    grid = {tuple(r[k] for k in cols): interval(r, "loss") for r in rows}
    expected = {(m,b,a,k) for m,b in SETTINGS for a in ARMS for k in REMOVALS
                if a != "lag" or k == "no_previous"}
    if len(rows) != len(expected) or set(grid) != expected:
        raise ValueError("Missing or duplicate dev intervention.")
    references = {}
    for r in rows:
        tag = tuple(r[k] for k in cols[:-1])
        n = 8 if r["bench"] == "trace" else 10
        equal(r["full"], references.setdefault(tag, r["full"]))
        equal(r["loss"], float(r["full"]) - float(r["removed"]))
        equal(r["loss"], ((n-1)*float(r["old"]) + float(r["last"]))/n)
    return grid


def whitespace(rows):
    keys = ("model", "method", "control", "metric", "rule")
    grid = {tuple(r[k] for k in keys): interval(r, "delta") for r in rows}
    if len(rows) != len(grid) or len(grid) != 1218:
        raise ValueError("Incomplete format analysis.")
    for m in ("ouro", "inkling"):
        for a, b in pairs():
            for metric in ("F", "I", "L", "oldI", "oldF", "last", "boundary"):
                raw, stripped, change = [grid[m,a,b,metric,k][0] for k in RULES]
                equal(raw - stripped, change)
    return grid


def mark(ax, y, values, color, shape="o"):
    v, lo, hi = values
    ax.plot([lo, hi], [y, y], color=color, lw=1.6)
    ax.plot([lo, hi], [y, y], "|", color=color, ms=5)
    ax.scatter([v], [y], marker=shape, color=color, s=22, zorder=3)


def decimal(v):
    return f"{v:+.2f}" if round(v, 2) else f"{v:+.3f}"


def trace(plt):
    from matplotlib.lines import Line2D
    data = whitespace(read_csv("whitespace-pairs.csv"))
    fig = plt.figure(figsize=(13.55, 8.8))
    _header(fig, "TRACE score differences with and without boundary whitespace",
            "Same generated answers.    Four exact-match tasks rescored.    Paired differences in percentage points, first method minus second.")
    legend = [Line2D([], [], marker=shape, color=color, lw=1.4, label=label, markersize=5)
              for shape,color,label in (("o",OLD,"Official score"),("s",NEW,"Trim both strings"))]
    fig.legend(handles=legend, loc="upper left", ncol=2, bbox_to_anchor=(.019,.907), frameon=False)
    rows = [0,1,2,3.35,4.35,5.35]
    for j, model in enumerate(("ouro", "inkling")):
        y = .518 - j * .396
        fig.text(.028,y+.288,model.title(),size=12,weight="bold")
        for i, (key,title) in enumerate((("F","Final score   ·   ΔF"), ("L","Net forgetting   ·   ΔL"))):
            left = .234 + .386*i
            bounds = extent([v for (m,a,b,k,s),vs in data.items()
                             if k == key and s in RULES[:2] and a+"/"+b in EFFECTS for v in vs], 0)
            ax = fig.add_axes([left,y,.24,.272])
            ticks = range(10*ceil(bounds[0]/10), 10*floor(bounds[1]/10)+1, 10)
            _axes(ax, rows, bounds, ticks=ticks, labels=[CONTRASTS[e] for e in EFFECTS] if i==0 else None)
            ax.axvline(0, color=MUTED, lw=.85)
            if not j:
                fig.text(left,.818,title,size=11.5,weight="bold")
                fig.text(left+.302,.818,"Strict",ha="right",color=OLD,size=9.6,weight="bold")
                fig.text(left+.364,.818,"Trim",ha="right",color=NEW,size=9.6,weight="bold")
            for row, contrast in zip(rows, EFFECTS, strict=True):
                a,b = contrast.split("/")
                for rule, dy, color, shape, x in (("strict",-.161,OLD,"o",.302), ("trimmed",.161,NEW,"s",.364)):
                    vals = data[model,a,b,key,rule]
                    mark(ax,row+dy,vals,color,shape)
                    ax.text(x/.24,row,decimal(vals[0]),va="center",ha="right",size=9.6,color=color,
                            transform=ax.get_yaxis_transform())
    fig.text(.028,.044,"Higher ΔF and lower ΔL favor the first method.    Protected SD adds only the history penalty.    "
             "Bars are pointwise 95% prompt-cluster intervals.",size=9.7,color=MUTED)
    fig.text(.028,.018,"Seed 11    ·    One task order    ·    2,000 paired resamples per setting    ·    Intervals exclude training variation.",size=9.5,color=MUTED)
    _write(plt,fig,ROOT,"trace-whitespace")


def endpoints(plt):
    data = removals(read_csv("rollback-endpoints.csv"))
    fig = plt.figure(figsize=(13.2, 11))
    _header(fig, "How much does the final checkpoint rely on each branch?",
            "Full score minus score after removal, in percentage points.    A positive value means that removing the branch lowered the score.")
    rows = list(range(4))
    labels = ("Previous pass only", "Entire Lag adapter", "Original adapter")
    for j,(m,b) in enumerate(SETTINGS):
        y = .701-j*.201
        fig.text(.029,y+.135,m.title()+"    /    "+b.upper(),weight="bold",size=11.6)
        for i,(key,title) in enumerate(zip(REMOVALS,labels,strict=True)):
            domain = extent([v for (_,_,_,k),vs in data.items() if k==key for v in vs],0)
            x = .18 + .269*i
            ax = fig.add_axes([x,y,.199,.125])
            _axes(ax,rows,domain,labels=[NAMES[a] for a in ARMS] if i==0 else None)
            ax.axvline(0,color=MUTED,lw=.85)
            if not j:
                fig.text(x,.873,title,weight="bold",size=11.3)
            for row,a in enumerate(ARMS):
                values = data.get((m,b,a,key))
                if values is not None:
                    mark(ax,row,values,OLD if not i else INK)
                ax.text(1.243,row,decimal(values[0]) if values else "—",ha="right",va="center",size=9.6,
                        color=OLD if not i else INK,transform=ax.get_yaxis_transform())
    fig.text(.029,.04,"Frozen weights.    Development tuning split only.    95% paired prompt intervals, 2,000 resamples.    "
             "Dashes indicate untested removals.",color=MUTED,size=9.6)
    fig.text(.029,.017,"Disabling a branch is an inference intervention.    The entire Lag adapter includes the previous-pass read.    "
             "Columns are separate interventions.",color=MUTED,size=9.6)
    _write(plt,fig,ROOT,"rollback-dependence")


OUTCOMES = {"correct": ("Correct", "#127667"), "copy_error": ("Wrong, equals input", NEW),
            "other_error": ("Other valid error", "#d4dfe5"), "invalid": ("Invalid", "#735287")}


def trajectory(rows, model, task, start):
    result, totals = [], set()
    for method in ("lag-inflora", "inflora"):
        seq = sorted((row for row in rows if (row["model"], row["task"], row["cohort"], row["method"])
                      == (model, task, "common", method)), key=lambda row: int(row["stage"]))
        if [int(row["stage"]) for row in seq] != list(range(start, 11)):
            raise ValueError("Incomplete matrix trajectory.")
        for r in seq:
            totals.add(int(r["n"]))
            if (min(int(r[k]) for k in OUTCOMES) < 0 or sum(int(r[k]) for k in OUTCOMES) != int(r["n"])
                    or int(r["n"]) <= 0):
                raise ValueError("Error categories do not reconstruct the selected cohort.")
            equal(100*int(r["correct"])/int(r["n"]), r["pass_pct"])
        equal(seq[0]["pass_pct"], 100)
        result.append(seq)
    if len(totals) != 1:
        raise ValueError("Both methods must use the same fixed set.")
    return result


def matrices(plt):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows = read_csv("matrix-errors.csv")
    fig = plt.figure(figsize=(12.7, 8.4))
    _header(fig, "Retention of jointly solved CRG matrix problems",
            "Each panel follows the same questions both methods solved at acquisition.    "
            "Bars show Lag + InfLoRA.    The line tracks InfLoRA alone.")
    handles = [Patch(facecolor=c, label=name) for name, c in OUTCOMES.values()]
    handles.append(Line2D([], [], marker="o", markersize=5, color=INK, label="InfLoRA correct"))
    fig.legend(handles=handles, ncol=5, loc="center", bbox_to_anchor=(.505, .88), fontsize=10,
               frameon=False, columnspacing=2.7, handlelength=1.3)
    for i, model in enumerate(("ouro", "inkling")):
        for task, start, left, width in (("binary_matrix", 3, .071, .555), ("rotate_matrix", 8, .705, .25)):
            lag, ref = trajectory(rows, model, task, start)
            n = int(lag[0]["n"])
            y = .55 - i*.367
            ax = fig.add_axes([left, y, width, .24])
            fig.text(left, y+.26, f"{model.title()}    /    {task}      (n = {n})", weight="bold", size=11.6)
            xs = list(range(start, 11))
            ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
            ax.set_xticks(xs)
            ax.set_xlim(start-.54, 10.54)
            ax.set_ylim(0, 105)
            ax.tick_params(length=0, pad=4)
            ax.grid(axis="y", color="#e3ebed", linewidth=.7)
            ax.set_axisbelow(True)
            for stage, row in zip(xs, lag, strict=True):
                bottom = 0
                for key, (_, color) in OUTCOMES.items():
                    count = int(row[key])
                    pct = count * 100 / n
                    ax.bar(stage, pct, bottom=bottom, width=.79 if start == 3 else .66, color=color)
                    if pct >= 12.5:
                        ax.text(stage, bottom+pct/2, str(count), ha="center", va="center", size=9.8,
                                color=INK if key=="other_error" else "white", weight="bold")
                    bottom += pct
            ax.plot(xs, [float(r["pass_pct"]) for r in ref], marker="o", markersize=4, color=INK, lw=1.4)
            if start == 3:
                fig.text(left, y-.052, "After training stage", color=MUTED, size=9.3)
            fig.text(left+width, y-.052,
                     f"Final     Lag + InfLoRA  {lag[-1]['correct']}     InfLoRA  {ref[-1]['correct']}",
                     ha="right", color=INK, size=9.5, weight="medium")
    fig.text(.03, .064, "Bar labels are question counts in segments of at least 12.5%.    "
             "Wrong, equals input counts parsed matrices that match the input but fail the task.",
             color=MUTED, size=9.3)
    fig.text(.03, .032, "Stage 3 trains binary_matrix, stage 8 rotate_matrix, stage 9 string_manipulation and stage 10 ab.    "
             "One seed and one order.    Post-hoc test breakdown.", color=MUTED, size=9.3)
    _write(plt, fig, ROOT, "matrix-retention")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    functions = {"trace": trace, "endpoints": endpoints, "matrices": matrices}
    cli.add_argument("plot", choices=functions)
    functions[cli.parse_args().plot](plotting())
