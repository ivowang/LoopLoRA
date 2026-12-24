"""Build figures from the released tables. No weights, prompts or predictions are accessed."""
import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "report"
MODEL = {"ouro":"Ouro","inkling":"Inkling"}
SIZES = {"trace":8,"crg":10}
INK, MUTED, GRID = "#122d3e", "#526776", "#dbe5e8"
OLD, NEW, PLUS, MINUS = "#146786", "#bf581f", "#0a7964", "#aa3349"


def read_csv(file):
    with (ROOT/file).open(encoding="utf8") as src:
        return list(csv.DictReader(src))


def equal(a,b):
    if not isclose(float(a), float(b), rel_tol=0., abs_tol=1.e-8):
        raise ValueError(f"Plot does not reproduce the estimated contrast {a} vs {b}.")


def sd_figure_data(data, intervals):
    panels = {}
    if len(data) != 64 or len(intervals) != 48:
        raise ValueError("Missing SD-LoRA intervention.")
    for bench,count in SIZES.items():
        for model in MODEL:
            def part(row):
                return (row["model"],row["benchmark"]) == (model,bench)
            for subset in ("old","new"):
                items = sorted((r for r in data if part(r) and r["subset"] == subset),key=lambda r:int(r["stage"]))
                if [int(r["stage"]) for r in items] != list(range(2,count+1)):
                    raise ValueError("Incomplete sequence.")
                for r in items:
                    a,b,c,d = [float(r[k]) for k in ("restored_off","current_off","restored_on","current_on")]
                    equal(r["net"],d-a)
                    equal(r["old"],(b-a+d-c)/2)
                    equal(r["new"],(c-a+d-b)/2)
                for name in ("net","old","new","restore","disable","interaction"):
                    match, = [t for t in intervals if part(t) and t["subset"]==subset and t["effect"]==name]
                    equal(fmean(float(r[name]) for r in items),match["point"])
                if subset == "old":
                    panels[model,bench] = items
                elif [e["task"] for e in panels[model,bench]] != [e["task"] for e in items]:
                    raise ValueError("Unpaired transition.")
    return panels


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9.8,
                         "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                         "axes.spines.bottom":False,"axes.labelcolor":MUTED,"text.color":INK,
                         "xtick.color":MUTED,"ytick.color":INK,"figure.facecolor":"white",
                         "axes.titleweight":"bold","axes.titlecolor":INK})
    return plt


def save(fig, stem):
    for suffix in ("pdf","png"):
        fig.savefig(ROOT/f"{stem}.{suffix}",dpi=185,metadata={"CreationDate":None} if suffix=="pdf" else None)
    fig.clear()


def sd_transitions():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    panels = sd_figure_data(read_csv("sd-transitions.csv"),read_csv("sd-contrasts.csv"))
    plt = plotting()
    fig, axes = plt.subplots(2,2,figsize=(13.5,9),gridspec_kw={"height_ratios":[8,10]})
    fig.subplots_adjust(left=.161,right=.951,top=.818,bottom=.101,wspace=.57,hspace=.36)
    fig.text(.035,.947,"SD-LoRA    /    Old-task score changes at each transition",fontsize=18,weight="bold")
    fig.text(.035,.908,"Development prompts    ·    Contributions averaged over both orders of changing the two factors    ·    Percentage points",
             color=MUTED,fontsize=10.7)
    fig.legend(handles=[Patch(color=OLD,label="Rescaling previous directions"),
                        Patch(color=NEW,label="Adding the new direction"),
                        Line2D([],[],marker="D",ls="none",color=INK,ms=5,label="Total change")],
               ncol=3,loc="upper left",bbox_to_anchor=(.028,.897),frameon=False,fontsize=10.5)
    for n,((model,bench),items) in enumerate(panels.items()):
        ax = axes.flat[n]
        ax.set_title(f"{'ABCD'[n]}     {MODEL[model]}   /   {bench.upper()}",loc="left",fontsize=12.2,pad=8)
        ax.set_xlim(-42,15)
        ax.set_ylim(len(items)+.56,-.59)
        ax.set_xticks([-40,-30,-20,-10,0,10])
        ax.tick_params(axis="both",length=0,pad=5,labelsize=9.2)
        ax.set_yticks(range(len(items)+1),[f'{r["stage"]}   '+r["task"].replace("_"," ") for r in items]+["Mean"])
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x",lw=.65,color=GRID)
        ax.axhspan(len(items)-.49,len(items)+.49,color="#eff5f6",zorder=-3)
        ax.axvline(0,color="#869da7",lw=.9)
        ax.text(1.075,1.029,"Total",transform=ax.transAxes,ha="right",size=9.3,color=MUTED)
        mean = {k:fmean(float(r[k]) for r in items) for k in ("old","new","net")}
        for j,r in enumerate([*items,mean]):
            a,b,total = (float(r[k]) for k in ("old","new","net"))
            ax.barh(j-.139,a,.239,color=OLD)
            ax.barh(j+.139,b,.239,color=NEW)
            ax.plot(total,j,marker="D",ms=5.4,mec="white",mew=.85,color=INK,zorder=4)
            ax.text(1.075,j,f"{total:+.1f}" if abs(total)>.049 else "0.0",
                    weight="bold" if j==len(items) else "normal",size=9,ha="right",va="center",
                    transform=ax.get_yaxis_transform())
    fig.text(.035,.033,"Each row names the newly trained task. The two signed bars sum to the change on previously learned tasks. "
             "The mean weights transitions equally.",fontsize=9.6,color=MUTED)
    save(fig,"sd-effects")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd",action="store_true")
    args = parser.parse_args()
    sd_transitions()
