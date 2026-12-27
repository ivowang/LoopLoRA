"""Camera-ready exposure and task-count panels. Missing pairs remain gaps."""
from argparse import ArgumentParser
from math import ceil, isfinite, nan
from statistics import fmean

from experiments.ouro_peft_scaling.figure import GRID_LINE, INK, MUTED, style
from experiments.ouro_peft_scaling.report import LABELS
from .protocol import GRID, LONG, TAGS, check, read_csv, settings
from .report import REPORT, TITLES, paired
from .extra.schedule import EXTRA
from .scope import TRACK

NAMES = {"mixed":"Mixed LoRA","inflora":"Sequential InfLoRA","plain":"Sequential LoRA"}
CURVES = [("mixed","#215EAD","s","-",9.2),("inflora","#B74818","o","--",6.4),
          ("plain","#007A66","^",(0,(2,2)),5.9)]


def load(tag):
    dest = REPORT/"tables"/tag
    _,_,overview,detail = paired(tag)
    if not overview:
        check(not any((dest/c).exists() for c in ("averages.csv","tasks.csv")),"Stale published tables")
        return {},{}
    t = len(settings(tag)[2])
    summary = read_csv(dest/"averages.csv")
    detailed = read_csv(dest/"tasks.csv")
    for rows,reference in ((summary,overview),(detailed,detail)):
        expected = [{k:"" if v is None else str(v) for k,v in r.items()} for r in reference]
        check(rows==expected,"Wrong suite, budget or stale scores. Rebuild report before rendering.")
    values = {(int(r["budget"]),int(r["k"])):r for r in summary}
    scores = {(int(r["budget"]),int(r["k"]),r["task"]):r for r in detailed}
    check(len(values)*t==len(scores)==len(detailed)==len(summary)*t,"Extra or missing rows")
    for (n,k),total in values.items():
        for mode in NAMES:
            if mode=="plain" and not total["seen_plain"]:
                check(not any(scores[n,k,t][mode] for t in settings(tag)[2]),"Partial plain LoRA")
                continue
            y = [float(scores[n,k,task][mode]) for task in settings(tag)[2]]
            check(all(0<=v<=100 for v in y) and fmean(y[:k])==float(total["seen_"+mode]) and
                  fmean(y)==float(total["all_"+mode]), "Mismatched figure data")
    return values,scores


def axis(ax,x,ticks,xlabel,ylabel):
    ax.set_ylim(-3,103)
    ax.set_xticks(x,ticks)
    ax.set_yticks(range(0,101,20))
    ax.tick_params(length=0,pad=7,labelsize=10,colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID_LINE,linewidth=.8)
    ax.grid(axis="x",color="#ECF1F6",linewidth=.7)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_xlabel(xlabel,labelpad=10,color=INK,fontsize=11)
    ax.set_ylabel(ylabel,labelpad=9,color=INK,fontsize=11)


def note(fig,text,small=False):
    mark = fig.text(.5,.022,text,ha="center",color=MUTED,fontsize=8.4 if small else 9.4)
    fig.canvas.draw()
    box = mark.get_window_extent().transformed(fig.transFigure.inverted())
    check(.01<box.x0 and box.x1<.99 and box.y0>0,"Clipped note")


def exposures(tag,values,scores,modes):
    from matplotlib import pyplot as plt
    model,bench,tasks,depth = settings(tag)
    total = len(tasks)
    single = len(modes)==1
    epoch = 7047 if bench=="trace" else 16000
    labels = tasks if bench=="trace" else LABELS
    fig = plt.figure(figsize=(8.9,7.3) if single else (14.8,7),facecolor="white")
    for col,mode in enumerate(modes):
        ax = fig.add_axes([.10,.33,.86,.525] if single else [.058+.495*col,.27,.42,.585])
        ax.set_xscale("log",base=2)
        ax.set_xlim(GRID[0]/1.22,GRID[-1]*1.22)
        axis(ax,GRID,[f"{n//1000}k" for n in GRID],"Training examples seen",
             "Dev task score (%)" if bench=="trace" else "Dev pass@1 (%)")
        ax.text(0,1.15,NAMES[mode],color=INK,weight="bold",fontsize=16,transform=ax.transAxes)
        sub = "Checkpoints from one training run" if mode=="mixed" else "Final models from independent runs"
        ax.text(0,1.07,sub,color=MUTED,fontsize=11,transform=ax.transAxes)
        ax.axvline(epoch,color="#889BA8",lw=1.2,ls=(0,(2.5,3.5)),zorder=1)
        handles = []
        for i,task in enumerate(tasks):
            y = [float(scores[n,total,task][mode]) if (n,total) in values and
                 scores[n,total,task][mode] not in (None,"") else nan for n in GRID]
            line, = ax.plot(GRID,y,label=labels[i],**style(i))
            line.set_gid(mode+"-"+task)
            handles.append(line)
    columns = 2 if single else total//2
    order = [i for c in range(columns) for i in range(c,total,columns)]
    fig.legend(handles=[handles[i] for i in order],loc="center",bbox_to_anchor=(.51,.14 if single else .10),
               ncols=columns,frameon=False,handlelength=2.35,columnspacing=2.5,fontsize=10.5,labelspacing=.55)
    npoints = sum((n,total) in values and all(values[n,total].get("seen_"+mode) not in (None,"")
                  for mode in modes) for n in GRID)
    note(fig,f"{TITLES[model]}   ·   {bench.upper()}   ·   d = {depth}   ·   "
             f"One pass at {epoch:,} examples (dotted)   ·   {npoints}/9 paired budgets",single)
    return fig


def means(values):
    """Ouro CRG. Only serial methods have an observation at each task boundary."""
    from matplotlib import pyplot as plt
    model,bench,tasks,depth = settings(TRACK)
    rows = [values.get((n,len(tasks)),{}) for n in GRID]
    fig = plt.figure(figsize=(14.4,6.2),facecolor="white")
    maximum = 0.
    for col,(phase,title,subtitle) in enumerate([
            ("immediate","At task completion","Each task scored just after learning it"),
            ("final","At the end of training","All tasks scored at the same checkpoint")]):
        ax = fig.add_axes([.06+col*.5,.254,.416,.596])
        ax.set_xscale("log",base=2)
        ax.set_xlim(GRID[0]/1.22,GRID[-1]*1.22)
        axis(ax,GRID,[f"{n//1000}k" for n in GRID],"Full training budget (examples)","Mean dev pass@1 (%)")
        ax.text(0,1.15,title,color=INK,weight="bold",fontsize=16,transform=ax.transAxes)
        ax.text(0,1.065,subtitle,color=MUTED,fontsize=10.8,transform=ax.transAxes)
        for mode,c,m,ls,size in CURVES:
            if mode=="mixed" and phase=="immediate":
                continue
            key = "all_mixed" if mode=="mixed" else f"all_{mode}_{phase}"
            y = [float(v[key]) if v.get(key) not in (None,"") else nan for v in rows]
            maximum = max(maximum,max((v for v in y if isfinite(v)),default=0))
            line, = ax.plot(GRID,y,label=NAMES[mode],color=c,linewidth=2.2,ls=ls,marker=m,
                            markersize=size,markeredgecolor="white",markeredgewidth=.7)
            line.set_gid(mode+"-"+phase)
    top = 10*max(1,ceil(maximum/10))
    for panel in fig.axes:
        panel.set_yticks(range(0,top+1,10))
        panel.set_ylim(-1.5,top+1.5)
    fig.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.101),
               ncols=3,columnspacing=3,handlelength=3,frameon=False,fontsize=11)
    note(fig,f"{TITLES[model]}   ·   {bench.upper()}   ·   d = {depth}   ·   "
             "Ten tasks, equally weighted. Mixed LoRA has no task boundaries.")
    return fig


def prefixes(tag,values,budgets=LONG):
    from matplotlib import pyplot as plt
    model,bench,tasks,depth = settings(tag)
    x = list(range(1,len(tasks)+1))
    count_panels = len(budgets)
    present = any(r.get("seen_plain") not in (None,"") for (n,k),r in values.items() if n in budgets)
    styles = CURVES if present else CURVES[:2]
    # Keep three panels readable when the PNG is scaled to a page width.
    width = 5.6 if count_panels==3 else 7.2
    fig = plt.figure(figsize=(width*count_panels,6.2),facecolor="white")
    inset = .86/width
    for col,n in enumerate(budgets):
        ax = fig.add_axes([(inset+col)/count_panels,.254,(1-inset-.054)/count_panels,.596])
        ax.set_xlim(.72,len(tasks)+.28)
        axis(ax,x,x,"Number of tasks trained","Mean on seen tasks (%)")
        ax.text(0,1.15,f"{n//1000}k full sequence",color=INK,weight="bold",fontsize=16,transform=ax.transAxes)
        ax.text(0,1.065,"Matched task sets and training examples",
                color=MUTED,fontsize=10.8,transform=ax.transAxes)
        # The square remains visible behind the circle even at exactly equal scores.
        for mode,c,m,ls,size in styles:
            y = [float(values[n,k]["seen_"+mode]) if (n,k) in values and
                 values[n,k].get("seen_"+mode) not in (None,"") else nan for k in x]
            line, = ax.plot(x,y,label=NAMES[mode],color=c,linewidth=2.2,ls=ls,marker=m,markersize=size,
                            markeredgecolor="white",markeredgewidth=.7)
            line.set_gid(mode+"-"+str(n))
    fig.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.101),
               ncols=len(styles),columnspacing=3,handlelength=3,frameon=False,fontsize=11)
    note(fig,f"{TITLES[model]}   ·   {bench.upper()}   ·   d = {depth}   ·   "
             "Each point averages the first k tasks. Single-task LoRA at k = 1.")
    return fig


def save(fig,dest):
    from matplotlib import pyplot as plt
    for ext in ("png","pdf","svg"):
        params = {"CreationDate":None,"ModDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
        f = dest.with_suffix("."+ext)
        fig.savefig(f,dpi=206,metadata=params)
        if ext=="svg":
            f.write_text("".join(line.rstrip()+"\n" for line in f.read_text().splitlines()))
    plt.close(fig)


def render(tag):
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.hashsalt":"InfLoRA-101"})
    suite = REPORT/"figures"/tag
    suite.mkdir(parents=True,exist_ok=True)
    values,scores = load(tag)
    if sum(k==len(settings(tag)[2]) for n,k in values)>=2:
        for modes,name in [(("mixed","inflora"),"exposure"),(("mixed",),"mixed"),(("inflora",),"inflora")]:
            save(exposures(tag,values,scores,modes),suite/name)
    if tag!=TRACK:
        return
    if sum(k==len(settings(tag)[2]) and bool(r["all_plain"]) for (n,k),r in values.items())>=2:
        save(means(values),suite/"means")
        save(exposures(tag,values,scores,("plain",)),suite/"plain")
    if sum(n in LONG for n,k in values)>=2:
        save(prefixes(tag,values),suite/"prefix")
    if sum(n in EXTRA for n,k in values)>=2 and any(
            n in EXTRA and k<len(settings(tag)[2]) for n,k in values):
        save(prefixes(tag,values,EXTRA),suite/"prefix-extra")


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    render(cli.parse_args().tag)
