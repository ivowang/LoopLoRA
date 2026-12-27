"""Camera-ready exposure and task-count panels. Missing pairs remain gaps."""
from argparse import ArgumentParser
from math import ceil, isfinite, nan
from statistics import fmean

from experiments.ouro_peft_scaling.figure import GRID_LINE, INK, MUTED, style
from experiments.ouro_peft_scaling.report import LABELS
from .protocol import GRID, LONG, TAGS, check, read_csv, settings
from .report import REPORT, TITLES, budget, fmt, methods, paired, prefix_groups
from .scope import TRACK, budgets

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


def exposure_styles(arm):
    """Share field names, colors and markers between the mean and per-task curves."""
    method = NAMES[arm].removeprefix("Sequential ")
    final_color = next(c for mode,c,*_ in CURVES if mode==arm)
    # An open diamond surrounds the final score when the two serial scores coincide.
    return [("mixed","Mixed LoRA",CURVES[0][1],"s","-",9.6),
            (f"{arm}_immediate",f"{method} immediate","#7847A0","D",(0,(3,2.3)),9.6),
            (f"{arm}_final",f"{method} final",final_color,"o","-",5.9)]


def exposure_comparison(tag,values,arm):
    """The three columns of the exposure overview, at full-task budgets only."""
    from matplotlib import pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    check(arm in methods(tag),"Unmeasured sequential method")
    model,bench,tasks,_ = settings(tag)
    rows = [values.get((n,len(tasks)),{}) for n in GRID]
    fig = plt.figure(figsize=(11.2,4.9),facecolor="white")
    ax = fig.add_axes([.08,.285,.645,.55])
    ax.set_xscale("log",base=2)
    ax.set_xlim(GRID[0]/1.24,GRID[-1]*1.24)
    axis(ax,GRID,[f"{n//1000}k" for n in GRID],"Full training budget (examples)",
         "Mean dev pass@1 (%)" if bench=="crg" else "Dev OP (%)")
    fig.text(.03,.925,f"{TITLES[model]} × {bench.upper()}",fontsize=16,weight="bold",color=INK)
    method = NAMES[arm].removeprefix("Sequential ")
    fig.text(.97,.925,f"Mixed LoRA vs. sequential {method}",ha="right",fontsize=13,color=MUTED)
    labels = []
    lo,hi = (10,60) if bench=="crg" else (20,70)
    for field,label,color,marker,ls,size in exposure_styles(arm):
        key = "all_"+field
        y = [float(r[key]) if r.get(key) not in ("",None) else nan for r in rows]
        for v in y:
            if isfinite(v):
                lo,hi = min(lo,10*(v//10)),max(hi,10*ceil(v/10))
        hollow = marker=="D"
        line, = ax.plot(GRID,y,label=label,color=color,linewidth=2.2,ls=ls,marker=marker,
                        markersize=size,markerfacecolor="none" if hollow else color,
                        markeredgecolor=color if hollow else "white",markeredgewidth=1.6 if hollow else .8)
        line.set_gid(key.replace("_","-"))
        labels.append((y[-1],label,color,marker))
    ax.set_yticks(range(int(lo),int(hi)+1,10))
    ax.set_ylim(lo-2,hi+2)

    # Move only the labels. Keep the markers at their measured scores, including ties.
    labels.sort(key=lambda item:item[0] if isfinite(item[0]) else lo)
    step = (hi-lo)*.115
    previous = lo-step
    transform = ax.get_yaxis_transform()
    for i,(v,label,color,marker) in enumerate(labels):
        position = min(hi-(len(labels)-1-i)*step,max(previous+step,v if isfinite(v) else lo))
        previous = position
        if isfinite(v):
            ax.annotate("",xy=(GRID[-1],v),xytext=(1.046,position),textcoords=transform,
                        arrowprops=dict(arrowstyle="-",color=color,lw=1.1,shrinkA=5,shrinkB=6))
        ax.scatter([1.046],[position],marker=marker,s=36,transform=transform,clip_on=False,
                   edgecolors=color,facecolors="none" if marker=="D" else color,linewidths=1.4)
        ax.text(1.066,position,label,transform=transform,color=color,va="center",fontsize=11.2)
        ax.text(1.38,position,fmt(v) if isfinite(v) else "—",transform=transform,
                color=color,va="center",ha="right",fontsize=11.5,weight="bold")

    # Small score gaps are otherwise hard to distinguish at README width.
    columns = blended_transform_factory(ax.transData,fig.transFigure)
    delta = "all_delta_pp" if arm=="inflora" else "all_plain_delta_pp"
    for key,title,y in ((delta,"Final − mixed (pp)",.093),(f"all_{arm}_change_pp","Final − immediate (pp)",.035)):
        for n,r in zip(GRID,rows,strict=True):
            cell = ax.text(n,y,fmt(r.get(key),True),transform=columns,
                           ha="center",va="center",fontsize=10,color=INK)
            cell.set_gid(f"{key.replace('_','-')}-{n}")
        fig.text(.76,y,title,color=MUTED,va="center",fontsize=10.5)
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


def task_grid(tag,scores,*,arm=None,n=None):
    """Expand one exposure or task-count mean into exactly its constituent tasks."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    model,bench,tasks,_ = settings(tag)
    total = len(tasks)
    labels = LABELS if bench=="crg" else tasks
    check(len(labels)==total and total%2==0,"Unexpected task layout")
    by_count = n is not None
    if by_count:
        check(arm is None and n in budgets(tag),"Unmeasured task-count panel")
        x = list(range(1,total+1))
        points = [(n,k) for k in x]
        styles = [(mode,NAMES[mode],*attrs) for mode,*attrs in CURVES]
        subtitle = f"{budget(n)} full budget   ·   {n//total:,} examples per task"
        xlabel = "Number of tasks trained"
    else:
        check(arm in methods(tag),"Unmeasured sequential method")
        x = GRID
        points = [(b,total) for b in GRID]
        styles = exposure_styles(arm)
        subtitle = f"Mixed LoRA vs. sequential {NAMES[arm].removeprefix('Sequential ')}"
        xlabel = "Full training budget (examples)"

    # Use the same physical panel size for eight-task and ten-task benchmarks.
    row_height = 2.25
    height = 1.36 + row_height*(total//2)
    fig = plt.figure(figsize=(11.2,height),facecolor="white")
    fig.text(.03,1-.38/height,f"{TITLES[model]} × {bench.upper()}",fontsize=16,weight="bold",color=INK)
    fig.text(.97,1-.38/height,subtitle,ha="right",fontsize=13,color=MUTED)
    unit = "Dev pass@1 (%)" if bench=="crg" else "Dev task score (%)"
    end = f"k = {total}" if by_count else budget(GRID[-1])
    fig.text(.97,1-.81/height,f"{unit}   ·   Values at {end}",ha="right",fontsize=10.5,color=MUTED)
    fig.text(.5,.12/height,xlabel,ha="center",color=INK,fontsize=11)
    for i,(task,name) in enumerate(zip(tasks,labels,strict=True),1):
        row,col = divmod(i-1,2)
        ax = fig.add_axes([.063+col*.492,1-(2.83+row_height*row)/height,.414,1.48/height])
        if by_count:
            ax.set_xlim(.68,total+.32)
            if i>1:
                ax.axvspan(.68,i-.5,facecolor="#ECF1F6",zorder=0)
        else:
            ax.set_xscale("log",base=2)
            ax.set_xlim(GRID[0]/1.24,GRID[-1]*1.24)
        axis(ax,x,x if by_count else [budget(b) for b in GRID],"","")
        ax.set_yticks([0,25,50,75,100])
        ax.set_ylim(-6,106)
        ax.tick_params(pad=4,labelsize=9.5)
        ax.text(-.075,1.11,f"{i:02}",transform=ax.transAxes,va="center",fontsize=10,color=MUTED)
        ax.text(-.01,1.11,name,transform=ax.transAxes,va="center",fontsize=11.5,weight="bold",color=INK)

        # Before stage i task i is absent from the seen mean, even if it was evaluated.
        rows = [scores.get((b,k,task),{}) if k>=i else {} for b,k in points]
        for j,(key,label,color,marker,ls,size) in enumerate(styles):
            y = [float(r[key]) if r.get(key) not in (None,"") else nan for r in rows]
            hollow = marker=="D"
            face = "none" if hollow else color
            line, = ax.plot(x,y,label=label,color=color,marker=marker,ls=ls,linewidth=1.65,
                            markersize=size*.8,markerfacecolor=face,markeredgecolor=color if hollow else "white",
                            markeredgewidth=1.25 if hollow else .55)
            gid = f"task-{i:02}-"+key.replace("_","-")
            line.set_gid(gid)
            # Matching markers keep the three rightmost scores readable even at ties.
            right = 1.01-(2-j)*.153
            ax.scatter([right-.121],[1.11],marker=marker,s=22,transform=ax.transAxes,clip_on=False,
                       edgecolors=color,facecolors=face,linewidths=1.15)
            value = ax.text(right,1.11,fmt(y[-1]) if isfinite(y[-1]) else "—",transform=ax.transAxes,
                            ha="right",va="center",fontsize=9.5,color=color)
            value.set_gid(gid+"-end")

    handles = fig.axes[0].lines[:]
    if by_count:
        handles.append(Patch(facecolor="#ECF1F6",label="Not yet trained"))
    fig.legend(handles=handles,loc="center left",bbox_to_anchor=(.03,1-.755/height),borderaxespad=0,
               borderpad=0,handlelength=2.1,columnspacing=1.4,handletextpad=.6,ncols=len(handles),
               frameon=False,fontsize=10.5,labelcolor=INK)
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
        for arm in methods(tag):
            if sum(k==len(settings(tag)[2]) and bool(r["all_"+arm]) for (n,k),r in values.items())>=2:
                save(exposure_comparison(tag,values,arm),suite/("mean-"+arm))
                save(task_grid(tag,scores,arm=arm),suite/("tasks-"+arm))
    if tag!=TRACK:
        return
    if sum(k==len(settings(tag)[2]) and bool(r["all_plain"]) for (n,k),r in values.items())>=2:
        save(means(values),suite/"means")
        save(exposures(tag,values,scores,("plain",)),suite/"plain")
    for interval,name,size in prefix_groups(tag,values):
        if size>=2:
            save(prefixes(tag,values,interval),suite/name)
    for n in budgets(tag):
        if sum(b==n for b,k in values)>=2:
            save(task_grid(tag,scores,n=n),suite/("prefix-tasks-"+budget(n)))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    render(cli.parse_args().tag)
