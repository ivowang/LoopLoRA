"""Publication figures derived entirely from the released score and audit tables."""
import csv
from math import ceil, floor, isfinite, log10

from .figures import GRID, INK, MINUS, MUTED, NEW, OLD, PLUS, plotting
from .result_view import OUTPUT, changes, compile_data

SD = ("sd-lora","protect-sd-lora","lag-sd-lora")
NAMES = {
    "sd-lora":"SD-LoRA", "protect-sd-lora":"SD-LoRA + protection", "lag-sd-lora":"Lag + SD-LoRA",
    "lora":"LoRA", "lag-lora":"Lag + LoRA", "lag":"Lag",
    "inflora":"InfLoRA", "lag-inflora":"Lag + InfLoRA",
    "final-fisher":"Final Fisher", "ours-rank8":"Multi-depth Fisher",
}
BY_METHOD = tuple(NAMES)
CONTRASTS = {
    "lag-sd-lora/sd-lora":"Lag + SD-LoRA   vs   SD-LoRA",
    "protect-sd-lora/sd-lora":"Protected SD   vs   SD-LoRA",
    "lag-sd-lora/protect-sd-lora":"Lag + SD-LoRA   vs   protected SD",
    "lag-lora/lora":"Lag + LoRA   vs   LoRA",
    "lag-inflora/inflora":"Lag + InfLoRA   vs   InfLoRA",
    "lag/lora":"Lag   vs   LoRA",
    "lag/inflora":"Lag   vs   InfLoRA",
    "lag/final-fisher":"Lag   vs   Final Fisher",
    "lag/ours-rank8":"Lag   vs   Multi-depth Fisher",
}
METHODS = ("F","I","L")
COLORS = ("#586974",NEW,OLD)
MARKS = ("s","^","o")


def interval(setting, contrast, metric):
    v,lo,hi = setting["paired"][contrast][metric]
    return (-v,-hi,-lo) if metric=="L" else (v,lo,hi)


def sd_data(data,directions):
    result = {}
    seen = set()
    for label, setting in data["results"].items():
        m,b = label.split("-")
        result[label] = {}
        for arm in SD:
            subset = [r for r in directions if (r["model"],r["benchmark"],r["method"]) == (m,b,arm)]
            subset.sort(key=lambda r:int(r["stage"]))
            tasks = setting["tasks"]
            if ([r["task"] for r in subset] != tasks[1:]
                    or [int(r["stage"]) for r in subset] != list(range(2,len(tasks)+1))):
                raise ValueError("SD task order, old weights and adjacent scores must agree.")
            seen.update((m,b,arm,i) for i in range(2,len(tasks)+1))
            ratios = [float(r["old_ratio"]) if r["old_ratio"]!="" else None for r in subset]
            if not all(v is None or (isfinite(v) and v>=0.) for v in ratios):
                raise ValueError("Non-finite or negative norm ratio.")
            result[label][arm] = list(zip(changes(setting["matrices"][arm]),ratios,strict=True))
    if len(seen)!=len(directions):
        raise ValueError("Unexpected direction rows.")
    return result


def extent(points,anchor):
    left,right = min([anchor,*points]),max([anchor,*points])
    span = right-left or 1.
    big = 10**floor(log10(span))
    step = big * (.1 if span <= 1.1*big else .2 if span <= 3.5*big else .5)
    return floor((left-.04*span)/step)*step,ceil((right+.04*span)/step)*step


def _write(plt,fig,root,name):
    fig.savefig(root/(name+".pdf"),metadata={"CreationDate":None})
    fig.savefig(root/(name+".png"),dpi=166)
    plt.close(fig)


def _header(fig,title,subtitle):
    fig.text(.028,.955,title,size=18.2,weight="bold")
    fig.text(.028,.924,subtitle,color=MUTED,size=10.4)


def _title(label):
    m,b = label.split("-")
    return f"{m.capitalize()}   /   {b.upper()} " + ("OP" if b=="trace" else "pass@1")


def _axes(ax,rows,domain,ticks=None,labels=None):
    from matplotlib.ticker import MaxNLocator
    ax.set_axisbelow(True)
    ax.set_ylim(max(rows)+.55,-.65)
    ax.set_xlim(domain)
    ax.set_yticks(rows,labels or [""]*len(rows))
    ax.tick_params(which="both",length=0,pad=5,labelsize=9.4)
    if ticks is not None:
        ax.set_xticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10],min_n_ticks=3))
    ax.grid(which="major",axis="x",color=GRID,linewidth=.6)


def levels(plt,root,data):
    from matplotlib.lines import Line2D
    fig=plt.figure(figsize=(14,10.7))
    _header(fig,"Earlier tasks at acquisition and at the end",
            "Only the first T − 1 tasks enter these means.    L = immediate − final.    Scores on a 0–100 scale.    Changes in percentage points.")
    legend = [Line2D([],[],marker="o",markerfacecolor=c,markeredgecolor=INK,linestyle="none",label=t)
              for c,t in [("white","Just after learning"),(INK,"At the end")]]
    fig.legend(handles=legend,loc="upper left",ncol=2,bbox_to_anchor=(.019,.913),frameon=False)
    rows=[i+.4*sum(i>=cut for cut in (3,6,8)) for i in range(len(BY_METHOD))]
    for j,(label,setting) in enumerate(data["results"].items()):
        col,row=j%2,j//2
        x=.155+.493*col
        y=.505-.429*row
        ax=fig.add_axes([x,y,.213,.296])
        _axes(ax,rows,(0,100),[0,25,50,75,100],[NAMES[a] for a in BY_METHOD])
        ax.set_title(_title(label),loc="left",x=-.585,y=1.09,fontsize=12.8)
        positions=[1.155,1.357,1.542]
        for pos,heading in zip(positions,("Immediate","Final","L"),strict=True):
            ax.text(pos,1.02,heading,transform=ax.transAxes,ha="right",size=8.8,color=MUTED)
        for n,a in enumerate(BY_METHOD):
            v=setting["metrics"][a]
            u,w,l=v["oldI"],v["oldF"],v["L"]
            yy=rows[n]
            color=MINUS if l>0 else PLUS if l<0 else MUTED
            ax.plot([u,w],[yy,yy],color=color,solid_capstyle="round",lw=2.,alpha=.85)
            ax.plot(u,yy,"o",color=INK,markerfacecolor="white",markersize=7.,clip_on=False)
            ax.plot(w,yy,"o",color=INK,markersize=4.0,clip_on=False)
            for k,(pos,z) in enumerate(zip(positions,(u,w,l),strict=True)):
                ax.text(pos,yy,f"{z:+.2f}" if k==2 else f"{z:.2f}",transform=ax.get_yaxis_transform(),
                        ha="right",va="center",fontsize=9,color=color if k==2 else INK)
    fig.text(.028,.021,"Seed 11    ·    Native terminal readout    ·    Matched eager decoding    ·    Lag combinations retain the original adapter.",
             size=9.7,color=MUTED)
    _write(plt,fig,root,"old-task-retention")


def effects(plt,root,data):
    fig=plt.figure(figsize=(14,13.6))
    _header(fig,"Paired differences by training method",
            "Points show the difference in percentage points.    Bars show 95% paired prompt-cluster bootstrap intervals.    Right of zero favors the first method.")
    rows=[i+.35*sum(i>=cut for cut in (3,5)) for i in range(len(CONTRASTS))]
    headings=("Final score   ·   ΔF","Immediate score   ·   ΔI","Less forgetting   ·   −ΔL")
    results=data["results"]
    extents=[]
    for key in METHODS:
        vals=[x for v in results.values() for pair in CONTRASTS for x in interval(v,pair,key)]
        extents.append(extent(vals,0))
    for j,(label,setting) in enumerate(results.items()):
        y=.705-.217*j
        fig.text(.028,y+.157,_title(label),size=12,weight="bold")
        for i,key in enumerate(METHODS):
            x=.224+.260*i
            ax=fig.add_axes([x,y,.192,.146])
            _axes(ax,rows,extents[i],labels=list(CONTRASTS.values()) if i==0 else None)
            ax.axvline(0,color=MUTED,lw=.95)
            if j==0:
                ax.set_title(headings[i],x=0.,y=1.13,loc="left",fontsize=11)
            ax.tick_params(axis="y",labelsize=9.)
            ax.tick_params(axis="x",labelsize=8.4)
            for n,pair in enumerate(CONTRASTS):
                v,low,high=interval(setting,pair,key)
                c=PLUS if v>0 else MINUS if v<0 else MUTED
                ax.plot([low,high],[rows[n]]*2,color=c,lw=1.4)
                ax.scatter([low,high],[rows[n]]*2,marker="|",s=18,color=c,linewidth=.9)
                ax.scatter([v],[rows[n]],marker="o",s=21,color=c,zorder=3)
                ax.text(1.24,rows[n],f"{v:+.2f}",va="center",ha="right",color=c,
                        fontsize=8.9,transform=ax.get_yaxis_transform())
    fig.text(.028,.014,"Protected SD adds only the relative history penalty.    Seed 11    ·    2,000 paired draws per setting    ·    Intervals exclude training-seed variability.",
             fontsize=9.5,color=MUTED)
    _write(plt,fig,root,"paired-effects")


def switches(plt,root,data,directions):
    from matplotlib.lines import Line2D
    sd=sd_data(data,directions)
    fig=plt.figure(figsize=(14,10.2))
    _header(fig,"SD-LoRA at each task switch",
            "Left, score change on all previously learned tasks.    Right, norm after / norm before for the same earlier SD directions.    Reference lines indicate no change.")
    fig.legend(handles=[Line2D([],[],linestyle="none",marker=mk,color=color,label=NAMES[a],markersize=6.)
                        for a,mk,color in zip(SD,MARKS,COLORS,strict=True)],
               loc="upper left",ncol=3,bbox_to_anchor=(.019,.919),frameon=False)
    limits=[extent([p[k] for d in sd.values() for values in d.values() for p in values if p[k] is not None],ref)
            for k,ref in enumerate((0.,1.))]
    for j,(label,entries) in enumerate(sd.items()):
        col,row=j%2,j//2
        x=.158+.496*col
        y=.53-.457*row
        h=.262+.068*row
        tasks=data["results"][label]["tasks"][1:]
        fig.text(x-.132,y+h+.058,_title(label),weight="bold",fontsize=12.4)
        for k,(t,ref) in enumerate((("Old score change (pp)",0.),("Old SD norm ratio",1.))):
            ax=fig.add_axes([x+.19*k,y,.15,h])
            _axes(ax,list(range(len(tasks))),limits[k],labels=tasks if k==0 else None)
            ax.set_title(t,y=1.018,size=10.,color=INK)
            ax.tick_params(axis="x",labelsize=8.6)
            ax.axvline(ref,color=MUTED,lw=1,ls="--")
            for i in range(0,len(tasks),2):
                ax.axhspan(i-.47,i+.47,color=GRID,alpha=.27,zorder=-2,lw=0)
            for a,dy,c,mk in zip(SD,(-.22,0.,.22),COLORS,MARKS,strict=True):
                for i,p in enumerate(entries[a]):
                    if p[k] is not None:
                        ax.scatter(p[k],i+dy,color=c,marker=mk,s=25,linewidths=0)
    fig.text(.028,.016,"Held-out test scores    ·    The norm excludes the new direction and Lag.    A ratio below 1 indicates shrinkage.    These panels do not isolate a causal effect.",
             color=MUTED,fontsize=9.5)
    _write(plt,fig,root,"sd-switches")


def publish(root=OUTPUT):
    data,_=compile_data(root)
    with (root/"optimization-sd-directions.csv").open(encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    plt=plotting()
    levels(plt,root,data)
    effects(plt,root,data)
    switches(plt,root,data,rows)


if __name__ == "__main__":
    publish()
