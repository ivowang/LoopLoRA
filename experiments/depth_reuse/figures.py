"""Reproducible vector figures with PNG previews, using audited task and transition scores."""
import argparse
from io import BytesIO
import math

import numpy as np

from experiments.long_training_retention.catalog import require
from . import forecast_report as f, report as r, scores as s, analysis as a
from . import locality_report as loc

INK='#172f40'
MUTED='#475e6d'
GRID='#dce4e8'
TEAL='#006d60'
ORANGE='#ba4927'
BLUE='#275caa'
PURPLE='#7c5799'
LABELS={'lora':'Sequential LoRA','inflora':'InfLoRA 8','r10':'InfLoRA 10','tied':'Shared directions',
        'pooled':'Pooled moments','ours':'Depth-specific reuse','fisher':'Multi-depth Fisher 8',
        'mixed':'Mixed LoRA','penalty':'InfLoRA + penalty','historical':'Archived InfLoRA',
        'projected':'Stepwise cap','orthogonal':'Unused complement','last-call':'Last call only'}
COHORT={'crg':'CRG','trace':'TRACE, packed','trace-native':'TRACE, padded'}
SHORT={'binary_alternation':'Binary alternation','binary_matrix':'Binary matrix',
       'caesar_cipher':'Caesar cipher','cryptarithm':'Cryptarithm','isomorphic_strings':'Isomorphism',
       'jugs':'Jugs','rotate_matrix':'Rotate matrix','string_manipulation':'String edits',
       'base_conversion':'Base conversion','ab':'AB'}


def predictions(tag,fraction):
    require(fraction in f.FRACTIONS,'Unknown budget')
    rows = f.audit(tag,f.load(f.REPORT/f'{tag}.json.gz'))
    table = {(q['stage'],q['mode']):q for q in rows if q['fraction']==fraction}
    tasks = f.TASKS[tag][1:]
    return tasks,np.array([[[table[k,m][metric] for metric in ('predicted','new','old_token')]
                            for m in f.MODES] for k in range(2,len(tasks)+2)])


def fractions(points):
    loc.decomposition(points)
    table = {(v['cap'],v['mode']):v for v in loc.aggregate(points)}
    metrics = ('predicted','held_prediction','symmetric','new_gain','old_gain')
    return np.array([[[table[c,m][k]/c for k in metrics] for m in f.MODES] for c in loc.CAPS])


def retention(cells):
    grid,n,serial = a.indexed(cells)
    require(serial,'Need matched immediate and later measurements')
    out = np.full((n,n),np.nan)
    for i in range(1,n+1):
        for j in range(1,i+1):
            out[i-1,j-1] = 100*(grid[i,j]['score']-grid[j,j]['score'])
    return out


def short(names):
    return [SHORT.get(t,t) for t in names]


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
                         'font.size':10,'axes.titleweight':600,'axes.titlesize':11.5,'text.color':INK,
                         'xtick.color':MUTED,'ytick.color':INK,'axes.labelcolor':MUTED,'axes.labelsize':10,
                         'axes.linewidth':.7,'xtick.major.size':0,'ytick.major.size':0,
                         'savefig.facecolor':'white','figure.facecolor':'white'})
    return plt


def base(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color=GRID,linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',pad=6)


def heading(fig,title,subtitle,left=.025,top=.966):
    fig.text(left,top,title,va='top',weight=650,fontsize=16)
    fig.text(left,top-.062,subtitle,va='top',color=MUTED,fontsize=10)


def forecast(tag,fraction):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt=setup()
    tasks,data=predictions(tag,fraction)
    n = len(tasks)
    fig,axes=plt.subplots(1,3,figsize=(11.15,5.7),sharey=True)
    fig.subplots_adjust(left=.186,right=.971,top=.735,bottom=.14,wspace=.19)
    benchmark=tag.split('-')[-1].upper()
    power=int(round(math.log10(fraction)))
    heading(fig,f'{benchmark}   /   Forecast and measured change in cross-entropy',
            f'Ouro · 256k     |     Response budget 10$^{{{power}}}$ of historical energy     |     Positive values mean lower loss')
    colors=[TEAL,PURPLE,BLUE]
    markers=['o','s','^']
    handles=[Line2D([0],[0],marker=marker,markersize=6,linestyle='',color=color,
                    label=LABELS[mode]) for mode,marker,color in zip(f.MODES,markers,colors,strict=True)]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.015,.855),ncol=3,frameon=False,handletextpad=.2)
    for i,ax in enumerate(axes):
        base(ax)
        ax.set_title(('Calibration prediction','New-task measurement','Old-task measurement')[i],pad=11)
        for k in range(0,n,2):
            ax.axhspan(k-.5,k+.5,color='#f3f6f8',lw=0,zorder=-2)
        if i:
            ax.axvline(0,color=INK,linewidth=.8,zorder=1)
        ax.set_ylim(n-.5,-.5)
        ax.set_yticks(np.arange(n),[f'{j:02}  {v}' for j,v in enumerate(short(tasks),2)])
        lo,hi=data[:,:,i].min(),data[:,:,i].max()
        pad=(max(hi,0)-min(lo,0))*.07
        ax.set_xlim(min(lo,0)-pad,max(hi,0)+pad)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for j,(marker,color) in enumerate(zip(markers,colors,strict=True)):
            ax.scatter(data[:,j,i],np.arange(n)+.21*(j-1),s=25 if j==0 else 20,
                       marker=marker,linewidth=0,color=color,zorder=3)
        ax.set_xlabel('nats per target token',labelpad=8)
    return fig


def locality(tag):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt=setup()
    values=fractions(loc.verify(tag,r.l.load(loc.OUT/f'{tag}.json.gz')))
    bench=tag.split('-')[-1].upper()
    fig,axes=plt.subplots(1,4,figsize=(12.8,5.3),width_ratios=[1,1,1,.8])
    fig.subplots_adjust(left=.065,right=.976,top=.706,bottom=.21,wspace=.30)
    heading(fig,f'{bench}   /   Transfer from calibration to new and earlier tasks',
            'Mean reduction in cross-entropy divided by the calibration cap c     |     Positive values mean lower loss')
    styles=list(zip(f.MODES,['o','s','^'],[TEAL,PURPLE,BLUE],strict=True))
    handles=[Line2D([0],[0],marker=shape,markersize=6,linewidth=1.4,color=color,label=LABELS[mode])
             for mode,shape,color in styles]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.016,.844),ncol=3,frameon=False)
    for i,ax in enumerate(axes):
        old = i==3
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=GRID,linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',pad=6,labelsize=9.5)
        ax.axhline(0,color=INK,linewidth=.8)
        ax.set_title('Earlier tasks' if old else f'New task     c = {loc.CAPS[i]:g}',pad=11)
        subset=values[:,:,-1] if old else values[:,:,:4]
        lo,hi=min(subset.min(),0.),max(subset.max(),0.)
        pad=max(hi-lo,1.e-6)*.085
        ax.set_ylim(lo-pad,hi+pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        labels=[str(v) for v in loc.CAPS] if old else ['Calib.','Held','Center','Actual']
        ax.set_xticks(np.arange(len(labels)),labels)
        ax.set_xlim(-.25,len(labels)-.75)
        for j,(_,shape,color) in enumerate(styles):
            series=values[:,j,-1] if old else values[i,j,:4]
            ax.plot(np.arange(len(labels))+.045*(j-1),series,marker=shape,ms=5.2,color=color,lw=1.45)
        if old:
            ax.set_xlabel('Calibration cap c')
    fig.text(.025,.045,'Calib. and Held use independent gradient estimates. Center uses both signs of the update. '
             'Actual uses the forward step. Earlier tasks use a separate scale.',fontsize=9.4,color=MUTED)
    return fig


def levels(key,arms):
    plt=setup()
    names=[m for m in (s.MAIN if key!='trace-native' else s.EXPECTED[key]) if m in arms]
    n=len(names)
    fig=plt.figure(figsize=(9.55,5.5))
    heading(fig,f'{COHORT[key]}   /   Immediate and final performance',
            'Ouro · 256k     |     Task-weighted scores on the development split     |     Higher is better')
    ax=fig.add_axes([.246,.15,.487,.59])
    base(ax)
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(range(n),[LABELS[q] for q in names])
    ax.set_xlabel('Macro score',labelpad=10)
    points=[d for m in names for k in ('A','P') if (d:=arms[m]['metrics'][k]) is not None]
    floor=max(0.,min(points)-max(1.,(max(points)-min(points))*.05))
    high=max(points)+max(1.,(max(points)-min(points))*.06)
    ax.set_xlim(floor,high)
    widths=(1.085,1.26,1.46)
    for x,label in zip(widths,['A','P','A − P'],strict=True):
        ax.text(x,1.036,label,transform=ax.transAxes,ha='center',weight=650)
    for y,arm in enumerate(names):
        if y%2==0:
            ax.axhspan(y-.5,y+.5,color='#f3f6f8',lw=0,zorder=-2)
        m=arms[arm]['metrics']
        col=TEAL if arm=='ours' else BLUE if arm not in ('mixed','fisher') else PURPLE
        if m['A'] is not None:
            ax.plot([m['A'],m['P']],[y,y],color=col,linewidth=2)
            ax.scatter([m['A']],[y],s=56,facecolor='white',edgecolor=col,lw=1.4,zorder=4)
        ax.scatter([m['P']],[y],s=28,marker='D',facecolor=col,edgecolor='none',zorder=5)
        for x,metric in zip(widths,('A','P','gap'),strict=True):
            value=m[metric]
            ax.text(x,y,r.num(value),ha='center',va='center',transform=ax.get_yaxis_transform(),
                    fontsize=10,color=col if arm=='ours' else INK,weight=650 if metric=='P' else 400)
        if arm=='ours':
            ax.get_yticklabels()[y].set_color(TEAL)
            ax.get_yticklabels()[y].set_weight(650)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],marker=shape,ls='',ms=6.7,color=INK,markerfacecolor=fill,label=label)
             for shape,fill,label in [('o','white','Immediately after learning (A)'),('D',INK,'Final (P)')]]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.014,.837),ncol=2,frameon=False,handletextpad=.2)
    return fig


def shifts(key,arms):
    plt=setup()
    from matplotlib.colors import LinearSegmentedColormap
    names = f.TASKS[arms['ours']['tag']]
    n=len(names)
    pair=[retention(arms[arm]['cells']) for arm in ('inflora','ours')]
    mx=max(1.,float(np.ceil(np.nanmax(np.abs(pair)))))
    fig,axes=plt.subplots(1,2,figsize=(11.4,6.4),sharey=True)
    fig.subplots_adjust(left=.18,right=.976,top=.774,bottom=.177,wspace=.115)
    heading(fig,f'{r.name(key)}   /   Change since each task was learned',
            'Rows are training stages. Columns are evaluation tasks. Each cell subtracts the diagonal score for its column.')
    cmap=LinearSegmentedColormap.from_list('change',[ORANGE,'#f8fafa',TEAL])
    for ix,ax in enumerate(axes):
        mat=pair[ix]
        im=ax.imshow(mat,interpolation='nearest',aspect='auto',cmap=cmap,vmin=-mx,vmax=mx)
        ax.set_title(('InfLoRA 8','Depth-specific reuse')[ix],pad=13)
        ax.set_xticks(range(n),[f'{k:02}' for k in range(1,n+1)])
        ax.set_yticks(range(n),[f'{j:02}  {v}' for j,v in enumerate(short(names),1)])
        ax.tick_params(axis='both',pad=6)
        ax.spines[:].set_visible(False)
        for i in range(n):
            for j in range(i+1):
                v=mat[i,j]
                bg=im.cmap(im.norm(v))
                color=INK if .2126*bg[0]+.7152*bg[1]+.0722*bg[2]>.55 else 'white'
                ax.text(j,i,f'{v:+.1f}' if abs(v)>=.05 else '0',ha='center',va='center',
                        color=color,fontsize=8.2 if n==10 else 9.)
    ax=fig.add_axes([.365,.063,.428,.022])
    cbar=fig.colorbar(im,cax=ax,orientation='horizontal')
    cbar.outline.set_visible(False)
    cbar.set_ticks([-mx,0,mx],labels=['Loss   '+f'−{mx:g}','0 pp',f'+{mx:g}'+'   Gain'])
    return fig


def task_differences(key,arms):
    plt = setup()
    data = a.compare(arms['ours']['cells'],arms['inflora']['cells'],draws=0)
    labels = short([d['task'] for d in data['tasks']]) + ['Mean']
    n = len(labels)
    fig,axes = plt.subplots(1,3,figsize=(11.25,6.15),sharey=True)
    fig.subplots_adjust(left=.181,right=.976,bottom=.115,top=.76,wspace=.12)
    heading(fig,f'{r.name(key)}   /   Why final scores differ from InfLoRA 8',
            'Depth-specific reuse minus InfLoRA 8 · percentage points     |     Final = immediate + retention contribution')
    for ax,k,name in zip(axes,('A','retention','P'),('Immediate','Retention contribution','Final'),strict=True):
        base(ax)
        values = np.array([d[k] for d in data['tasks']]+[data[k]])
        low=min(0.,values.min())
        high=max(0.,values.max())
        pad=max(.3,(high-low)*.27)
        ax.set_xlim(low-pad,high+pad)
        ax.set_ylim(n-.5,-.5)
        ax.set_yticks(range(n),labels)
        ax.set_title(name,pad=11)
        ax.axhspan(n-1.5,n-.5,color='#edf3f7',lw=0,zorder=-1)
        ax.axvline(0,color=INK,linewidth=.75)
        for j,v in enumerate(values):
            color = TEAL if v>=0 else ORANGE
            ax.barh(j,v,height=.49,color=color)
            dx = .03*(max(.5,high-low))
            ax.text(v+dx if v>=0 else v-dx,j,r.num(v,True),ha='left' if v>=0 else 'right',va='center',
                    fontsize=8.4,weight=650 if j==n-1 else 400)
        ax.set_xlabel('pp',labelpad=6)
    return fig


def rank_contrasts(arms,draws=a.DRAWS):
    require('r10' in arms and draws>0,'Need the static rank-10 panel and paired intervals')
    values=[]
    for arm in ('tied','pooled','ours',*s.EXTRA):
        if arm not in arms:
            continue
        pair=a.compare(arms[arm]['cells'],arms['r10']['cells'],draws=draws)
        for metric in ('A','retention','P'):
            lo,hi=pair['ci'][metric]
            values.append(dict(arm=arm,reference='r10',metric=metric,posthoc=arm in s.EXTRA,
                               value=pair[metric],low=lo,high=hi,draws=draws))
    return values


def rank_panel(key,values):
    """Compare matched nominal ranks after the common eight-dimensional first task."""
    from matplotlib.ticker import MaxNLocator
    plt=setup()
    fig,axes=plt.subplots(1,3,figsize=(12.2,5.3),sharey=True)
    fig.subplots_adjust(left=.187,right=.982,bottom=.223,top=.727,wspace=.15)
    heading(fig,f'{r.name(key)}   /   What changes at the same rank after task one?',
            '8 shared + 2 extra minus static InfLoRA 10     |     Final difference = immediate difference + retention contribution')
    for ax,field,title in zip(axes,('A','retention','P'),
            ('Immediate difference','Retention contribution','Final difference'),strict=True):
        base(ax)
        rows=[x for x in values if x['metric']==field]
        lo=min(0.,min(x['low'] for x in rows))
        hi=max(0.,max(x['high'] for x in rows))
        pad=max(.2,(hi-lo)*.12)
        ax.set_xlim(lo-pad,hi+pad)
        ax.set_ylim(len(rows)-.43,-.57)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_yticks(range(len(rows)),[LABELS[x['arm']]+(' *' if x['posthoc'] else '') for x in rows])
        ax.set_title(title,pad=13)
        ax.set_xlabel('Percentage points',labelpad=5)
        ax.axvline(0,color=INK,lw=.85,zorder=1)
        for i,x in enumerate(rows):
            if x['posthoc']:
                ax.axhspan(i-.5,i+.5,color='#f1f5f8',lw=0,zorder=-2)
            color=TEAL if x['value']>=0 else ORANGE
            ax.plot([x['low'],x['high']],[i+.12]*2,lw=1.6,color=color,solid_capstyle='round')
            ax.scatter([x['value']],[i+.12],marker='o',s=49,color=color,zorder=3,ec='white',lw=.9)
            ax.text(x['value'],i-.205,r.num(x['value'],True),ha='center',va='center',
                    fontsize=9.3,color=INK,weight=600)
    fig.text(.025,.061,'Intervals resample prompt clusters within tasks (95%). Task one uses rank 8 for the variants and rank 10 for the reference.',
             fontsize=9.5,color=MUTED)
    note='* Additional runs designed after observing development results. ' if any(x['posthoc'] for x in values) else ''
    fig.text(.025,.021,note+'Each panel has its own scale.',fontsize=9.5,color=MUTED)
    return fig


def effects(key,arms):
    plt = setup()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    trials = s.intervention.MODES
    fig,axes=plt.subplots(1,2,figsize=(10.8,5.9),sharey=True)
    fig.subplots_adjust(left=.2,right=.969,top=.72,bottom=.148,wspace=.17)
    heading(fig,f'{r.name(key)}   /   Effects of changing the extra branch at decoding',
            'Same training checkpoints · paired changes in percentage points · positive values indicate higher scores')
    for ax,mode,caption in zip(axes,trials,('Current branch on − off','Response scaling − original'),strict=True):
        data=a.intervention(arms['ours']['cells'],arms[mode]['cells'],mode)
        n=len(data)
        base(ax)
        ax.set_yticks(range(n),short([q['task'] for q in data]))
        ax.set_ylim(n-.5,-.5)
        ax.set_title(caption,pad=13)
        ax.axvline(0,color=INK,lw=.9)
        for j,label,color,marker,off in [(0,'new',BLUE,'o',-.11),(1,'old',PURPLE,'s',.11)]:
            ax.scatter([q[label] for q in data],np.arange(n)+off,s=38,marker=marker,
                       linewidths=0,color=color,zorder=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel('Score difference (pp)',labelpad=7)
    handles=[Line2D([0],[0],marker=shape,ls='',ms=6,color=c,label=label)
             for shape,c,label in [('o',BLUE,'Task just learned'),('s',PURPLE,'Mean over earlier tasks')]]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.01,.85),ncol=2,frameon=False)
    return fig


def depth_switches(key,values):
    """All subsets. No development-selected operating point."""
    plt=setup()
    from matplotlib.lines import Line2D
    scores,contributions=values
    k,j=r.depth_report.CASES[key]
    names=r.l.TASKS[r.l.GROUPS[key][0]]
    new,affected=names[k-1],names[j-1]
    title,old=short([new,affected])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.8,5.65))
    fig.subplots_adjust(left=.085,right=.98,top=.708,bottom=.179,wspace=.32)
    heading(fig,f'{r.name(key)}   /   Activating the rank-2 branch in different loops',
            f'Checkpoint {k} · largest single earlier-task drop · fixed shared branch and earlier updates · all 16 loop subsets')
    base(ax)
    ax.grid(axis='y',color=GRID,lw=.65)
    ax.set_title('Observed scores',pad=14)
    for count,color,mark in [(1,'#6ca5c1','o'),(2,'#457daa','s'),(3,'#204369','^'),(0,ORANGE,'X'),(4,TEAL,'D')]:
        group=[row for row in scores if row['mask'].count('1')==count]
        ax.scatter([row['affected'] for row in group],[row['new'] for row in group],color=color,
                   s=99 if len(group)==1 else 54,marker=mark,edgecolors='white',linewidths=.7,
                   zorder=4 if len(group)==1 else 3,label=('Off' if count==0 else 'All' if count==4 else str(count)))
    ax.set_xlabel(f'Earlier task · {old}',labelpad=8)
    ax.set_ylabel(f'Current task · {title}',labelpad=7)
    ax.margins(.1)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.107),ncol=5,frameon=False,
              fontsize=9,handletextpad=.25,columnspacing=1.65)
    base(bx)
    bx.set_title('Mean marginal contribution',pad=14)
    bx.set_yticks(range(4),['Loop 1','Loop 2','Loop 3','Loop 4'])
    bx.set_ylim(3.55,-.55)
    bx.axvline(0,color=INK,lw=.85)
    mag=max([1.]+[abs(row['share']) for row in contributions if row['task'] in (new,affected)])
    bx.set_xlim(-1.38*mag,1.38*mag)
    handles=[]
    for task,off,color,label in [(new,-.16,BLUE,title),(affected,.16,PURPLE,old)]:
        handles.append(Line2D([0],[0],lw=6,color=color,label=label))
        for row in contributions:
            if row['task']!=task:
                continue
            v=row['share']
            y=row['depth']-1+off
            bx.barh(y,v,color=color,height=.28)
            sign=1 if v>=0 else -1
            bx.text(v+sign*.052*mag,y,r.num(v,True),va='center',ha='left' if sign>0 else 'right',fontsize=8.6)
    bx.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.107),ncol=2,frameon=False,fontsize=9)
    bx.set_xlabel('Score change (pp)',labelpad=8)
    fig.text(.025,.031,'Markers count active calls. Marginal contributions average all 24 orders of addition. The model always runs four loops.',
             fontsize=9,color=MUTED)
    return fig


OVERVIEW = ('lora','inflora','r10','fisher','tied','pooled','ours',
            'projected','orthogonal','last-call','historical','penalty','mixed')


def overview_rows(checked):
    """Require both full groups. Anchor each benchmark to its own same-host InfLoRA 8."""
    pairs = [(k,m) for k in ('crg','trace') for m in OVERVIEW if m in s.allowed(k)]
    if any(m not in checked.get(k,{}) for k,m in pairs):
        return []
    rows = []
    for key, arm in pairs:
        ref = checked[key]['inflora']['metrics']
        cur = checked[key][arm]['metrics']
        diff = cur['P']-ref['P']
        if arm=='mixed':
            require(cur['A'] is None and cur['gap'] is None,'Mixed training has no diagonal')
            dx = dy = None
        else:
            dx,dy = cur['A']-ref['A'],ref['gap']-cur['gap']
            require(abs(dx+dy-diff)<1.e-8,'Inconsistent paired summary')
        rows.append(dict(cohort=key,arm=arm,A=cur['A'],P=cur['P'],delta_A=dx,retention=dy,delta_P=diff))
    return rows


def overview(rows):
    """One page with raw scores and the three terms of the paired difference."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    plt=setup()
    fig=plt.figure(figsize=(13,7.7))
    heading(fig,'Ouro    /    Learning new tasks and keeping earlier scores',
            '256k exposures    ·    seed 101    ·    final-depth supervision    ·    greedy development scores    ·    equal task weights')
    colors=LinearSegmentedColormap.from_list('score_change',[ORANGE,'#f5f8f9',TEAL],257)
    values={(z['cohort'],z['arm']):z for z in rows}
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.206,right=.982,bottom=.186,top=.750,wspace=.082)
    for i,(key,ax) in enumerate(zip(('crg','trace'),axes,strict=True)):
        ax.set_xlim(0,5)
        ax.set_ylim(13,0)
        ax.set_title(('CRG    /    10 tasks','TRACE    /    8 tasks, packed')[i],loc='left',pad=37)
        ax.set_xticks(np.arange(.5,5.),['A','P','ΔA','Retention','ΔP'])
        ax.xaxis.tick_top()
        ax.tick_params(axis='both',pad=8)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        for j,arm in enumerate(OVERVIEW):
            item = values.get((key,arm))
            bold = arm in ('inflora','ours')
            if not i:
                note=' *' if arm in s.EXTRA else ' †' if arm in ('historical','fisher','mixed') else ''
                ax.text(-.11,j+.5,LABELS[arm]+note,ha='right',va='center',
                        weight=650 if bold else 400,color=INK,fontsize=10.4)
            for t,field in enumerate(('A','P','delta_A','retention','delta_P')):
                x=item[field] if item else None
                delta=t>=2
                shade = '#eef3f5' if bold else ('#f7f9fa' if j%2==0 else '#ffffff')
                if delta and x is not None:
                    shade=colors(float(np.clip(.5+x/16.,0.,1.)))
                ax.add_patch(Rectangle((t,j),1,1,fc=shade,ec='white',lw=.9))
                fg=MUTED if x is None else ('white' if delta and abs(x)>=5.1 else INK)
                label = '0.00' if delta and x==0 else r.num(x,delta)
                ax.text(t+.5,j+.5,label,ha='center',va='center',color=fg,
                        weight=650 if bold or t==4 else 400,fontsize=10.2)
        for edge in (4,7,10,12):
            ax.axhline(edge,color='#acc0c8',lw=.85)
        ax.axvline(2,color='white',lw=3)
    fig.text(.024,.128,'A = immediately after each task.    P = after the last task.    ΔP = ΔA + retention contribution, relative to same-host InfLoRA 8.',
             fontsize=10,color=INK,weight=600)
    fig.text(.024,.084,'A positive retention term means less net score loss. Teal = higher, orange = lower. Color saturates at ±8 points. Dashes mark unavailable values.',
             fontsize=9.6,color=MUTED)
    fig.text(.024,.045,'* Additional runs designed after inspecting development results.    † Trained on another host.    Mixed LoRA has an endpoint only.',
             fontsize=9.6,color=MUTED)
    return fig


def overlap_panel(key, result):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    plt = setup()
    fields = (*r.overlap.PARTS, 'P')
    labels = ['Common', 'Exclusive', 'Later', 'Total']
    macro = np.array([result['avg'][k] for k in fields])
    lo, hi = np.array([result['ci'][k] for k in fields]).T
    tasks = result['tasks']
    matrix = np.array([[row[k] for k in fields] for row in tasks])
    fig = plt.figure(figsize=(12.1, 6.45))
    heading(fig, f'{COHORT[key]}    /    What accounts for the final score gap?',
            'Depth-specific reuse minus InfLoRA 8    ·    256k exposures    ·    percentage points    ·    positive favors reuse')
    ax = fig.add_axes([.116,.235,.285,.49])
    base(ax)
    ax.set_axisbelow(True)
    ax.axvline(0, lw=1.2, color=MUTED)
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55,-.70)
    lower = min(min(lo), min(macro), 0.)
    upper = max(max(hi), max(macro), 0.)
    pad = .12 * max(1., upper-lower)
    ax.set_xlim(lower-pad, upper+pad)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(axis='y', labelsize=10.5)
    ax.axhline(2.5, lw=.8, color=GRID)
    for j, x in enumerate(macro):
        color = INK if j==3 else TEAL if x>=0 else ORANGE
        ax.plot([lo[j],hi[j]],[j,j],'-|',ms=7,color=color,lw=1.8)
        ax.scatter([x],[j],c=color,marker='D' if j==3 else 'o',s=53,zorder=3)
        ax.text(x,j-.19,r.num(x,True),color=color,weight=650,va='bottom',ha='center',fontsize=10,
                bbox=dict(facecolor='white',edgecolor='none',pad=.55))
    ax.set_title('Task mean and 95% paired interval',pad=17)
    grid = fig.add_axes([.563,.21,.415,.545])
    limit = 15
    cmap=LinearSegmentedColormap.from_list('overlap',[ORANGE,'#f6f9fa',TEAL],257)
    grid.imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,vmin=-limit,vmax=limit)
    grid.spines[:].set_visible(False)
    grid.set_xticks(range(4),labels)
    grid.xaxis.tick_top()
    grid.set_yticks(range(len(tasks)),short([t['task'] for t in tasks]))
    grid.tick_params(pad=7)
    grid.axvline(2.5,color='white',lw=3.1)
    for j,row in enumerate(matrix):
        for i,x in enumerate(row):
            grid.text(i,j,r.num(x,True) if abs(x)>=.005 else '0',ha='center',va='center',
                      fontsize=9.7,weight=650 if i==3 else 400,color='white' if abs(x)>=9. else INK)
    fig.text(.025,.108,'Common and exclusive track how much of the shared score and the initial lead remain at the end. Later = points above each method’s initial score.',
             color=MUTED,fontsize=9.7)
    fig.text(.025,.057,'Initial scores are measured just after each task. Intervals resample prompt clusters within tasks. Shading saturates at ±15 points.',
             color=MUTED,fontsize=9.7)
    return fig


def mixed_panel(key,gaps):
    """A common colour scale across data sets. Exact signed changes are in the CSV."""
    from matplotlib.colors import LinearSegmentedColormap
    plt=setup()
    tasks=[p['task'] for p in next(iter(gaps.values()))['tasks']]
    names=[LABELS[m]+(' *' if m in s.EXTRA else ' †' if m in s.SUPPLEMENT else '') for m in gaps]
    summary=[[p[k] for k in ('initial','net','total')] for p in gaps.values()]
    by_task=[[x['net'] for x in p['tasks']] for p in gaps.values()]
    h=3.68+.37*len(names)
    fig,axes=plt.subplots(1,2,figsize=(14.6,h),width_ratios=(3.4,len(tasks)))
    fig.subplots_adjust(left=.167,right=.982,top=1-1.57/h,bottom=1.84/h,wspace=.048)
    heading(fig,f'{COHORT[key]}    /    The gap to mixed training and where scores fall',
            'M = mixed endpoint      A = immediately after learning      P = sequential endpoint      |      Task means, percentage points')
    cmap=LinearSegmentedColormap.from_list('gap',['#175a90','#f7f9fa','#a53315'],257)
    for i,(ax,mat) in enumerate(zip(axes,(summary,by_task))):
        im=ax.imshow(mat,cmap=cmap,vmin=-30,vmax=30,aspect='auto',interpolation='nearest')
        ax.set_title(('M − P = (M − A) + (A − P)','Score drop on each task  (A − P)')[i],pad=12)
        ax.spines[:].set_visible(False)
        ax.set_yticks([] if i else range(len(names)),[] if i else names)
        ax.tick_params(pad=8)
        labels=short(tasks) if i else ['M − A','A − P','M − P']
        ax.set_xticks(range(len(labels)),labels,rotation=32 if i else 0,ha='right' if i else 'center')
        for y,row in enumerate(mat):
            for x,value in enumerate(row):
                color='white' if abs(value)>17 else INK
                ax.text(x,y,f'{value:+.1f}' if abs(value)>=.05 else '0',va='center',ha='center',
                        fontsize=9.3,weight=600 if not i and x==2 else 400,color=color)
    cax=fig.add_axes([.166,.58/h,.18,.123/h])
    bar=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both')
    bar.outline.set_visible(False)
    bar.set_ticks([-30,0,30],labels=['−30','0','+30'])
    note='Orange = higher mixed score or net loss. Blue = the reverse.'
    if any(m in gaps for m in s.SUPPLEMENT):
        note+='      † Other reference'
    if any(m in gaps for m in s.EXTRA):
        note+='      * Post hoc run'
    fig.text(.38,.58/h,note,fontsize=9.5,color=MUTED)
    return fig


def first_switch(key,points,curve):
    plt = setup()
    fig,(loss,score) = plt.subplots(1,2,figsize=(11.15,5.3),width_ratios=(1.2,1))
    fig.subplots_adjust(left=.094,right=.965,top=.698,bottom=.163,wspace=.24)
    heading(fig,f'{key.upper()}    /    First task switch    /    {short([points[0]["task"]])[0]}',
            'Identical checkpoint and batches    |    Training windows cover all updates on task 2    |    Development scores use only task 2')
    for ax in (loss,score):
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=GRID,linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',pad=6)
    loss.set_title('Training CE per target token',pad=10)
    score.set_title('Task 2 score  (%)',pad=10)
    if key=='trace' and all(b['ce']>0 for b in curve):
        loss.set_yscale('log')
        loss.minorticks_off()
        loss.set_title('Training CE per target token  (log scale)',pad=10)
    for i,(p,color,marker) in enumerate(zip(points,(TEAL,ORANGE,BLUE),('o','s','^'),strict=True)):
        m = p['arm']
        piece = [b for b in curve if b['arm']==m]
        require([b['decile'] for b in piece]==list(range(1,11)),'Missing CE window')
        loss.plot(range(1,11),[b['ce'] for b in piece],color=color,label=LABELS[m],
                  marker=marker,lw=1.75,ms=5.2,markeredgecolor='white',markeredgewidth=.45)
        x = [3*i,3*i+1]
        score.plot(x,[p['A'],p['P']],color=color,lw=1.7,marker=marker,ms=6)
        for j,(pos,y) in enumerate(zip(x,(p['A'],p['P']))):
            above = (p['A']>=p['P'])==(j==0)
            score.annotate(f'{y:.2f}',(pos,y),xytext=(0,8 if above else -8),ha='center',
                           va='bottom' if above else 'top',textcoords='offset points',
                           weight=600,fontsize=9,color=color)
    loss.set_xticks(range(1,11))
    loss.set_xlabel('Training window',labelpad=7)
    score.set_xticks([0,1,3,4,6,7],['A','P']*3)
    score.set_xlabel('A = just learned      P = final',labelpad=7)
    score.margins(x=.10,y=.17)
    fig.legend(handles=loss.lines,loc='upper left',bbox_to_anchor=(.016,.845),
               ncol=3,frameon=False,handletextpad=.55)
    return fig


def write(path,body,check):
    if check:
        require(path.is_file() and path.read_bytes()==body,f'Different figure {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(body)


def export(fig,folder,slug,check):
    import matplotlib.pyplot as plt
    for ext in ('pdf','png'):
        meta = {'Creator':'LoopLoRA','CreationDate':None,'ModDate':None} if ext=='pdf' else {'Software':'LoopLoRA'}
        stream=BytesIO()
        fig.savefig(stream,format=ext,metadata=meta,dpi=160)
        write(folder/f'{slug}.{ext}',stream.getvalue(),check)
    plt.close(fig)


def generate(checked,out=r.OUT,check=False):
    count = 0
    comparison=overview_rows(checked)
    if comparison:
        write(out/'comparison.csv',r.to_csv(comparison).encode(),check)
        export(overview(comparison),out,'comparison',check)
        count += 1
    for key,arms in checked.items():
        tag,_=r.l.GROUPS[key]
        folder=out/key/'figures'
        parts=[f'# {r.TITLE[key]} · 论文图','[分数与明细](../README.md) · [完整阶段矩阵](../matrices.md)']
        def add(slug,label,description,fig):
            export(fig,folder,slug,check)
            parts.extend([f'## {label}',description+f' [矢量 PDF]({slug}.pdf)',f'![{label}]({slug}.png)'])
        if all(x in arms for x in s.EXPECTED[key] if x not in s.SUPPLEMENT or key=='trace-native'):
            add('scores','即时与终点得分',
                '圆圈为刚学完，实心菱形为终点。末列为即时减终点。混合训练只计终点。'
                '横轴显示各方法所处的局部区间。[数值](../../summary.csv)',levels(key,arms))
        gaps = r.mixed_comparisons(key,arms)
        if gaps:
            add('mixed-gaps','混合训练分差与各任务净降',
                '左侧按任务等权分解混合终点与顺序终点的差距。右侧按顺序列出每项从刚学完至终点的净降。'
                '橙色表示正差，蓝色表示负差。超过 ±30 的单元格使用色带端点，数值照常显示。'
                '[逐任务数值和降幅分布](../mixed-gaps.md)',mixed_panel(key,gaps))
        if all(x in arms for x in ('inflora','ours')):
            result = r.overlap.split(arms['ours']['cells'],arms['inflora']['cells'],draws=a.DRAWS)
            add('overlap','共同部分、独有部分与后增部分的终点分差',
                '逐轮复用减同机 InfLoRA 8。左侧是任务等权均值和提示簇配对区间，右侧为各项分差。'
                '三项相加等于终点差，色带在 ±15 分处饱和。[定义与其他对照](../overlap.md)',
                overlap_panel(key,result))
            add('tasks','逐项分解','按任务列出相对同机 InfLoRA 8 的即时学习差、保留贡献和终点差。'
                '保留贡献为两者从刚学完到终点的分数变化之差。[数值](../paired.md)',task_differences(key,arms))
            add('retention','旧任务从哪一阶段开始失分','每列以该任务刚学完时的得分为零点。行表示已训练到的阶段，'
                '列序号与行序号相同。右上角是尚未学习的任务。[数值](../matrices.md)',shifts(key,arms))
        if {'r10','tied','pooled','ours'}<=arms.keys():
            values=rank_contrasts(arms)
            write(folder/'rank.csv',r.to_csv(values).encode(),check)
            add('rank','从第二项起对齐名义秩的比较',
                '分数为各配置减同机静态 InfLoRA 10。第一个任务中对照为十维，其余为八维。'
                '保留贡献为对照净降减该配置净降。横线表示按任务分层重抽提示簇的 95% 配对区间。'
                '灰底星号为追加训练。三个面板量程独立。[数值与区间](rank.csv)',rank_panel(key,values))
        if all(m in arms for m in s.intervention.MODES):
            add('diagnostic','在同一检查点改变额外分支的生成效果',
                '左图为启用当期分支减关闭该分支，右图为按历史响应校正减原模型。每行比较刚学完的新项与所有旧项均值。'
                '[数值](../interventions.md)',effects(key,arms))
        if key!='trace-native' and (f.REPORT/f'{tag}.json.gz').exists():
            for fraction in f.FRACTIONS:
                exponent=round(-math.log10(fraction))
                add(f'forecast-{exponent}',f'一阶预测与新旧题实测，预算 $10^{{-{exponent}}}$',
                    '同一行对应同一切换。三个横轴的单位均为 nat/监督 token，正数表示交叉熵下降。'
                    '预测来自当前标定，实测来自独立的固定训练题。不同列使用各自的刻度。'
                    f'[数值](../../forecast/{tag}.md)',forecast(tag,fraction))
            if (loc.OUT/f'{tag}.json.gz').exists():
                add('locality','缩小扰动后的预测与实测',
                    '每次切换按三种方法中的最大预测降幅 c 归一化。前三幅依次连接标定预测、新题预测、'
                    '正负扰动中心差分及新题实测。最后一幅按 c 列出旧题实测，纵轴单列。'
                    '各次切换等权。正值表示交叉熵下降。'
                    '[数值与误差分解](../../forecast/locality/README.md)',locality(tag))
        if key!='trace-native' and set(f.MODES)<=arms.keys():
            add('first-switch','相同起点的训练与生成',
                '左图为第 2 项的十段训练 CE，段内按监督 token 加权。右图为第 2 项刚学完和整条任务流结束时的分数。'
                '[同一入口的五档 forecast 与原始数值](../first-switch.md)',
                first_switch(key,*r.first_switch(key,arms)))
        if 'depth_effects' in arms.get('current-off',{}):
            add('depth-effects','同一检查点上逐轮开关的作用',
                '左图是固定共享分支后当前任务和降幅最大旧任务的得分，标记按启用额外分支的轮数区分。'
                '右图是各轮的顺序平均边际贡献。[全部 16 组合和效应](../depth-effects.md)',
                depth_switches(key,arms['current-off']['depth_effects']))
        if 'switches' in arms.get('current-off',{}):
            add('switches','MeetingBank 关闭当期两维前后的得分和首步停止数',
                '上方实心圆是原模型，空心菱形为当期关掉新增两维的同一检查点，虚线为静态 InfLoRA 8。'
                '下方绿色和橙色分别为原模型和关闭版本的首步停止题数。[分差与开关矩阵](../switches.md)',
                r.stop_report.figure(arms['current-off']['switches'],arms['inflora']['cells']))
        if len(parts)>2:
            write(folder/'README.md',r.combine(*parts).encode(),check)
            count += (len(parts)-2)//3
    return count


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    print('Figure pairs',generate(r.collect(),check=args.check))
