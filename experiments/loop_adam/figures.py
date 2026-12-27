"""Scientific figures for the same-host comparisons. All panels use original pass masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from experiments.lgr.figures import header, stripes, gap_plot, GRAY, INK, GRID, BLUE, UP, DOWN
from experiments.lgr.metrics import require
from experiments.lgr.report import text
from .report import (HERE, HOSTS, MODES, cube, read, check_panels, paired, contrast_pairs,
                     select_arms, selection_options, stage_scores)

COLUMNS=('即时分差   ΔA','保留贡献   −0.9ΔF','终点分差   ΔP')


def gains(x,y):
    effects=paired(x,y)
    v,lo,hi=effects['F']
    ret=(-.9*v,-.9*hi,-.9*lo)
    require(abs(ret[0]+effects['A'][0]-effects['P'][0])<1e-9,'Incorrect decomposition')
    return [effects['A'],ret,effects['P']]


def retention_grid(x):
    """Row = old task. Column = newly learned task. Values are net changed answers."""
    require(x.shape[:2]==(10,10) and np.isin(x,[0,1]).all(),'Wrong matrix layout')
    arr=np.full((10,10),np.nan)
    for k in range(1,10):
        arr[:k,k]=(x[k,:k].astype(float)-x[k-1,:k]).sum(-1)
    require(np.nansum(arr)==float(x[-1].sum())-float(x[np.arange(10),np.arange(10)].sum()),'Lost old answers')
    return arr


def seen_scores(x):
    require(x.ndim==3 and x.shape[:2]==(10,10) and x.shape[2]>0 and np.isin(x,[0,1]).all(),
            'Wrong panel for task trajectories')
    scores=x.mean(-1).T*100
    scores[np.tril_indices(10,-1)]=np.nan
    return scores


def stage_plot(plt,panels):
    """Compare scores at task exit with scores at the current stage on the same task set."""
    modes=[m for m in MODES if 'lora-'+m in panels]
    series={arm:np.array([(r['immediate'],r['seen']) for r in stage_scores(x)]).T
            for arm,x in panels.items()}
    high=max(10.,10.*np.ceil(max(s.max() for s in series.values())/10.))
    stages=np.arange(1,11)
    fig,axes=plt.subplots(2,len(modes),figsize=(15.6,8.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.078,right=.969,bottom=.208,top=.706,wspace=.18,hspace=.30)
    header(fig,'STAGE TRAJECTORIES','刚学完时的成绩能保留到哪一阶段',
           '第 k 阶段只统计前 k 项任务。虚线取各任务刚学完时的均分，实线取当前阶段重新评测的均分。两条线使用同一批题。')
    for i,(host,caption) in enumerate(HOSTS.items()):
        for j,mode in enumerate(modes):
            ax=axes[i,j]
            a,p=series[host+'-'+mode]
            ax.set(xlim=(.65,10.35),ylim=(-2,high+2))
            ax.set_xticks([1,3,5,7,10])
            ax.set_yticks(np.arange(0,high+1,20))
            ax.tick_params(length=0,pad=6,labelsize=10)
            ax.grid(axis='y',color=GRID,lw=.8)
            ax.fill_between(stages,a,p,color=BLUE,alpha=.085,linewidth=0)
            ax.plot(stages,a,lw=1.8,ls='--',color='#995319',marker='s',ms=5.8,
                    mfc='none',mew=1.2,label='刚学完时')
            ax.plot(stages,p,lw=1.9,color=BLUE,marker='o',ms=3.9,label='当前阶段')
            if i==0:
                ax.set_title(MODES[mode],pad=11,fontsize=12.5)
            if j==0:
                ax.set_ylabel(caption+'   /   pass@1 (%)',fontsize=11.5,labelpad=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.975,.915),
               fontsize=11.5,ncol=2,frameon=False,handlelength=3)
    fig.text(.034,.098,'横轴为训练阶段，每阶段增加一项任务、25,600 个训练题次。不同阶段包含的任务不同，曲线的斜率同时受新任务难度和旧任务分数变化影响。',color=GRAY,fontsize=10.5)
    fig.text(.034,.048,'同一阶段内，虚线减实线等于旧任务的平均净遗忘乘以 (k−1)/k。第 1 阶段没有旧任务。',color=GRAY,fontsize=10.5)
    return fig


def motion_grid(panels,rows):
    """Align each within-task path with the before/after scores for that task."""
    pairs=[((r['arm'],int(r['stage'])),r) for r in rows if r['arm'] in panels]
    index=dict(pairs)
    require(len(pairs)==len(index) and set(index)=={(a,k) for a in panels for k in range(2,11)},
            'Missing or duplicate path measurements')
    ratios,gain=np.empty((2,len(panels),9))
    for i,(arm,x) in enumerate(panels.items()):
        for k in range(2,11):
            item=index[arm,k]
            a=float(x[k-1,k-1].mean())*100.
            require(float(item['immediate'])==a,'Mismatched immediate score')
            gain[i,k-2]=a-100.*float(x[k-2,k-1].mean())
            ratios[i,k-2]=float(item['relative'])
    require(np.isfinite(ratios).all() and np.all(ratios>=0),'Invalid motion ratios')
    return ratios,gain


def motion_plot(plt,panels,rows,names):
    from matplotlib.colors import LinearSegmentedColormap
    ratios,gain=motion_grid(panels,rows)
    fig,axs=plt.subplots(2,2,figsize=(15.,8.7))
    fig.subplots_adjust(left=.113,right=.965,top=.738,bottom=.19,wspace=.225,hspace=.56)
    header(fig,'UPDATE PATHS','各阶段的参数净位移与当前任务学习增益',
           '每列是新学任务的序号。D/S 小于 1 表示阶段内各对更新的内积之和为负。学习增益为刚学完的得分减学前得分。')
    neutral='#f6f7f8'
    colors=[LinearSegmentedColormap.from_list('motion',['#934d19',neutral,'#20577c']),
            LinearSegmentedColormap.from_list('gain',[DOWN,neutral,UP])]
    values=(ratios,gain)
    scales=(np.log2(np.maximum(ratios,.125))/3.,gain/100.)
    for i,(host,caption) in enumerate(HOSTS.items()):
        ids=[j for j,a in enumerate(panels) if a.startswith(host+'-')]
        labels=[MODES[list(panels)[j].split('-')[1]] for j in ids]
        for col,ax in enumerate(axs[i]):
            z=scales[col][ids]
            ax.imshow(z,cmap=colors[col],vmin=-1.,vmax=1.,interpolation='none',aspect='auto')
            for (r,c),value in np.ndenumerate(values[col][ids]):
                label=f'{value:.2f}' if col==0 else f'{value:+.1f}' if value else '0'
                rgb=np.asarray(colors[col]((z[r,c]+1.)/2.)[:3])
                linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                color='white' if linear @ [.2126,.7152,.0722]<.179 else 'black'
                ax.text(c,r,label,ha='center',va='center',fontsize=10.5,color=color)
            ax.set_xticks(range(9),range(2,11))
            ax.set_yticks(range(len(ids)),labels)
            ax.tick_params(length=0,pad=7,labelsize=10.5)
            ax.set_title(caption+'   /   '+('净位移比   D/S' if col==0 else '学习增益   (百分点)'),
                         loc='left',pad=11,fontsize=12)
    fig.text(.034,.106,'D 为首尾因子的距离，S 为各步长度平方和的平方根。左图按对数着色，0.125 以下与 8 以上用端点颜色，标值为实际比值。',color=GRAY,fontsize=10.3)
    fig.text(.034,.055,'     '.join(f'{j}  {task}' for j,task in enumerate(names[1:],2)),color=GRAY,fontsize=9.7)
    return fig


def trajectories(plt,x,y,names,host):
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,5,figsize=(15,8.6))
    fig.subplots_adjust(left=.052,right=.967,bottom=.19,top=.715,wspace=.23,hspace=1.)
    header(fig,'TASK TRAJECTORIES',f'{host}  从刚学完到终点的逐任务成绩',
           '纵轴为该任务的 pass@1（%）。横轴是训练阶段。每条线从学完该项开始，图下列出刚学完与终点的分数。')
    curves=[('跨轮重组',seen_scores(x),BLUE,'-','o'),('原生 Adam',seen_scores(y),DOWN,'--','s')]
    handles=[Line2D([],[],lw=1.8,color=c,linestyle=ls,marker=m,markersize=5,label=name)
             for name,_,c,ls,m in curves]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.972,.89),frameon=False,
               fontsize=11,ncol=2,handlelength=3)
    for i,ax in enumerate(axes.flat):
        ax.set(xlim=(.6,10.4),ylim=(-5,105))
        ax.set_title(f'{i+1:02}   '+names[i].replace('_',' '),loc='left',fontsize=11.5,pad=9)
        ax.set_xticks([1,4,7,10])
        ax.set_yticks([0,50,100])
        ax.tick_params(length=0,pad=4,labelsize=9.6,labelleft=i%5==0)
        ax.grid(axis='y',color=GRID,linewidth=.8)
        for j,(name,vals,color,ls,marker) in reversed(list(enumerate(curves))):
            ax.plot(range(1,11),vals[i],lw=1.8,ls=ls,marker=marker,ms=4.1+1.2*j,
                    mfc='none' if j else color,mew=1.2,color=color)
            at=-.275-.151*j
            ax.text(.01,at,name,color=color,fontsize=9.5,transform=ax.transAxes,va='center')
            ax.text(.99,at,f'{vals[i,i]:.2f}  →  {vals[i,-1]:.2f}',ha='right',va='center',
                    fontsize=10.2,color=color,transform=ax.transAxes)
    fig.text(.034,.038,'每个点来自相同的 256 道开发题。末项 ab 只有一个已见阶段。各面板使用相同的百分制坐标。',color=GRAY,fontsize=10.5)
    return fig


def matrix_paths(data,arms,task,start):
    from .errors import matrix_stats
    cells={(b['arm'],c['k']):c for b in data for c in b['cells']
           if b['arm'] in arms and c['task']==task and c['k']>=start}
    keys=[(arm,k) for arm in arms for k in range(start,11)]
    require(len(cells)==len(keys) and set(cells)==set(keys) and
            len({tuple(c['identity_target']) for c in cells.values()})==1,'Inconsistent matrix panels')
    stats=[matrix_stats(cells[key]) for key in keys]
    n=stats[0]['changed_target']
    require(n>0,'No matrix requiring transformation')
    return n,*(np.array([s[key] for s in stats]).reshape(len(arms),-1)
               for key in ('changed_solved','wrong_copy'))


def matrices(plt,data):
    from matplotlib.lines import Line2D
    curves=[('lora-adam','原生 Adam',DOWN,'--','s'),('lora-loop','跨轮重组',BLUE,':','o'),
            ('lora-penalty','历史正则',UP,'-','D')]
    fig,axes=plt.subplots(2,2,figsize=(14.,9.1))
    fig.subplots_adjust(left=.080,right=.962,top=.718,bottom=.157,wspace=.18,hspace=.82)
    header(fig,'MATRIX TASKS','顺序 LoRA 在必须改变输入的矩阵题上的表现',
           '横轴为训练阶段。第一行显示答对比例，第二行显示错误地原样返回输入的比例。下方列出终点题数。')
    handles=[Line2D([],[],lw=2,color=c,linestyle=ls,marker=m,markersize=5,label=name)
             for _,name,c,ls,m in curves]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.972,.91),frameon=False,
               fontsize=11,ncol=3,handlelength=3)
    for j,(task,start) in enumerate([('binary_matrix',3),('rotate_matrix',8)]):
        n,correct,copies=matrix_paths(data,[c[0] for c in curves],task,start)
        for i,values in enumerate((correct,copies)):
            ax=axes[i,j]
            ax.set_title(f"{task}   /   {n} 题     "+('答对' if i==0 else '错误原样返回'),
                         loc='left',fontsize=12,pad=10)
            ax.set(xlim=(start-.065*(10-start),10+.065*(10-start)),ylim=(-5,105))
            ax.set_xticks(range(start,11))
            ax.set_yticks([0,25,50,75,100],[f'{p}%' for p in (0,25,50,75,100)])
            ax.grid(axis='y',linewidth=.85,color=GRID)
            ax.tick_params(axis='both',length=0,pad=6,labelsize=10)
            for idx,(_,name,c,ls,m) in enumerate(curves):
                ax.plot(range(start,11),values[idx]*100./n,ls=ls,color=c,lw=2.,marker=m,
                        ms=7-idx,mfc='none' if idx<2 else c,mew=1.3)
                ax.text((.01,.36,.69)[idx],-.285,f'{name}   {values[idx,-1]} / {n}',transform=ax.transAxes,
                        fontsize=10.3,color=c)
    fig.text(.034,.038,'仅含原样返回输入会判错的开发题，分母在各阶段和三组之间相同。未列出的错误还包括其他错误矩阵和格式无效。',color=GRAY,fontsize=10.4)
    return fig


def forest(plt,panels):
    pairs=list(contrast_pairs(panels))
    data=np.array([gains(panels[arm],panels[ref]) for arm,ref in pairs])
    labels=[f"{HOSTS[h]}  /  {MODES[q]}" for _,ref in pairs for h,q in [ref.split('-')]]
    n=len(pairs)
    fig,axes=plt.subplots(1,3,figsize=(14.,7.7 if n>2 else 5.6))
    fig.subplots_adjust(left=.205,right=.946,bottom=.18,top=.696,wspace=.37)
    header(fig,'PAIRED EFFECTS','跨轮重组相对同一宿主各对照的分差',
           '每行标出宿主和参照。正值有利于跨轮重组。点为分差，线为同题配对重抽样的 95% 区间。')
    for j,(ax,title) in enumerate(zip(axes,COLUMNS,strict=True)):
        stripes(ax,labels,j==0)
        span=max(1.,np.ceil(abs(data[:,j,:]).max()*1.075))
        ax.set_xlim(-span,span)
        ax.set_yticks(np.arange(n),labels if j==0 else ['']*n)
        ax.set_xticks([-span,0,span])
        ax.axvline(0,color=GRAY,lw=1,zorder=0)
        ax.axhline(n/2-.5,color=GRAY,lw=.9)
        ax.set_title(title,fontsize=13,pad=13)
        for i,(v,lo,hi) in enumerate(data[:,j,:]):
            color=UP if v>0 else DOWN if v<0 else GRAY
            ax.plot([lo,hi],[i,i],lw=2.2,color=color)
            ax.scatter(v,i,s=39,color=color,marker='o' if i<n//2 else 'D',zorder=5)
            ax.text(1.04,i,f'{v:+.2f}',color=color,va='center',transform=ax.get_yaxis_transform(),
                    weight='bold' if j==2 else 'normal')
    fig.text(.034,.049,'单位为百分点。各列使用独立横轴。即时分差与保留贡献之和等于终点分差。区间只衡量开发题抽样变异。',color=GRAY,fontsize=10.5)
    return fig


def old_by_stage(plt,panels,names):
    from matplotlib.colors import LinearSegmentedColormap
    grids={}
    for h in HOSTS:
        a,b=(retention_grid(panels[f'{h}-{m}']) for m in ('loop','adam'))
        grids[h]=a-b
    fig,axes=plt.subplots(1,2,figsize=(14.1,8.4))
    fig.subplots_adjust(left=.173,right=.968,bottom=.169,top=.724,wspace=.116)
    header(fig,'RETAINED ANSWERS','每次任务切换后，旧题答对数的变化差',
           '行是旧任务，列是新学任务。格内为跨轮组的净新增答对数减同一宿主 Adam 的净新增答对数。最下行汇总各列。')
    span=max(1.,*(np.nanmax(abs(a)) for a in grids.values()))
    cmap=LinearSegmentedColormap.from_list('response',[DOWN,'#f1f5f7',UP])
    for index,((h,name),ax) in enumerate(zip(HOSTS.items(),axes,strict=True)):
        matrix=grids[h][:9,1:]
        ax.imshow(matrix,interpolation='none',aspect='auto',vmin=-span,vmax=span,cmap=cmap)
        for i,j in zip(*np.where(np.isfinite(matrix))):
            v=matrix[i,j]
            ax.text(j,i,str(int(v)) if v<=0 else f'+{v:.0f}',ha='center',va='center',fontsize=10.5,
                    color='white' if abs(v)>.7*span else INK)
        for k,total in enumerate(np.nansum(matrix,axis=0)):
            ax.text(k,9.2,f'{total:+.0f}' if total else '0',ha='center',va='center',weight='bold',
                    fontsize=10.5,color=UP if total>0 else DOWN if total<0 else GRAY)
        ax.axhline(8.68,color=GRID,lw=1.)
        ax.set_ylim(9.75,-.5)
        ax.set_title(name,fontsize=13,pad=12)
        labs=[f'{i:02}  {n.replace("_"," ")}' for i,n in enumerate(names[:9],1)]+['合计']
        ax.set_yticks([*range(9),9.2],labs if not index else ['']*10)
        ax.set_xticks(range(9),[f'{i:02}' for i in range(2,11)])
        ax.tick_params(axis='both',length=0,labelsize=10.6,pad=6)
    fig.text(.034,.073,'净新增答对数为本阶段新答对减失答。正数表示跨轮组增幅更大或降幅更小，也可能两组都在下降。两个面板颜色尺度相同。',fontsize=10.5,color=GRAY)
    fig.text(.034,.037,'每格对应同一旧任务的 256 道开发题。所有单元格的总和乘以 100 / 2,560，得到该宿主的保留贡献（百分点）。',fontsize=10.5,color=GRAY)
    return fig


def cumulative_grid(panels,rows,names,host):
    """Align normalized response reduction with the net number of old answers gained."""
    native,loop=(panels[host+'-'+m] for m in ('adam','loop'))
    require(native.shape==loop.shape and native.shape[:2]==(10,10) and native.ndim==3
            and native.shape[2]>0 and len(names)==10,'Invalid history panel')
    delta=loop.sum(axis=-1,dtype=np.int64)-native.sum(axis=-1,dtype=np.int64)
    reductions=np.full((9,9),np.nan)
    net=np.full_like(reductions,np.nan)
    for row in rows:
        if row['host']!=host:
            continue
        k,j=int(row['stage']),int(row['anchor'])
        require(1<=j<k<=10 and names[j-1]==row['task'] and np.isnan(net[j-1,k-2]),
                'Wrong old task or duplicate response')
        a,b=float(row['adam_relative']),float(row['loop_relative'])
        change=delta[k-1,j-1]-delta[j-1,j-1]
        require(np.isfinite([a,b]).all() and min(a,b)>=0 and
                abs(a-b-float(row['drift_reduction']))<1e-10 and
                abs(100*change/native.shape[2]-float(row['retention_gain']))<1e-10,
                'Response or retention does not match the plotted comparison')
        reductions[j-1,k-2]=100*(a-b)
        net[j-1,k-2]=change
    require(np.isfinite(net).sum()==45,'Incomplete history grid')
    return reductions,net


def cumulative_plot(plt,panels,rows,names):
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(2,2,figsize=(15.,10.8))
    fig.subplots_adjust(left=.15,right=.965,top=.745,bottom=.138,wspace=.15,hspace=.32)
    header(fig,'HISTORICAL RESPONSE','旧任务上的响应偏移与答对题数',
           '跨轮重组相对同一宿主的 Adam。每行是一个已学任务，每列是结束的训练阶段。绿色为正，棕色为负，灰色为零。')
    cmap=ListedColormap(['#f8dfd4','#eef1f4','#d1ede6'])
    for i,(host,caption) in enumerate(HOSTS.items()):
        drift,net=cumulative_grid(panels,rows,names,host)
        for col,values in enumerate((drift,net)):
            ax=axes[i,col]
            ax.imshow(np.sign(values),cmap=cmap,vmin=-1.,vmax=1.,interpolation='none',aspect='auto')
            for (r,c),v in np.ndenumerate(values):
                if not np.isfinite(v):
                    continue
                label=f'{v:+.{1+i}f}' if col==0 else f'{v:+.0f}'
                if v==0:
                    label='0'
                elif col==0 and abs(v)<.05/(10**i):
                    label=f'{v:+.1g}'
                ax.text(c,r,label,ha='center',va='center',fontsize=10.5,color=INK)
            ax.set_title(caption+'   /   '+('相对响应偏移减少   (百分点)' if not col else '旧题净保留增加   (题)'),
                         loc='left',pad=11,fontsize=12)
            ax.set_xticks(range(9),range(2,11))
            ids=[f'{j}   {name}' for j,name in enumerate(names[:-1],1)] if not col else range(1,10)
            ax.set_yticks(range(9),ids)
            ax.set_xticks(np.arange(.5,8.9),minor=True)
            ax.set_yticks(np.arange(.5,8.9),minor=True)
            ax.grid(which='minor',color='white',linewidth=1)
            ax.tick_params(which='minor',length=0)
            ax.tick_params(length=0,pad=7,labelsize=10.5)
    fig.text(.034,.063,'左图是 Adam 减跨轮，两者的输入和归一化分母相同。右图先算各组相对刚学完时的答对数变化，再取跨轮减 Adam。',color=GRAY,fontsize=10.5)
    fig.text(.034,.032,'每任务 256 道开发题。空白表示尚未进入后续训练。颜色只区分符号。',color=GRAY,fontsize=10.5)
    return fig


def neighbor_cosines(steps):
    ids=np.array([r['g'] for r in steps])
    require(len(ids)>1 and np.all(np.diff(ids)==1),'Missing neighboring step')
    def angles(key,product):
        size=np.array([q[key] for q in steps],dtype=float)
        require(np.isfinite(size).all() and (size>0).all() and steps[0][product] is None,
                'Invalid replay interval')
        cos=np.array([q[product] for q in steps[1:]])/(size[:-1]*size[1:])
        require(np.isfinite(cos).all() and (abs(cos)<=1+1e-10).all(),'Invalid adjacent angle')
        return cos
    return angles('length','prev'),angles('adam','prev_adam')


def neighbor_plot(plt,records,rows):
    from matplotlib.colors import LinearSegmentedColormap
    from . import adjacent
    from .transfer_report import sha
    table={r['arm']:r for r in rows}
    require(len(rows)==6 and set(table)==set(adjacent.ARMS),'Incomplete adjacent-step report')
    fig,axes=plt.subplots(2,1,figsize=(14.8,8.5))
    fig.subplots_adjust(left=.168,right=.78,top=.738,bottom=.19,hspace=.45)
    header(fig,'NEIGHBORING STEPS','末项最后 400 步，连续两次更新的夹角',
           '每列是相邻两步的余弦值。提议取每步转向前的 Adam 增量，实际取写回后的增量。每种方法的提议和实际沿同一条轨迹取值。')
    cmap=LinearSegmentedColormap.from_list('neighbor',[DOWN,'#f4f5f8',BLUE])
    for (host,title),ax in zip(HOSTS.items(),axes,strict=True):
        bands=[]
        names=[]
        for mode in ('adam','loop','global'):
            arm=f'{host}-{mode}'
            replay=read(records/f'adjacent-{arm}.json.gz')
            adjacent.check_receipt(replay)
            require(replay['arm']==arm and replay['program']==sha(HERE/'adjacent_replay.py') and
                    replay['steps'][0]['g']==adjacent.START+1 and replay['steps'][-1]['g']==adjacent.END,
                    'Different replay source')
            actual,native=neighbor_cosines(replay['steps'])
            for values,prefix in ((actual,''),(native,'adam_')):
                require(int(np.sum(values<0))==int(table[arm][prefix+'negative']) and
                        abs(np.median(values)-float(table[arm][prefix+'median']))<1.e-10,
                        'Adjacent measurements disagree with the table')
            if mode=='adam':
                require(np.allclose(actual,native,rtol=0,atol=1e-10),'Native path changed')
                names.append('原生 Adam')
                bands.append(actual)
            else:
                names.extend([MODES[mode]+'    提议',MODES[mode]+'    实际'])
                bands.extend([native,actual])
        heat=ax.imshow(np.asarray(bands),vmin=-1,vmax=1,cmap=cmap,aspect='auto',
                       extent=[adjacent.START+1.5,adjacent.END+.5,4.5,-.5],interpolation='none')
        ax.set_title(title,loc='left',pad=10,fontsize=12)
        ax.set_xticks([15602,15700,15800,15900,16000])
        ax.set_yticks(range(5),names)
        ax.tick_params(length=0,pad=7,labelsize=10)
        for y in range(4):
            ax.axhline(y+.5,color='white',lw=3.4 if y in (0,2) else 1.1)
        for x,name in [(1.075,'余弦中位数'),(1.21,'夹角 > 90°')]:
            ax.text(x,1.065,name,ha='center',transform=ax.transAxes,fontsize=10.5,color=GRAY)
        for y,v in enumerate(bands):
            ax.text(1.075,y,f'{np.median(v):+.3f}',ha='center',va='center',
                    transform=ax.get_yaxis_transform(),color=INK,fontsize=11)
            ax.text(1.21,y,f'{int(np.sum(v<0))} / 399',ha='center',va='center',
                    transform=ax.get_yaxis_transform(),color=INK,fontsize=11)
    colorbar=fig.colorbar(heat,cax=fig.add_axes([.168,.09,.28,.014]),orientation='horizontal',
                         ticks=[-1,-.5,0,.5,1])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0,labelsize=9.5)
    fig.text(.485,.088,'横轴为后一步的步号。负内积表示夹角大于 90°。',fontsize=10.5,color=GRAY)
    return fig


def response_curves(rows,host):
    items=[r for r in rows if r['host']==host and int(r['stage'])==10]
    y={(int(r['anchor'] or 0),r['source']):100*float(r['reduction']) for r in items}
    require(len(items)==len(y)==40 and set(y)=={(i,s) for i in range(10)
            for s in ('loop','adam','pooled','frozen')} and np.isfinite(list(y.values())).all(),
            'Incomplete source sensitivity table')
    slopes=np.asarray([[y[i,'loop'],y[i,'adam']] for i in range(10)])
    require(np.allclose(slopes.mean(1),[y[i,'pooled'] for i in range(10)],rtol=0,atol=1.e-9),
            'Inconsistent pooled measurement')
    return slopes,y[0,'frozen']


def sources_plot(plt,rows):
    from .input_sources import crossing
    fig,axes=plt.subplots(1,2,figsize=(14.4,7.5))
    fig.subplots_adjust(left=.071,right=.96,top=.70,bottom=.25,wspace=.19)
    header(fig,'INPUT SOURCE','终点响应偏移差随历史输入来源的变化',
           '纵轴为 Adam 偏移减跨轮偏移，单位为百分点。正值表示跨轮偏移更小。蓝线按九项的能量总和归一化，灰线为单项结果。')
    for (host,name),ax in zip(HOSTS.items(),axes,strict=True):
        lines,base=response_curves(rows,host)
        start,end=lines[0]
        p=crossing(end,start)
        ax.set_title(f'{name}      冻结底座输入单独测量  {base:+.3f}',fontsize=12,loc='left',pad=15)
        ax.grid(axis='y',color=GRID,lw=.7)
        ax.axhline(0,color=GRAY,lw=1.)
        ax.plot([0,1],lines[1:].T,lw=1.35,color='#afbdc9')
        ax.plot([0,.5,1],[start,(start+end)/2,end],lw=2.6,color=BLUE,marker='o',ms=6)
        for x,v,side in [(0,start,'right'),(1,end,'left')]:
            ax.annotate(f'{v:+.2f}',(x,v),xytext=(-8 if x==0 else 8,0),
                        textcoords='offset points',ha=side,va='center',color=BLUE,fontsize=11)
        ax.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
        ax.set_xlabel('Adam 组输入二阶矩的权重',labelpad=11)
        ax.set_xlim(-.18,1.18)
        ax.margins(y=.09)
        if p is not None:
            ax.scatter([p],[0],s=35,c=INK,zorder=5)
            ax.annotate(f'两组相等   {p:.1%}',(p,0),xytext=(.68,.87),textcoords='axes fraction',
                        ha='center',fontsize=10.5,color=INK,arrowprops=dict(arrowstyle='-',color=INK,lw=.9))
        ax.tick_params(length=0,pad=7)
    fig.text(.034,.091,'0% 只用跨轮组的历史输入，100% 只用 Adam 组的历史输入。其余位置按比例混合输入二阶矩，保持退出能量分母不变。',color=GRAY,fontsize=10.5)
    fig.text(.034,.044,'两种宿主的纵轴刻度不同。各条线表示固定权重下的解析插值，生成分数保持不变。',color=GRAY,fontsize=10.5)
    return fig


def transfer_plot(plt,rows):
    fig,axes=plt.subplots(1,2,figsize=(13.6,7.8))
    fig.subplots_adjust(left=.08,right=.969,bottom=.24,top=.724,wspace=.18)
    header(fig,'FROZEN STATES','同一状态下，真实一步更新后的新旧题损失差',
           '参照为当前状态的 Adam。正值表示该方向降低了独立开发题损失。每种宿主沿跨轮轨迹取 27 个状态。')
    for (host,title),ax in zip(HOSTS.items(),axes,strict=True):
        group=[r for r in rows if r['arm']==host+'-loop']
        require(len(group)==27 and len({r['step'] for r in group})==27,'Missing diagnostic states')
        ax.set_title(title,pad=14,fontsize=13)
        ax.axvline(0,color=GRAY,lw=1)
        ax.axhline(0,color=GRAY,lw=1)
        ax.grid(color=GRID,lw=.68)
        for mode,style,name,color in [('global_free','^','全空间自选幅度',GRAY),('loop','o','跨轮重组',BLUE)]:
            x,y=np.array([[float(r[mode+'_'+s]) for r in group] for s in ('new','old')])*10000.
            both=int(np.sum((x>0)&(y>0)))
            ax.scatter(x,y,s=44,c=color,alpha=.76,marker=style,label=f'{name}   双降 {both} / 27')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,fontsize=10)
        ax.set_xlabel('新题损失下降',labelpad=9)
        ax.set_ylabel('旧题损失下降',labelpad=7)
        ax.tick_params(axis='both',length=0,pad=6)
    fig.text(.034,.045,'单位为 10⁻⁴ nat/token。各面板按数值范围独立标度。旧任务等权，右上象限表示新旧题的损失都下降。回退到 Adam 的点重合于原点。',fontsize=10.5,color=GRAY)
    return fig


def run(records=HERE/'records',report=HERE/'report',primary=False,controls=None):
    from experiments.long_training_retention.figures import setup,save
    plt=setup()
    arms=select_arms(primary,controls)
    data=[read(records/(a+'.json.gz')) for a in arms]
    check_panels(data)
    names=data[0]['tasks']
    panels={rec['arm']:cube(rec) for rec in data}
    dst=report/'figures'
    pages=['# Ouro × CRG 256k　优化器实验图','[结果汇总](../README.md) · [配对分差](../paired.md) · [旧题保留](../retention.md)']
    def emit(fig,key,title):
        save(plt,fig,dst,key)
        pages.append(f'## {title}\n\n[矢量 PDF]({key}.pdf)\n\n![{title}]({key}.png)')
    if len(panels)>4:
        main={a:panels[a] for a in select_arms(primary=True)}
        emit(forest(plt,main),'primary','跨轮重组相对原生 Adam 的分差')
    emit(forest(plt,panels),'contrasts','同一宿主下的即时、保留和终点分差')
    emit(stage_plot(plt,panels),'stages','各阶段刚学完时的均分与已见任务均分')
    if (report/'motion.csv').is_file():
        with (report/'motion.csv').open() as f:
            rows=list(csv.DictReader(f))
        if rows and 'immediate' in rows[0]:
            emit(motion_plot(plt,panels,rows,names),'motion','参数净位移与当前任务学习增益')
    for h,name in HOSTS.items():
        a,b=(panels[h+'-'+q] for q in ('loop','adam'))
        emit(gap_plot(plt,a,b,names,name+' 跨轮重组','原生 Adam'),'tasks-'+h,name+' 的逐项终点分差来源')
        emit(trajectories(plt,a,b,names,name),'scores-'+h,name+' 各任务刚学完以后的阶段分数')
    emit(old_by_stage(plt,panels,names),'transitions','每次任务切换的旧题变化')
    if 'lora-penalty' in panels:
        emit(matrices(plt,data),'matrices','顺序 LoRA 在需要变换输入的矩阵题上的答对与错误原样返回')
    if (report/'transfer-states.csv').exists():
        with (report/'transfer-states.csv').open() as f:
            emit(transfer_plot(plt,list(csv.DictReader(f))),'transfer','同状态下的单步开发题损失')
    if (report/'cumulative-tasks.csv').exists():
        with (report/'cumulative-tasks.csv').open() as f:
            emit(cumulative_plot(plt,panels,list(csv.DictReader(f)),names),'cumulative',
                 '旧任务的累计响应偏移与净保留')
    if (report/'input-sources.csv').exists():
        with (report/'input-sources.csv').open() as f:
            emit(sources_plot(plt,list(csv.DictReader(f))),'input-sources','改变历史输入来源后的终点响应偏移差')
    if (report/'adjacent.csv').exists() and 'lora-global' in panels:
        with (report/'adjacent.csv').open() as f:
            emit(neighbor_plot(plt,records,list(csv.DictReader(f))),'adjacent','末项最后 400 步的相邻更新夹角')
    text(dst/'README.md',pages)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--records',type=Path,default=HERE/'records')
    cli.add_argument('--report',type=Path,default=HERE/'report')
    selection_options(cli)
    run(**vars(cli.parse_args()))
