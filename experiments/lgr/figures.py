"""Static, paper-ready views from the checked pass indicators and window summaries."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from . import metrics as m
from .report import HERE, METHODS, label

INK,GRAY,GRID = '#102e41','#476276','#dbe5eb'
UP,DOWN,BLUE,SOFT = '#007361','#b24327','#235a9b','#edf3f7'


def gaps(x,y):
    """P gap = A gap + retention contribution, including a zero retention term on item 10."""
    diff=x-y
    m.require(diff.shape[:2]==(10,10) and np.isfinite(diff).all(), "Need complete paired trajectories")
    current=100*diff[np.arange(10),np.arange(10)].mean(-1)
    final=100*diff[-1].mean(-1)
    result=np.stack([current,final-current,final],axis=1)
    return np.vstack([result,result.mean(0)])


def after_exit(x):
    change=100*(x-x[np.arange(10),np.arange(10)][None,:,:]).mean(-1)
    change[np.triu_indices(10)]=np.nan
    return change


def header(fig,section,title,subtitle):
    fig.text(.034,.945,section,weight='bold',color=BLUE,fontsize=11)
    fig.text(.966,.945,'OURO-1.4B   /   CRG    ·    256k    ·    SEED 101',ha='right',fontsize=10,color=GRAY)
    fig.text(.034,.875,title,fontsize=20,color=INK)
    fig.text(.034,.824,subtitle,fontsize=11,color=GRAY)


def stripes(ax, labels, show):
    n=len(labels)
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(range(n),labels if show else ['']*n)
    for i in range(n):
        if i%2==0:
            ax.axhspan(i-.5,i+.5,color=SOFT,linewidth=0,zorder=-5)
    ax.tick_params(axis='y',length=0,pad=9,labelcolor=INK,labelsize=11)
    ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
    ax.grid(axis='x',color=GRID,lw=.7)


def gap_plot(plt,x,ref,names,method,alt):
    matrix=gaps(x,ref)
    tasks=[f'{i:02}   {t.replace("_"," ")}' for i,t in enumerate(names,1)]+['十项均值']
    limit=max(1.,np.ceil(np.max(np.abs(matrix))*1.1))
    fig,axes=plt.subplots(1,3,figsize=(13.2,7.9))
    fig.subplots_adjust(left=.198,right=.927,bottom=.145,top=.704,wspace=.39)
    header(fig,'TASK DECOMPOSITION',f'{method} 相对 {alt} 的终点分差',
           '逐项按同一批 256 道开发题计算。即时分差与保留贡献相加，得到终点分差。三个面板共用横轴尺度。')
    for j,(ax,title) in enumerate(zip(axes,['即时分差   ΔA','保留贡献   ΔP − ΔA','终点分差   ΔP'])):
        stripes(ax,tasks,j==0)
        ax.set_xlim(-limit,limit)
        ax.set_title(title,pad=15,fontsize=13)
        ax.set_xticks([-limit,0,limit])
        ax.axvline(0,lw=1,color=GRAY)
        ax.axhline(9.5,lw=1,color=GRAY)
        for i,v in enumerate(matrix[:,j]):
            col=UP if v>0 else DOWN if v<0 else GRAY
            if v:
                ax.barh(i,v,height=.42,color=col)
            ax.text(1.04,i,f'{v:+.2f}' if v else '0.00',color=col,fontsize=10.5,va='center',
                    weight='bold' if i==10 else 'normal',transform=ax.get_yaxis_transform())
    fig.text(.034,.054,'单位为百分点。保留贡献为正表示相比对照少遗忘或有更多后续增益。末任务贡献记为零，因此十项平均保留贡献为 −0.9ΔF。',color=GRAY,fontsize=10.5)
    return fig


def fork_plot(plt,panels):
    order=[k for k in panels if k.startswith('fork-')]+['inflora']
    rows=[m.switch(panels[k]) for k in order]
    fig,axes=plt.subplots(1,3,figsize=(13.8,6.7),gridspec_kw={'width_ratios':[1.02,1.3,1.05]})
    fig.subplots_adjust(left=.184,right=.915,bottom=.17,top=.67,wspace=.39)
    x=panels['inflora']
    header(fig,'MATCHED CHECKPOINT   /   8 → 9','同一模型学习 string manipulation 后的新旧题表现',
           f'入口为 InfLoRA 第八阶段，旧题平均 {100*x[7,:8].mean():.2f} 分，新题 {100*x[7,8].mean():.2f} 分。各组均更新 1,600 步。')
    titles=['第九项得分','前八项平均变化','失答   /   新答对']
    for j,(ax,title) in enumerate(zip(axes,titles)):
        stripes(ax,[label(k) for k in order],j==0)
        ax.set_title(title,pad=16,fontsize=13)
        ax.axhline(len(order)-1.5,color=GRAY,lw=1)
        if j==0:
            ax.set_xlim(0,100)
            ax.set_xticks([0,25,50,75,100])
            ax.axvline(rows[-1]['new'],ls='--',color=GRAY,lw=1)
        elif j==1:
            vs=[r['old_delta'] for r in rows]
            ax.set_xlim(min(-.5,min(vs)*1.14),max(.5,max(vs)*1.14))
            ax.axvline(0,color=GRAY,lw=1)
        else:
            ax.set_xlim(-max(r['lost'] for r in rows)*1.08,max(r['won'] for r in rows)*1.08)
            ax.axvline(0,color=GRAY,lw=1)
        for i,r in enumerate(rows):
            if j==0:
                local=f"{r['new']:.2f}"
                ax.barh(i,r['new'],height=.37,color=BLUE if i==0 else '#6e8ea9')
            elif j==1:
                v=r['old_delta']
                local=f'{v:+.2f}'
                ax.scatter([v],[i],s=53,color=UP if v>=0 else DOWN,zorder=3)
            else:
                local=f"{r['lost']} / {r['won']}"
                ax.barh(i,-r['lost'],height=.37,color=DOWN)
                ax.barh(i,r['won'],height=.37,color=UP)
            ax.text(1.04,i,local,transform=ax.get_yaxis_transform(),va='center',color=INK,fontsize=10.5)
    fig.text(.034,.064,'左图虚线为原 InfLoRA 的第九项得分。中图相对进入第九项时的旧题均分，单位为百分点。右图按题数计，左侧为失答，右侧为新答对。',color=GRAY,fontsize=10.3)
    return fig


def history_plot(plt,panels,names):
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    selected=['stream-loop','inflora']
    change=[after_exit(panels[k]) for k in selected]
    limit=max(5.,max(np.nanmax(np.abs(d)) for d in change))
    norm=SymLogNorm(linthresh=1.,vmin=-limit,vmax=limit,base=10)
    cmap=LinearSegmentedColormap.from_list("change",[DOWN,"#f5f7f9",UP])
    fig,axes=plt.subplots(1,2,figsize=(14,7.4))
    fig.subplots_adjust(left=.172,right=.96,bottom=.165,top=.69,wspace=.14)
    header(fig,'AFTER EACH TASK','旧任务在后续训练中的变化',
           '每格减去该任务刚学完时的得分，按百分点计。横轴为训练阶段，纵轴为旧任务。颜色共用对称对数刻度，零点附近为线性。')
    for idx,(ax,d,k) in enumerate(zip(axes,change,selected)):
        ax.set_title(label(k),fontsize=13,pad=13)
        v=d[1:,:9].T
        ax.imshow(v,cmap=cmap,norm=norm,aspect='auto')
        ax.set_xticks(range(9),[str(i) for i in range(2,11)])
        ax.set_yticks(range(9),[f"{i+1:02}   {s.replace('_',' ')}" for i,s in enumerate(names[:9])] if idx==0 else ['']*9)
        ax.tick_params(length=0,pad=8,labelsize=10.5,labelcolor=INK)
        for i,j in zip(*np.where(np.isfinite(v))):
            val=v[i,j]
            rgba=cmap(norm(val))
            on_dark=np.dot(rgba[:3],[.2126,.7152,.0722])<.54
            ax.text(j,i,f'{val:+.1f}' if val else '0',va='center',ha='center',fontsize=10.2,
                    color='white' if on_dark else INK)
    fig.text(.034,.05,'红色为相对即时分下降，绿色为上升。空白处还未进入后续训练。第十项 ab 没有后续阶段。',color=GRAY,fontsize=10.5)
    return fig


def finite_plot(plt,rows):
    fig,axes=plt.subplots(1,2,figsize=(13.4,6.5))
    fig.subplots_adjust(left=.103,right=.95,bottom=.20,top=.67,wspace=.32)
    header(fig,'SINGLE-STEP REPLAY','同一状态下，按轮拆分相对合并方向的变化',
           '四个窗口各 16 个状态。横轴为按轮搜索增加的局部预测收益，纵轴为相同提议在完整前向中的交叉熵下降量之差。')
    by_step={(int(r['g']),r['arm']):r for r in rows}
    steps=sorted({k for k,_ in by_step})
    m.require(len(steps)==64,"Require four complete replay windows")
    def delta(k):
        return 1000*np.array([float(by_step[g,'loop'][k])-float(by_step[g,'tied'][k]) for g in steps])
    pred=delta('gain')
    for ax,key,title in zip(axes,['actual','new_dev'],['同批训练题','独立开发题']):
        actual=delta(key)
        ax.set_title(title,pad=12)
        ax.axhline(0,color=GRAY,lw=1)
        ax.grid(axis='x',color=GRID)
        ax.set_xlabel('局部预测增量',labelpad=7)
        ax.set_ylabel('实测增量',labelpad=5)
        for mask,mark,col in ((actual>0,'o',UP),(actual<0,'v',DOWN),(actual==0,'s',GRAY)):
            ax.scatter(pred[mask],actual[mask],marker=mark,s=32,color=col,alpha=.83,linewidths=0)
        ax.text(.99,.968,f'均值 {actual.mean():+.3f}',transform=ax.transAxes,ha='right',va='top',
                bbox=dict(facecolor='white',edgecolor='none',alpha=.92,pad=2.),color=INK,fontsize=10)
    fig.text(.034,.049,'单位为千分之一 nat。正值表示按轮拆分的提议下降更多，负值表示合并方向下降更多。使用缩步前的提议。两图纵轴范围不同。',color=GRAY,fontsize=10.3)
    return fig


def comparison(plt,rows):
    keep = ['tied','sample','replay','loop-sep','plain','inflora','fisher','serial']
    vals = {(r['pair'],r['metric']):r for r in rows if r['scope']=='stream'}
    controls = [k for k in keep if ('loop - '+k,'P') in vals]
    fig,axes=plt.subplots(1,3,figsize=(13.8,max(5.5,3.35+.58*len(controls))))
    fig.subplots_adjust(left=.185,right=.936,bottom=.18,top=.67,wspace=.44)
    header(fig,'PAIRED DIFFERENCES','LGR 与其他顺序训练方法的配对分差',
           '点为开发集分差，横线为按任务分层的逐题配对自举 95% 区间。正值均朝向 LGR 得分更高或净遗忘更少。')
    for j,(ax,key,title) in enumerate(zip(axes,['A','F','P'],['即时分差   ΔA','旧项保留   −ΔF','终点分差   ΔP'])):
        stripes(ax,[label(k) for k in controls],j==0)
        ax.set_title(title,pad=12,fontsize=12.5)
        ax.axvline(0,color=GRAY,lw=.9)
        ax.locator_params(axis='x',nbins=5)
        for i,k in enumerate(controls):
            record=vals['loop - '+k,key]
            value,lo,hi=[float(record[v]) for v in ('delta','lo','hi')]
            if key=='F':
                value,lo,hi=-value,-hi,-lo
            color=UP if lo>0 else DOWN if hi<0 else GRAY
            ax.plot([lo,hi],[i,i],color=color,lw=2)
            ax.scatter([value],[i],s=37,color=color,zorder=3)
            ax.text(1.04,i,f'{value:+.2f}',va='center',transform=ax.get_yaxis_transform(),fontsize=10.7,color=color)
    fig.text(.034,.055,'单位为百分点，横轴范围因指标而异。即时与终点平均十项，旧项保留平均前九项。区间只包含题目抽样变动，未包含训练种子与任务顺序的变化。',color=GRAY,fontsize=10.2)
    return fig


def pressure_data(records,counts,trajectory=None):
    changes={r['task']:int(r['won'])-int(r['lost']) for r in counts if r['method']=='fork-loop'}
    values=[(r['task'],float(r['old8']),float(r['share']),changes[r['task']]) for r in records]
    m.require(len({r[0] for r in values})==len(values)==8 and abs(sum(r[2] for r in values)-100)<1.e-6
              and all(abs(a+100*net/256-float(r['old9']))<1.e-8
                      for (_,a,_,net),r in zip(values,records,strict=True)), 'Old task mismatch')
    if trajectory is None:
        return values
    shares={r['task']:float(r['share']) for r in trajectory}
    m.require(len(trajectory)==8 and set(shares)=={v[0] for v in values}
              and abs(sum(shares.values())-100)<1.e-6,'Different trajectory')
    return [(task,a,s,shares[task],net) for task,a,s,net in values]


def pressure_plot(plt,values):
    complete=len(values[0])==5
    titles=['入口 pass@1   (%)','贡献   64 步   (%)']
    if complete:
        titles.append('贡献   1,600 步   (%)')
    titles.append('净增答对题数   /   256')
    fig,axes=plt.subplots(1,len(titles),figsize=(15.4 if complete else 13.4,6.6))
    fig.subplots_adjust(left=.177 if complete else .20,right=.949,bottom=.185,top=.69,wspace=.45)
    header(fig,'LGR   /   OLD TASKS','旧任务约束对单步优化的影响和开发集答对题数的变化',
           '从同一个第八阶段模型学习第九项。每个更新枚举旧题约束的 256 个子集。64 步来自四个窗口，每个窗口 16 步。')
    labels=[f'{i:02}   {t.replace("_"," ")}' for i,(t,*_) in enumerate(values,1)]
    for j,(ax,title) in enumerate(zip(axes,titles,strict=True)):
        stripes(ax,labels,j==0)
        ax.set_title(title,pad=16,fontsize=12.4)
        last=j==len(axes)-1
        if not last:
            ax.set_xlim(0,100 if not j else max(50.,max(max(r[2:-1]) for r in values)*1.02))
        else:
            delta=[r[-1] for r in values]
            ax.set_xlim(min(-2,1.08*min(delta)),max(2,1.08*max(delta)))
            ax.axvline(0,color=INK,lw=.9)
        ax.locator_params(axis='x',nbins=5)
        for i,r in enumerate(values):
            v=r[j+1]
            color=(UP if v>0 else DOWN if v<0 else GRAY) if last else (BLUE if j==len(axes)-2 else '#537992')
            ax.barh(i,v,height=.4,color=color)
            display=f'{v:.2f}' if not last else f'{v:+d}' if v else '0'
            ax.text(1.04,i,display,transform=ax.get_yaxis_transform(),va='center',color=INK,fontsize=10.6)
    fig.text(.034,.059,'约束贡献按各项 Shapley 值分配局部目标的减少量。净增答对题数来自完整的 1,600 步更新，负数表示净失答。',color=GRAY,fontsize=10.4)
    return fig


def memory_data(fork,layout,stream):
    """Compare task means, preserving the different sampling frames at stages 9 and 10."""
    from .stream_memory import METHODS as retained
    by_method={r['method']:r for r in layout}
    by_group={(scope,r['method'],r['panel']):r for scope,items in enumerate([fork,stream]) for r in items}
    m.require(len(by_method)==len(layout) and len(by_group)==len(fork)+len(stream),
              'Duplicate coverage row')
    def read(scope,name,panel,n):
        row=by_group.get((scope,name,panel))
        m.require(row is not None and int(row['n'])==n,'Coverage population mismatch')
        return float(row['mean1'])
    common,full=[],[]
    for name in retained:
        other=name.replace('stream-','fork-')
        matched=by_method.get(other)
        m.require(matched is not None and abs(read(0,other,'cached',256)-float(matched['mean8']))<1.e-10,
                  'Cache batch layout and coverage refer to different items')
        common.append([float(matched['mean12']),read(0,other,'other',12544),read(0,other,'dev',2048)])
        full.append([read(1,name,'active',256),read(1,name,'never',13678),read(1,name,'dev',2304)])
    data=np.array([common,full])
    m.require(np.isfinite(data).all() and data.min()>=0 and data.max()<8.00001, 'Invalid distance')
    return [label(name) for name in retained],data


def memory_plot(plt,names,data):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    fig,axes=plt.subplots(1,2,figsize=(13.6,6.8))
    fig.subplots_adjust(left=.147,right=.963,bottom=.204,top=.607,wspace=.122)
    header(fig,'OLD TASKS   /   REFERENCE PREFIX','旧题的终点预测距离',
           '对每道题比较原任务刚学完和终点的输出分布。沿参考答案前缀计算距离 R，对各旧任务等权平均。两图颜色刻度相同。')
    cmap=LinearSegmentedColormap.from_list('distance',['#f3f8fb','#a0c6df','#3071a6','#0d334d'])
    norm=Normalize(vmin=0,vmax=max(.1,np.ceil(10*data.max())/10))
    titles=['同一第八阶段模型更新一项  ·  前八项','各自训练到第十项  ·  前九项']
    columns=[['缓存  256','其余训练  12,544','开发  2,048'],
             ['缓存  256','从未入缓存  13,678','开发  2,304']]
    for k,(ax,values) in enumerate(zip(axes,data,strict=True)):
        ax.set_title(titles[k],pad=16,fontsize=13)
        sm=ax.imshow(values,cmap=cmap,norm=norm,aspect='auto')
        ax.set_xticks(range(3),columns[k])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)),names if not k else ['']*len(names))
        ax.tick_params(length=0,pad=9,labelsize=10.7,labelcolor=INK)
        for (i,j),v in np.ndenumerate(values):
            dark=np.dot(cmap(norm(v))[:3],[.2126,.7152,.0722])<.54
            ax.text(j,i,f'{v:.4f}',ha='center',va='center',fontsize=12.2,color='white' if dark else INK)
    fig.colorbar(sm,cax=fig.add_axes([.728,.12,.234,.022]),orientation='horizontal').ax.tick_params(length=0,labelsize=9)
    fig.text(.034,.121,'左图的其余训练题包含未进入第九阶段缓存的全部旧训练题。右图另排除曾入缓存后移出的 466 题。',color=GRAY,fontsize=10.4)
    fig.text(.034,.055,'InfLoRA 只按相同题号分组。每种方法使用自身的历史教师。数值越大表示相对该教师变化越大。',color=GRAY,fontsize=10.4)
    return fig


def run(records=HERE/'records',report=HERE/'report',output=None):
    from experiments.long_training_retention.figures import setup, save
    plt=setup()
    output=output or report/'figures'
    def read_csv(name):
        with (report/name).open() as f:
            return list(csv.DictReader(f))
    files=[records/'256000'/(name+'.json.gz') for name in METHODS]
    archives=[json.loads(gzip.decompress(p.read_bytes())) for p in files if p.exists()]
    m.require(archives and all(a['n']==256000 for a in archives),"Missing 256k records")
    names=archives[0]['tasks']
    panels=m.validate(archives)
    if 'fork-loop' in panels:
        save(plt,fork_plot(plt,panels),output,'switch')
    if 'stream-loop' in panels:
        for other in ('inflora','stream-tied','stream-sample','stream-replay'):
            if other in panels:
                fig=gap_plot(plt,panels['stream-loop'],panels[other],names,'LGR',label(other))
                save(plt,fig,output,'gap-'+other)
        save(plt,history_plot(plt,panels,names),output,'after-exit')
        save(plt,comparison(plt,read_csv('contrasts.csv')),output,'paired')
    if (report/'finite-steps.csv').exists():
        save(plt,finite_plot(plt,read_csv('finite-steps.csv')),output,'finite')
    if (report/'constraints.csv').exists():
        full=read_csv('trajectory-tasks.csv') if (report/'trajectory-tasks.csv').exists() else None
        values=pressure_data(read_csv('constraints.csv'),read_csv('switch-tasks.csv'),full)
        save(plt,pressure_plot(plt,values),output,'constraints')
    if (report/'stream-memory.csv').exists():
        values=memory_data(read_csv('coverage.csv'),read_csv('cache-layout.csv'),read_csv('stream-memory.csv'))
        save(plt,memory_plot(plt,*values),output,'memory')
    if (report/'geometry-summary.json').exists():
        from .geometry_figure import plot
        save(plt,plot(plt,report),output,'geometry')
    views = [('geometry','四轮梯度与 Adam 的等步长几何'),
             ('switch','同一个第八阶段模型学习新任务'),('constraints','局部约束与旧题净变化'),
             ('paired','各方法的差异与区间'),
             ('memory','缓存内外与开发题的终点预测距离'),
             ('gap-inflora','相对 InfLoRA 的终点分差来源'), ('after-exit','各旧任务学完后的逐阶段变化'),
             ('gap-stream-tied','相对合并方向的终点分差来源'),
             ('gap-stream-sample','相对按样本分组的终点分差来源'),
             ('gap-stream-replay','相对输出回放的终点分差来源'),('finite','保留同一优化状态的单步复算')]
    doc=['# Ouro × CRG　256k 实验图','[结果与表格](../README.md) · [数值明细](../cells.csv)']
    for name,title in views:
        if (output/(name+'.pdf')).is_file():
            extra=' · [推导、留一项检查与逐步数据](../geometry.md)' if name=='geometry' else ''
            doc.append(f'## {title}\n\n[矢量 PDF]({name}.pdf){extra}\n\n![{title}]({name}.png)')
    if len(doc)>2:
        (output/'README.md').write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--records',type=Path,default=HERE/'records')
    cli.add_argument('--report',type=Path,default=HERE/'report')
    cli.add_argument('--output',type=Path)
    run(**vars(cli.parse_args()))
