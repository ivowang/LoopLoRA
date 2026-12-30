"""Training audit and visual comparison of actual per-switch development scores."""
from statistics import fmean
from experiments.long_training_retention.catalog import require
from . import records as a
from .probe_report import table,write_csv

NAMES={'final':'Final','trajectory':'Trajectory','fisher':'Multi-depth Fisher'}
COLORS={'final':'#245692','trajectory':'#cf5324','fisher':'#258170'}
STYLE={'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
       'axes.labelcolor':'#364458','text.color':'#172642','axes.edgecolor':'#c2ccda',
       'xtick.color':'#415675','ytick.color':'#415675','axes.titlesize':11,'axes.axisbelow':True}


def limits(xs):
    lo=min(0,*xs)
    hi=max(0,*xs)
    pad=max(.25,.09*(hi-lo))
    return lo-pad,hi+pad


def totals(rows):
    items={}
    seen=set()
    for r in rows:
        key=r['stage'],r['arm']
        seen.add(key)
        both=tuple(r[x] for x in ('steps','examples','targets','pair_seconds'))
        require(items.setdefault(key[0],both)==both,'Unmatched training resource bills')
    require(len(seen)==len(rows)==len(items)*2 and {x[1] for x in seen}=={'final','trajectory'},
            'Missing or duplicated training arm')
    return tuple(map(sum,zip(*items.values())))


def switches(tag,details):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    tasks=a.ledger.TASKS[tag]
    ks=list(a.stages(tag))
    label=tag.split('-')[-1].upper()
    mapping={(r['arm'],r['stage']):r for r in details}
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,2,figsize=(12,2.75+len(ks)*.55),sharey=True)
        fig.subplots_adjust(left=.205,bottom=.145,right=.96,top=.76,wspace=.18)
        fig.text(.04,.939,f'{label}   /   learning and retention at each switch',fontsize=18,weight='bold')
        fig.text(.04,.887,'Each row starts at the same previous Fisher checkpoint. Positive values denote an improvement over that entry.',
                 fontsize=10,color='#4b6079')
        labels=[Line2D([0],[0],color=c,marker='D' if k=='fisher' else 'o',lw=0,markersize=7,label=NAMES[k])
                for k,c in COLORS.items()]
        fig.legend(handles=labels,ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(.027,.873))
        for ix,(metric,ax) in enumerate(zip(('new','old'),axes)):
            ax.set_title(('New task','Previous tasks, macro mean')[ix],loc='left',weight='bold',pad=8)
            x={a_:[mapping[a_,k][metric] for k in ks] for a_ in COLORS}
            ax.axvline(0,color='#647a92',lw=1.25,ls='--')
            ax.grid(axis='x',color='#dae2eb',lw=.8)
            for i,k in enumerate(ks):
                if i%2==0:
                    ax.axhspan(k-.48,k+.48,color='#f2f6fa',zorder=-5)
                ax.plot([x['final'][i],x['trajectory'][i]],[k-.15,k+.15],color='#97a9bf',lw=1.6)
            for method,offset in [('final',-.15),('trajectory',+.15),('fisher',0)]:
                ax.scatter(x[method],[k+offset for k in ks],s=46 if method!='fisher' else 39,zorder=4,
                           color=COLORS[method],marker='o' if method!='fisher' else 'D',edgecolor='white',lw=.6)
            ax.set_xlim(limits(sum(x.values(),[])))
            ax.set_yticks(ks,[f'{k:02d}   {tasks[k-1]}' for k in ks])
            ax.tick_params(axis='y',length=0,pad=12)
            ax.set_ylim(max(ks)+.55,min(ks)-.55)
            ax.set_xlabel('Change from entry (points)')
        fig.text(.04,.03,'Ouro-1.4B  ·  4 loops  ·  seed 101  ·  greedy vLLM  ·  development set.   The two axes have different ranges.',
                 color='#4b6079',fontsize=9)
        fig.savefig(a.REPORT/f'{label.lower()}-switches.png',dpi=150,facecolor='white')
        plt.close(fig)


def learning(rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    lookup={(r['tag'],r['stage'],r['arm']):r for r in rows}
    stages=[(tag,k) for tag in a.TAGS for k in a.stages(tag)]
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(4,4,figsize=(14,10.5))
        fig.subplots_adjust(left=.07,right=.978,top=.857,bottom=.095,hspace=.74,wspace=.40)
        fig.text(.05,.951,'Full training paths   /   final-loop cross-entropy',fontsize=19,weight='bold')
        fig.text(.05,.917,'Each panel shows one independent switch. Values are target-token weighted over ten equal-step windows.',
                 fontsize=11,color='#4b6079')
        arms=['final','trajectory']
        labels=[Line2D([0],[0],marker='o',lw=2,color=COLORS[m],label=NAMES[m]) for m in arms]
        fig.legend(handles=labels,frameon=False,loc='upper right',ncol=2,bbox_to_anchor=(.975,.972))
        for i,((tag,k),ax) in enumerate(zip(stages,axes.flat,strict=True)):
            series=[]
            title=tag.split('-')[-1].upper()+f" {k}  /  "+a.ledger.TASKS[tag][k-1]
            for m in arms:
                r=lookup[tag,k,m]
                values=[r[f'ce{j}'] for j in range(1,11)]
                ax.plot(range(5,100,10),values,marker='o',markersize=3,color=COLORS[m],lw=1.6)
                series+=values
            if min(series)>0 and max(series)>min(series)*12:
                ax.set_yscale('log')
                title+='  (log)'
            ax.set_title(title,loc='left',weight='bold',size=10)
            ax.set_xlim(-2,102)
            ax.set_xticks([0,50,100])
            ax.grid(axis='y',alpha=.28)
            ax.tick_params(labelsize=8)
            if i%4==0:
                ax.set_ylabel('CE (nats)')
            if i>=12:
                ax.set_xlabel('Stage progress (%)',fontsize=9)
        fig.text(.05,.026,'Each task has its own y-axis. Windows with a positive minimum and a greater than 12-fold range use a log axis.',
                 color='#4b6079',size=10)
        fig.savefig(a.REPORT/'training.png',dpi=140,facecolor='white')
        plt.close(fig)


def training(rows):
    lines=['# 独立分支训练记录','',
           '[结果汇总](README.md) · [实验协议](../README.md) · [全精度统计与十段曲线](training.csv) · [逐步原始摘要](../records)','',
           '每次切换从上一项 Fisher 检查点出发，前三轮相同，第四轮两条分支各自反传。每条分支固定 24 层各 4 个通道，'
           '仅训练 196,608 个输出参数。每项任务用各自的 AdamW，从全零输出开始，使用同一批训练 ID 和目标 token。'
           '表中每一步损失对应更新前的末轮 CE。两个分支的第 1 步损失逐切换完全相同。','',
           '![16 次独立训练的成对轨迹](training.png)','',
           'CE 首段和末段分别按前后 10% 更新的目标 token 加权，另列末 100 步。裁剪率为全局梯度范数超过 1 的步数占比。'
           '缩放率为所有层和更新中触发 0.10 上限的比例。末步最高量为缩放后单层名义量的最大值。'
           '耗时按两条分支共用前三轮、同一张卡依次计算各自第四轮实测，覆盖记录的优化步骤和中间存盘，未计入模型载入、标定、'
           '启动前两步检查和恢复时未提交的重复计算。','']
    for tag in a.TAGS:
        group=[r for r in rows if r['tag']==tag]
        steps,n,t,d=totals(group)
        lines+=[f'## {tag.split("-")[-1].upper()}','',
                f'每条分支 {steps:,} 步、{n:,} 题次、{t:,} 个监督 token。两条分支共计 {d/3600:.2f} GPU 小时。','']
        parts=[]
        for r in group:
            parts.append([f"{r['stage']} {r['task']}",NAMES[r['arm']],r['steps'],r['examples'],r['targets'],
                          *[f'{r[x]:.5f}' for x in ('ce1','ce10','last100')],
                          *[f"{r[x]*100:.2f}%" for x in ('clipping','projected')],f"{r['peak_cost']:.4f}"])
        lines+=table(['任务','读出','更新','题次','监督 token','CE 首段','CE 末段','CE 末 100','裁剪率','缩放率','末步最高量'],parts)
    lines+=['TRACE 的 MeetingBank 训练在保存第 200 步后收到终止信号。恢复第 200 步的两套参数和 AdamW 状态，'
            '从下一批继续。已按锁定批次逐步核对两条轨迹，正式日志按提交的更新计数。']
    write_csv(a.REPORT/'training.csv',rows)
    (a.REPORT/'training.md').write_text('\n'.join(lines)+'\n')
    learning(rows)
