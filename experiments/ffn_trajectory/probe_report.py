"""Regenerate the probe tables on CPU from the public, text-free archives."""
import argparse
import csv
from statistics import fmean

from . import records as a
from .metrics import ARMS, paired

LABELS={'trajectory':'Trajectory','final':'Final','mean':'Mean','matched':'Matched','shuffled':'Shuffled'}
COLOR={'final':'#2864a9','mean':'#907abb','trajectory':'#c95025','shuffled':'#168576','matched':'#485466'}


def compare(groups,arm,x,target,y):
    def subset(rows,mode):
        return [r for r in rows if r['arm']==mode]
    return [v for g in groups if (v:=paired(subset(g,arm),subset(g,'trajectory'),x,target,y)) is not None]


def subset(groups,rate,arm):
    return [r for g in groups for r in g if r['arm']==arm and r['rho']==rate]


def avg(rows,key):
    return fmean(r[key] for r in rows)


def write_csv(p,data):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def table(head,rows):
    def line(xs):
        return '| '+' | '.join(map(str,xs))+' |'
    return [line(head),line(['---']+['---:']*(len(head)-1)),*[line(xs) for xs in rows],'']


def overview(tag,raw,ratios):
    groups=[item[2] for item in raw]
    out=[]
    for rate in ratios:
        out.extend([f'### 相对预算 {rate:g}',''])
        rows=[]
        for mode in ARMS:
            points=subset(groups,rate,mode)
            row=[LABELS[mode]]+[f'{avg(points,x):.5f}' for x in ('new','old','kl','new_rms','old_rms')]
            rows.append(row+[sum(r['new']>0 for r in points)])
        out+=table(['读法','新 CE 降','旧 CE 升','旧 KL','新 RMS','旧 RMS','新 CE 降次数'],rows)
    out+=['### 通过线性插值配对相同 KL 或 CE 变化','',
          '每个对照与 Trajectory 独立求共同覆盖。左右两部分可能来自不同的切换集合。'
          '在 KL 固定时比较新 CE 降幅，越高越好。在新 CE 降幅固定时比较旧 KL，越低越好。','']
    matched=[]
    for mode in ('final','matched','mean','shuffled'):
        record=[LABELS[mode]]
        for x,b,y in [('kl',.01,'new'),('new',.05,'kl')]:
            pairs=compare(groups,mode,x,b,y)
            record += [f'{len(pairs)}/{len(groups)}']+([f'{fmean(p):.6f}' for p in zip(*pairs)] if pairs else ['—','—'])
        matched.append(record)
    out+=table(['对照','KL=0.01 覆盖','对照新 CE 降','轨迹新 CE 降','新 CE 降 0.05 覆盖','对照旧 KL','轨迹旧 KL'],matched)
    for rate in ratios:
        F,T,M=[subset(groups,rate,mode) for mode in ('final','trajectory','matched')]
        out+=[f'### 每次切换，预算 {rate:g}','']
        rows=[]
        for (r,s,_),f,t,m in zip(raw,F,T,M,strict=True):
            j=r['stage']
            rows.append([f"{j} {a.ledger.TASKS[tag][j-1]}",r['tasks'][-1]['rows'],r['tasks'][-1]['tokens'],
                         f"{100*a.overlap(s['final']['idx'],s['trajectory']['idx']):.1f}%"]+
                        [f"{v[key]:.5f}" for key in ('new','kl') for v in (f,m,t)])
        out+=table(['新任务','题','监督 token','通道重合','新 CE 降 F','M','T','旧 KL F','M','T'],rows)
        wins=sum(t['new']>f['new'] for t,f in zip(T,F))
        n=sum(t['kl']>f['kl'] for t,f in zip(T,F))
        nm=sum(t['kl']>m['kl'] for t,m in zip(T,M))
        out += [f"Trajectory 新题 CE 降幅超过 Final {wins}/{len(F)} 次。旧 KL 高于 Final {n}/{len(F)} 次，"
                f"高于 Matched {nm}/{len(F)} 次。", '']
    return out


def figure(series,extra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    name='local' if extra else 'probe'
    rates=[.00003,.0001,.0003,.0006,.001] if extra else [.001,.003,.01]
    main=.0003 if extra else .001
    with plt.rc_context({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,
                         'axes.labelcolor':'#364458','text.color':'#172642','axes.edgecolor':'#b5c1d1',
                         'xtick.color':'#4b6079','ytick.color':'#4b6079','axes.titlesize':12}):
        fig,axes=plt.subplots(2,2,figsize=(12.2,8.7))
        fig.subplots_adjust(left=.10,right=.97,bottom=.10,top=.82,hspace=.53,wspace=.29)
        fig.text(.049,.951,'FFN readouts  /  local updates' if not extra else 'FFN readouts  /  fine steps',
                 fontsize=19,weight='bold')
        fig.text(.049,.912,'Ouro-1.4B     ·     4 loops     ·     frozen Fisher entries     ·     4 channels per layer     ·     fixed gold prefixes',
                 fontsize=11,color='#53617a')
        fig.legend(handles=[Line2D([0],[0],marker='o',lw=1.8,color=COLOR[m],label=LABELS[m]) for m in ARMS],
                   loc='upper left',bbox_to_anchor=(.04,.901),ncol=5,frameon=False)
        for (tag,groups),(ax,ax2) in zip(series.items(),axes,strict=True):
            label=tag.split('-')[-1].upper()
            for j,area in enumerate((ax,ax2)):
                area.set_axisbelow(True)
                area.grid(alpha=.32,axis='y',lw=.8)
                area.tick_params(labelsize=9)
            ax.set_title(f'{label}    |    Old KL vs. new CE gain',loc='left',weight='bold')
            ax.axhline(0,color='#bac3ce',ls='--',lw=1)
            for name_ in ARMS:
                line=[subset(groups,x,name_) for x in rates]
                ax.plot([avg(v,'kl') for v in line],[avg(v,'new') for v in line],lw=1.8,marker='o',
                        markersize=4,color=COLOR[name_],alpha=.95)
            ax.set_xscale('log')
            ax.set_ylabel('New CE reduction (nats)')
            ax.set_xlabel('Mean old KL (nats, log scale)')
            ax2.set_title(f'{label}    |    Relative to Final at {100*main:g}%',loc='left',weight='bold')
            ax2.axhline(1,color='#537596',lw=1,ls='--')
            f,t=[subset(groups,main,x) for x in ('final','trajectory')]
            for offset,metric,color in ((-.16,'old_rms','#168576'),(.16,'kl','#c95025')):
                ratio=[v[metric]/b[metric] for v,b in zip(t,f)]
                x=[r['stage']+offset for r in t]
                ax2.vlines(x,1,ratio,lw=3,color=color)
                ax2.scatter(x,ratio,marker='o',s=28,color=color,
                            label='Old RMS' if metric=='old_rms' else 'Old KL')
            ax2.set_xticks([r['stage'] for r in t])
            ax2.set_yscale('log')
            ax2.set_ylabel('Trajectory / Final (log scale)')
            ax2.set_xlabel('Stage of the new task')
            ax2.margins(y=.20)
            ax2.legend(ncol=2,fontsize=9,loc='upper right',frameon=False)
        fig.text(.05,.022,'Step sizes from left to right   '+', '.join(f'{v*100:g}%' for v in rates)+
                 '.   One point per benchmark mean on the left, one pair per switch on the right.',fontsize=9,color='#51657e')
        fig.savefig(a.REPORT/f'{name}.png',dpi=145,facecolor='white')
        plt.close(fig)


def report(extra=False):
    name='local' if extra else 'probe'
    a.REPORT.mkdir(exist_ok=True,parents=True)
    title='补充小步与联合网格' if extra else '预先指定的试步网格'
    intro=('原始 0.001 档有若干点已经越过辅助阈值。这里追加更小步长，插值使用原始及补充的全部正步。'
           '补充网格在原始结果之后确定。[原始表单独保留](probe.md)。' if extra else
           '预先指定的主预算为 0.01，0.001 是原始最小正步。插值只使用原始网格，'
           '阈值在首点之下时直接从零点插值。')
    lines=[f'# FFN 跨轮轨迹 · {title}','','[协议与复算](../README.md) · [方法](../../../docs/studies/ffn-trajectory/method.md) · '
           f'[逐切换完整网格 CSV]({name}.csv)','',intro,'',
           '每次从上一任务的 Multi-depth Fisher 出口出发。64 道新题（NumGLUE-cm 仅 26 道）和每项旧任务 16 道题'
           '取自训练池，排除标定提示。旧题可能参与过 Fisher 训练。按固定真值前缀统计，每题的监督 token 包含 EOS。'
           '本表没有生成分数。','',
           '新 CE 降 = 入口 CE 减扰动 CE，越高越好。旧 CE 升的符号反过来，越低越好。旧 KL 是从入口到扰动后分布的前向 KL。'
           '三者单位为 nat/监督 token。每项任务按监督 token 加权，再按旧任务、切换等权。'
           'RMS 是实际写入与历史层尺度之比，先跨全部有效输入位置及层取均方，再对旧任务均方等权后开根，最后跨切换平均。','',
           'F 为按第四轮选通道和读出，T 为按四轮轨迹选通道和读出。M 固定 T 的通道，改用第四轮重新计算读出、方向和代价。'
           '重合率为每个物理层 F 与 T 的交集占四个通道的比例，再跨层平均。Mean 使用等权读出。Shuffled 在前三轮从同一序列更早的位置有放回地抽样，首位不动。','',
           f'![固定预算对比和逐次切换的 KL、RMS 比值]({name}.png)','']
    data=[]
    series={}
    for tag in a.TAGS:
        raw=list(a.sweep(tag,extra))
        series[tag]=[r[2] for r in raw]
        for group,s,rows in raw:
            for r in rows:
                t=group['tasks'][-1]
                data.append(dict(tag=tag,task=a.ledger.TASKS[tag][group['stage']-1],n=t['rows'],tokens=t['tokens'],
                                 grid='fine' if r['rho'] in a.FINE else 'original',
                                 overlap_final=a.overlap(s['final']['idx'],s[r['arm']]['idx']),**r))
        lines += [f'## {tag.split("-")[-1].upper()} · {len(raw)} 次切换','']
        lines += overview(tag,raw,[.0003,.0001] if extra else [.01,.001])
    write_csv(a.REPORT/f'{name}.csv',data)
    (a.REPORT/f'{name}.md').write_text('\n'.join(lines).rstrip()+'\n')
    figure(series,extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extra',action='store_true')
    report(parser.parse_args().extra)
