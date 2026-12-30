"""Per-old-task checks at the original minimum positive step, not independent samples."""
from statistics import median

from experiments.long_training_retention.catalog import require
from . import records as a
from .probe_report import table, write_csv


def entries(tag,step):
    data=[]
    for g in a.check(tag,'probe')['rows']:
        k=g['stage']
        for t in g['tasks'][:-1]:
            j=t['position']
            vals={r['arm']:r for r in t['trials'] if r['rho']==step}
            row=dict(tag=tag,stage=k,incoming=a.ledger.TASKS[tag][k-1],position=j,old=a.ledger.TASKS[tag][j-1],
                     rho=step,rows=t['rows'],tokens=t['tokens'],input=t['input'],base_ce=t['base'])
            for m in a.ARMS:
                v=vals[m]
                row[f'{m}_kl']=v['kl']
                row[f'{m}_ce']=v['ce']-t['base']
                row[f'{m}_rms']=v['response']
            require(row['final_kl']>0 and row['final_rms']>0,'Undefined ratio')
            row['kl_ratio']=row['trajectory_kl']/row['final_kl']
            row['rms_ratio']=row['trajectory_rms']/row['final_rms']
            data.append(row)
    return data


def plot(data):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm,TwoSlopeNorm
    fig,axes=plt.subplots(2,2,figsize=(12,11.6))
    fig.subplots_adjust(left=.08,right=.96,top=.866,bottom=.096,wspace=.17,hspace=.34)
    fig.text(.05,.95,'Prediction drift at fixed nominal energy',fontsize=20,color='#172642',weight='bold')
    fig.text(.05,.916,'Trajectory / Final at 0.1%     ·     one cell per switch and old task     ·     raw ratios, no smoothing',
             fontsize=12,color='#52657b')
    for (tag,rows),pair in zip(data.items(),axes,strict=True):
        n=len(a.ledger.TASKS[tag])-1
        label=tag.split('-')[-1].upper()
        for ax,field,title in zip(pair,('rms_ratio','kl_ratio'),('FFN write RMS','old-task KL'),strict=True):
            z=np.full((n,n),np.nan)
            for r in rows:
                z[r['stage']-2,r['position']-1]=r[field]
            old=field=='kl_ratio'
            norm=LogNorm(vmin=1,vmax=600) if old else TwoSlopeNorm(vmin=.8,vcenter=1.,vmax=1.5)
            img=ax.imshow(z,norm=norm,cmap='viridis_r' if old else 'PuOr',aspect='auto')
            ax.set_xticks(range(n),range(1,n+1))
            ax.set_yticks(range(n),range(2,n+2))
            ax.set_xlabel('Previous task index')
            ax.set_ylabel('Incoming task index')
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.set_title(f'{label}    /    {title}',size=12,loc='left',weight='bold',color='#213552',pad=11)
            for sp in ax.spines.values():
                sp.set_visible(False)
            for i,j in zip(*np.tril_indices(n)):
                val=z[i,j]
                color=img.cmap(norm(val))[:3]
                dark=np.dot(color,[.21,.72,.07])<.49
                text=f'{val:.0f}' if val>=10 else (f'{val:.1f}' if old else f'{val:.2f}')
                ax.text(j,i,text,ha='center',va='center',fontsize=9.5,color='white' if dark else '#152643')
            cb=fig.colorbar(img,ax=ax,fraction=.033,pad=.04)
            cb.outline.set_visible(False)
            ticks=[1,3,10,30,100,300,600] if old else [.8,.9,1,1.1,1.3,1.5]
            cb.set_ticks(ticks,labels=[f'{t:g}' for t in ticks])
            cb.ax.tick_params(labelsize=8)
            cb.ax.minorticks_off()
    fig.text(.05,.029,'Right-hand colors use a log scale. Each old task uses the same 16 training probes across switches. Empty cells are outside the old-task panel.',
             size=9.5,color='#51657e')
    fig.savefig(a.REPORT/'old-cells.png',dpi=143,facecolor='white')
    plt.close(fig)


def report():
    data={tag:entries(tag,.001) for tag in a.TAGS}
    lines=['# 按旧任务拆分预测漂移','',
           '[探针总表](probe.md) · [73 个单元的绝对数、样本量和比值](old-cells.csv) · [协议](../README.md)','',
           '取原网格最小正步 0.001。对每个新任务与每一项旧任务分别计算，CRG 45 格、TRACE 28 格。'
           '每格包含该项旧任务的 16 道训练探针题。同一旧任务跨切换重复使用相同题目，这 73 个单元不能当作独立抽样。','',
           '左图的 RMS 覆盖全部有效输入位置，右图的前向 KL 只覆盖有监督的预测位置。图中每格为 Trajectory 除以 Final。'
           '接近 1 表示对应量接近，右图颜色为对数刻度。分母很小时比率可以很大，绝对值保留在 CSV。','',
           '![各任务的写入强度与预测分布变化](old-cells.png)','']
    flat=[]
    for tag,rows in data.items():
        flat+=rows
        lines += [f"## {tag.split('-')[-1].upper()}",'']
        lines += table(['序号','任务'],[[i,name] for i,name in enumerate(a.ledger.TASKS[tag],1)])
        lines+=['以下为 Trajectory 的对应数值高于每种对照的格数。CE 指相对入口的交叉熵增幅，越大表示真实标签损失增加得越多。','']
        lines+=table(['对照','旧 KL','旧 CE 升','写入 RMS'],
                     [[mode.title(),*[f"{sum(r['trajectory_'+x]>r[mode+'_'+x] for r in rows)}/{len(rows)}"
                                      for x in ('kl','ce','rms')]] for mode in ('final','matched','mean','shuffled')])
        for name,field in [('RMS','rms_ratio'),('KL','kl_ratio')]:
            values=[r[field] for r in rows]
            lines += [f'{name} 比率的中位数为 {median(values):.3f}，范围为 {min(values):.3f} 至 {max(values):.3f}。','']
    lines+=['本页的中位数按单元计算。主结果先在切换内平均旧任务，再平均切换，报告两组均值之比。两种汇总的分母和权重不同。'
            '这些测量固定真值前缀，KL 偏大不能直接解释为生成分数降低。']
    write_csv(a.REPORT/'old-cells.csv',flat)
    (a.REPORT/'old-cells.md').write_text('\n'.join(lines)+'\n')
    plot(data)


if __name__=='__main__':
    report()
