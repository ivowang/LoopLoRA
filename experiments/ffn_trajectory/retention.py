"""How the fixed-prefix observation translates to the independent dev generations."""
from statistics import fmean
from . import records as a
from .probe_report import table, write_csv
from .old_cells import entries
from .results import turnover
from experiments.long_training_retention.catalog import require

ARMS=('final','trajectory','fisher')


def old_panel(groups):
    data=[]
    for g in groups:
        k=g['stage']
        for j in range(1,k):
            row=dict(stage=k,position=j)
            for name in ARMS:
                item=turnover('',g,name,j)
                row[name]=item['delta']
                row[name+'_loss']=item['loss']
                row[name+'_gain']=item['gain']
            row.update(diff=row['trajectory']-row['final'],against_fisher=row['trajectory']-row['fisher'])
            data.append(row)
    return data


def counts(rows,field):
    return (sum(r[field]>1e-10 for r in rows),sum(abs(r[field])<=1e-10 for r in rows),
            sum(r[field]<-1e-10 for r in rows))


def plot(panels):
    import numpy as np
    from matplotlib import pyplot as plt
    import matplotlib.colors as mc
    fig,axes=plt.subplots(2,3,figsize=(16.5,10.8))
    fig.subplots_adjust(left=.055,right=.981,bottom=.145,top=.848,hspace=.36,wspace=.19)
    fig.text(.046,.95,'Old tasks   /   change in generation score',size=20,weight='bold',color='#172642')
    fig.text(.046,.912,'Each cell compares one old task with its score at the frozen entry. Identical task order and starting point across columns.',
             size=12,color='#49637d')
    scale=max(abs(row[method]) for rows in panels.values() for row in rows for method in ARMS)
    norm=mc.SymLogNorm(linthresh=2,linscale=.6,vmin=-scale,vmax=scale,base=10)
    cmap=mc.LinearSegmentedColormap.from_list('scores',['#9b2542','#eda375','#f7f9fb','#55b3af','#0a5066'])
    for (tag,rows),triple in zip(panels.items(),axes,strict=True):
        size=len(a.ledger.TASKS[tag])-1
        for i,(ax,method) in enumerate(zip(triple,ARMS,strict=True)):
            name='Multi-depth Fisher' if method=='fisher' else method.title()
            z=np.full((size,size),np.nan)
            for rec in rows:
                z[rec['stage']-2,rec['position']-1]=rec[method]
            img=ax.imshow(z,cmap=cmap,norm=norm,aspect='auto')
            ax.set_title(tag.split('-')[-1].upper()+'    /    '+name,loc='left',weight='bold',size=12,pad=8,color='#172642')
            ax.set_xticks(range(size),range(1,size+1))
            ax.set_yticks(range(size),range(2,size+2))
            ax.set_xlabel('Old task index',color='#415675')
            ax.tick_params(length=0,pad=6,labelsize=9,colors='#415675')
            if i==0:
                ax.set_ylabel('Incoming task index',color='#415675')
            for spine in ax.spines.values():
                spine.set_visible(False)
            for r,c in zip(*np.tril_indices(size)):
                val=z[r,c]
                color=img.cmap(norm(val))[:3]
                dark=np.dot(color,[.21,.72,.07])<.51
                label='0' if abs(val)<.05 else f'{val:+.1f}'
                ax.text(c,r,label,color='white' if dark else '#172642',va='center',ha='center',size=8.6)
    bar=fig.colorbar(img,cax=fig.add_axes([.243,.068,.514,.014]),orientation='horizontal')
    bar.outline.set_visible(False)
    bar.set_ticks([t for t in (-50,-20,-10,-5,-2,0,2,5,10,20,50) if abs(t)<scale])
    bar.ax.xaxis.set_major_formatter('{x:g}')
    bar.ax.minorticks_off()
    fig.text(.5,.014,'Score change (points)   ·   symmetric log colors, linear within ±2   ·   positive values indicate improvement',
             size=10,ha='center',color='#526985')
    fig.savefig(a.REPORT/'old-answers.png',dpi=146,facecolor='white')
    plt.close(fig)


def report(by_tag):
    lines=['# 逐旧任务的实际生成变化','',
           '[总结果](README.md) · [固定前缀时的 KL](old-cells.md) · [同一切换与任务的配对 CSV](old-answers.csv)','',
           '图中每格为当前分支生成分数减去它的原 Fisher 入口分数。新任务未计入，编号对应各基准的原任务表。'
           '颜色以 0 为中心，在 ±2 分内为线性，在外侧采用对称对数刻度。数值取一位小数，绝对值低于 0.05 的格显示为 0。','',
           '![旧题成绩的逐项变化](old-answers.png)','',
           '这里是看到部分生成结果后追加的分析。预算 0.001 的局部试步在训练池中的探针题上测预测分布，'
           '完整训练从零输出向量开始，在开发集上按自由生成的答案计分。二者对齐到相同的切换和任务，'
           '使用的模型增量、题目和指标不同。以下分别统计格数，不把跨切换重复出现的任务当作独立样本。','']
    panels={}
    data=[]
    for tag,groups in by_tag.items():
        rows=old_panel(groups)
        panels[tag]=rows
        for r,probe in zip(rows,entries(tag,.001),strict=True):
            require((r['stage'],r['position'])==(probe['stage'],probe['position']),'Changed cell order')
            data.append(dict(tag=tag,old=probe['old'],incoming=probe['incoming'],**r,
                             kl_final=probe['final_kl'],kl_trajectory=probe['trajectory_kl']))
        lines+=[f"## {tag.split('-')[-1].upper()}",'',
                f'Trajectory 对 Final 的实际得分高、平、低依次有 {counts(rows,"diff")[0]}、'
                f'{counts(rows,"diff")[1]}、{counts(rows,"diff")[2]} 格。'
                f'对原 Fisher 依次有 {counts(rows,"against_fisher")[0]}、{counts(rows,"against_fisher")[1]}、'
                f'{counts(rows,"against_fisher")[2]} 格。','',
                '表中按旧任务分组，每行只对后续涉及它的切换等权。最后一项没有后续切换。'
                '这与主表先在切换内平均旧任务、再平均各次切换的权重不同。','']
        items=[]
        for j,task in enumerate(a.ledger.TASKS[tag][:-1],1):
            affected=[r for r in rows if r['position']==j]
            items.append([f'{j} {task}',len(affected),
                          *[f"{fmean(r[m] for r in affected):+.3f}" for m in ARMS],
                          *[f"{fmean(r['trajectory_'+k] for r in affected):.3f}" for k in ('loss','gain')]])
        lines+=table(['旧任务','切换数','Final 变化','Trajectory 变化','Fisher 变化','Trajectory 失分','Trajectory 回升'],items)
    write_csv(a.REPORT/'old-answers.csv',data)
    (a.REPORT/'old-answers.md').write_text('\n'.join(lines).rstrip()+'\n')
    plot(panels)
