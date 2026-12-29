"""Paired on/off measurements, with every switch relative to its own parent."""
import math
from statistics import fmean

import numpy as np

from . import analysis as a, ledger as l, scores as s, stop_probe as p
from .ledger import digest, require

PAIRS = {'ours':'current-off','orthogonal':'orthogonal-off','last-call':'last-call-off'}


def tracked(probe,root=l.ROOT):
    """Reconstruct the exact metric stream used by the SwanLab uploader."""
    series,binding = p.series(probe,root)
    proof = l.read(root/'trace'/'tracking'/f'{probe}.json')
    sig = digest(dict(project='loora',cohort='trace',tag=p.TAG,arm=probe,budget=256000,
                      seed=101,depth=4,series=digest(series),binding=binding,role='posthoc_current_off'))
    require(proof==dict(name=f'depth-reuse-eval-trace-{probe}-256k',project='loora',state='FINISHED',
                        signature=sig,series=digest(series),metrics=len(set().union(*series.values())),
                        scalars=sum(map(len,series.values())))
            and (len(series),proof['metrics'],proof['scalars'])==(8,19,133),
            'Incomplete or unverified switch stream')
    return l.load(root/'trace'/f'{probe}-scores.json.gz')['scores']['cells']


def trajectories(old,off,on):
    """First-token stops on the same prompt at previous, current masked and full states."""
    require(old['item_ids']==off['item_ids']==on['item_ids'], 'Unpaired stop histories')
    counts = {f'stop{n:03b}':0 for n in range(8)}
    for row in zip(old['tokens'],off['tokens'],on['tokens'],strict=True):
        counts['stop'+''.join('1' if v==1 else '0' for v in row)] += 1
    require(sum(counts.values())==len(old['item_ids']), 'Stop history does not cover all prompts')
    return counts


def measure(arm,on,off,*,draws=a.DRAWS):
    normal,n,full = a.indexed(on)
    trial,m,all_stages = a.indexed(off,diagnostic=True)
    require(arm in PAIRS and n==m==8 and full and all_stages, 'Expected full paired TRACE panel')
    cells,meeting,transitions,histories = [],[],[],[]
    for k in range(1,9):
        scores = []
        for j in range(1,9):
            u,v = normal[k,j],trial[k,j]
            require(u['method']==arm and v['method']==PAIRS[arm]
                    and all(u[t]==v[t] for t in a.PAIRED|{'item_ids','cap','rows','seed','tag','budget','schedule'})
                    and (k!=1 or u['rows_sha256']==v['rows_sha256']), 'Invalid arm or panel pairing')
            delta = 100*(u['score']-v['score'])
            scores.append(delta)
            cells.append(dict(arm=arm,k=k,position=j,task=u['task'],rows=u['rows'],
                              full=100*u['score'],disabled=100*v['score'],effect=delta))
        if k>=2:
            transitions.append(dict(arm=arm,k=k,new_task=normal[k,k]['task'],
                                    current=scores[k-1],old=fmean(scores[:k-1]),seen=fmean(scores[:k])))
        if k<3:
            continue
        u,v = normal[k,3],trial[k,3]
        partition = p.stops(u,v)
        require(u['rows']==256 and math.isclose(partition['effect'],scores[2],abs_tol=1.e-9)
                and math.isclose(partition['stop_effect']+partition['other_effect'],scores[2],abs_tol=1.e-9),
                'MeetingBank denominator or score mismatch')
        if k>3:
            pattern=trajectories(normal[k-1,3],v,u)
            require(pattern['stop001']+pattern['stop101']==partition['only_on']
                    and pattern['stop010']+pattern['stop110']==partition['only_off'], 'Stop flips disagree')
            histories.append(dict(arm=arm,k=k,task=normal[k,k]['task'],**pattern))
        rest = 100*(v['score']-normal[k-1,3]['score']) if k>3 else None
        meeting.append(dict(arm=arm,k=k,task=normal[k,k]['task'],full=100*u['score'],
                            disabled=100*v['score'],rest=rest,current=scores[k-1],old=fmean(scores[:k-1]),
                            **partition))
    require(math.isclose(math.fsum(r['effect']+r['rest'] for r in meeting[1:]),
                         meeting[-1]['full']-meeting[0]['full'],abs_tol=1.e-9),
            'On-to-on path does not reconcile')
    # The same clustered draws at every step and for every arm keep the pairing intact.
    values = np.column_stack([np.subtract(normal[k,3]['values'],trial[k,3]['values']) for k in range(3,9)])
    boot = a.cluster_means(values,normal[3,3]['cluster'],np.random.default_rng(a.SEED*1009+3),draws)
    for row,(lo,hi) in zip(meeting,np.percentile(boot,[2.5,97.5],axis=0).T,strict=True):
        row.update(lo=float(lo),hi=float(hi))
    cost = dict(arm=arm,rows=sum(row['rows'] for row in off),
                tokens=sum(sum(row['tokens']) for row in off),
                seconds=math.fsum(row['elapsed'] for row in off))
    return dict(cells=cells,meeting=meeting,transitions=transitions,histories=histories,cost=cost)


def combine(arms):
    result = {}
    for arm,probe in PAIRS.items():
        off = arms[probe]['cells'] if arm=='ours' else arms[arm]['current_off']
        result[arm] = measure(arm,arms[arm]['cells'],off)
    return result


def files(measured):
    from .report import combine as page, num, table, to_csv
    def signed(value):
        return num(value,True)
    def bounds(x):
        return f"{signed(x['effect'])} [{num(x['lo'])}, {num(x['hi'])}]"
    parts = ['# TRACE · 关闭每阶段当前新增的两维会改变什么',
             '[实验协议](../../README.md#trace-补充训练的当期分支开关) · [原训练矩阵](matrices.md) · '
             '[逐题停止类型](lengths.md) · [所有分差](switch-cells.csv) · [新旧任务](switch-transitions.csv) · '
             '[MeetingBank 分解](switch-meeting.csv) · [矢量图](figures/switches.pdf)',
             '这是看到开发结果后做的同一检查点干预。三个方案各用 8 个检查点、每阶段 1,683 道题。'
             '只关闭本阶段新增的两维，保留当期共享权重和全部历史提交。原逐轮复用沿用此前归档，'
             '另两组新增 26,928 题次。第 1 项无额外分支，逐题核对一致。所有分差按开启减关闭计算，单位为百分点。',
             '![MeetingBank scores and first-token stops](figures/switches.png)',
             '## 第 4 和第 8 阶段的同题对照',
             '第 4 项是学完 MeetingBank 后紧接着的 Py150，第 8 项是最后的 20Minuten。'
             '分析第 4 项的原因是原轨迹在这一阶段的旧项降幅最大。第 8 项在看到仅末轮的首步停止现象后选取。',
             table(['当期任务','方案','新项差','旧项均差','MeetingBank 差','首步停止（开 / 关）'],[
                 [z['task'],s.NAMES[arm],signed(z['current']),signed(z['old']),signed(z['effect']),
                  f"{z['on']} / {z['off']}"]
                 for idx in (1,5) for arm,obs in measured.items() for z in [obs['meeting'][idx]]]),
             '## 学完 MeetingBank 以后',
             '对每次后续切换，把实际得分变化拆成两部分。开启贡献等于本阶段开启得分减关闭得分。'
             '其余变化等于本阶段关闭得分减上一阶段原模型得分，包括共同训练出的共享更新及其与历史权重的作用。'
             '两项各自对第 4 到 8 阶段求和，再相加，得到原轨迹的终点减即时。没有把第 3 项学习时的分差计作后续遗忘。各项均用未舍入的数值计算，显示时保留两位小数。',
             table(['方案','第 3 项','第 8 项','终点减即时','开启贡献之和','其余变化之和'],[
                [s.NAMES[arm],num(rows[0]['full']),num(rows[-1]['full']),signed(rows[-1]['full']-rows[0]['full']),
                 signed(math.fsum(z['effect'] for z in rows[1:])),signed(math.fsum(z['rest'] for z in rows[1:]))]
                for arm,obs in measured.items() for rows in [obs['meeting']]]),
             '## 逐阶段开关',
             '区间为同一阶段内按提示簇配对重采样 10,000 次所得的 95% 分位数区间。仅反映开发题抽样波动。'
             '新项为当期训练的任务，旧项为此前所有任务的等权均值。第 3 项的新项就是 MeetingBank。',
             '首步停止表逐题对齐。只开和只关分别指仅在开启或关闭时首个 token 即 EOS。'
             '四类题数之和为 256。首停贡献汇总任一侧首步停止的题，其他贡献汇总两侧均未首步停止的题。'
             '两者均除以全部 256 题，合计为同一阶段开启与关闭的得分差。这个分组没有修改解码的停止条件。']
    for arm,obs in measured.items():
        rows = obs['meeting']
        parts.extend(['### '+s.NAMES[arm],
              table(['阶段','当期任务','开启','关闭','MeetingBank 差及区间','其余变化','新项差','旧项差'],
                    [[z['k'],z['task'],num(z['full']),num(z['disabled']),bounds(z),signed(z['rest']),
                      signed(z['current']),signed(z['old'])] for z in rows]),
              table(['阶段','开启首停','关闭首停','均首停','只开','只关','均未首停','首停贡献','其他贡献'],
                    [[z[k] for k in ['k','on','off','both','only_on','only_off','neither']]+
                     [signed(z['stop_effect']),signed(z['other_effect'])] for z in rows])])
    masks = [f'{n:03b}' for n in range(8)]
    parts += ['## 同一题在相邻阶段何时首步停止',
              '依次取上一阶段原模型、本阶段关闭版本、本阶段原模型。1 代表首个 token 即 EOS，0 代表其他情况。'
              '例如 001 表示三次生成中只有本阶段原模型首步停止。每行是相同的 256 道 MeetingBank 题。'
              '[所有后续切换的逐组计数](switch-histories.csv)',
              table(['方案','阶段',*masks],[
                  [s.NAMES[arm],z['k'],*[z['stop'+mask] for mask in masks]]
                  for arm,obs in measured.items() for z in obs['histories']])]
    parts += ['## 分阶段关闭结果',
              '行是完成相应任务的检查点，列是评测任务。下一阶段会恢复前一阶段的额外分支，故这些行不能作为顺序训练的轨迹计算遗忘。']
    names = list(l.TASKS[p.TAG])
    for arm,obs in measured.items():
        probe = PAIRS[arm]
        parts.extend(['### '+s.NAMES[arm]+'的关闭矩阵',
              f'[完整记录](../../records/trace/{probe}-scores.json.gz) · '
              f'[SwanLab 核验](../../records/trace/tracking/{probe}.json)',
              table(['完成训练',*names],[[name]+[num(z['disabled']) for z in obs['cells'] if z['k']==k]
                    for k,name in enumerate(names,1)])])
    parts += ['## 关闭版本的生成开销',
              '每行包含 64 格。生成用时为每个格子中原生 vLLM 调用的秒数之和，含预填充。'
              '不含装载模型、外部评分及归档。两个补充方案各分两卡并行，两个进程的时间相加。'
              '原逐轮复用的关闭版本来自既有归档，只用于对照。',
              table(['方案','题次','输出 token','生成用时（秒）','输出 token/秒'],[
                [s.NAMES[arm],f"{c['rows']:,}",f"{c['tokens']:,}",num(c['seconds']),num(c['tokens']/c['seconds'])]
                for arm,obs in measured.items() for c in [obs['cost']]])]
    tables = {f'switch-{key}.csv':to_csv([row for obs in measured.values() for row in obs[key]])
              for key in ('meeting','cells','transitions','histories')}
    return {'switches.md':page(*parts),**tables}


def figure(measured, reference):
    from . import figures as g
    from matplotlib.lines import Line2D
    plt = g.setup()
    fig,axes = plt.subplots(2,3,figsize=(12,6.45),height_ratios=[2.35,1.])
    fig.subplots_adjust(left=.074,right=.98,top=.76,bottom=.17,wspace=.17,hspace=.21)
    g.heading(fig,'TRACE    /    How each new update changes MeetingBank',
              'Ouro, four loops     ·     256k exposures     ·     same 256 prompts after each task     ·     greedy development scores')
    normal = [100*x['score'] for x in reference if x['k']>=3 and x['position']==3]
    x = np.arange(3,9)
    require(len(normal)==6 and set(measured)==set(PAIRS),'Expected three paired panels')
    for i,(arm,obs) in enumerate(measured.items()):
        top,bot = axes[:,i]
        rows = obs['meeting']
        for ax in (top,bot):
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.set_xlim(2.65,8.35)
            ax.grid(axis='y',lw=.7,color=g.GRID)
            ax.tick_params(pad=6,labelleft=i==0)
            ax.set_xticks(x)
        top.set_title(g.LABELS[arm],pad=11,color=g.INK)
        top.set_ylim(-2,54)
        top.set_yticks(range(0,51,10))
        top.tick_params(labelbottom=False)
        top.plot(x,normal,ls='--',lw=1.6,c=g.MUTED)
        top.vlines(x,[v['full'] for v in rows],[v['disabled'] for v in rows],color='#b4c2cc',lw=1.8)
        top.plot(x,[v['full'] for v in rows],color=g.TEAL,lw=2.1,marker='o',ms=5)
        top.scatter(x,[v['disabled'] for v in rows],facecolors='white',edgecolors=g.ORANGE,
                    linewidths=1.5,marker='D',s=25,zorder=5)
        bot.set_ylim(0,280)
        bot.set_yticks([0,128,256])
        bot.set_xticks(x,[str(k) for k in x])
        for j,(key,color) in enumerate([('on',g.TEAL),('off',g.ORANGE)]):
            xpos = x-.165+j*.33
            counts = [v[key] for v in rows]
            bot.bar(xpos,counts,width=.29,color=color)
            for xx,count in zip(xpos,counts,strict=True):
                if count:
                    bot.text(xx,count+8,str(count),ha='center',va='bottom',fontsize=8.5,color=color)
    axes[0,0].set_ylabel('MeetingBank score')
    axes[1,0].set_ylabel('First-token EOS')
    handles=[Line2D([],[],color=g.TEAL,marker='o',ms=5,label='Full checkpoint'),
             Line2D([],[],color=g.ORANGE,ls='',marker='D',markerfacecolor='white',ms=5,
                    label='Current extra branch disabled'),
             Line2D([],[],color=g.MUTED,ls='--',label='Static InfLoRA 8')]
    fig.legend(handles=handles,bbox_to_anchor=(.5,.867),loc='upper center',frameon=False,ncol=3)
    fig.text(.025,.067,'Completed stage       3  MeetingBank         4  Py150         5  ScienceQA         6  NumGLUE-cm         7  NumGLUE-ds         8  20Minuten',fontsize=9.5)
    fig.text(.025,.025,'Only the current extra branch is disabled. Earlier branches stay active. Bars count immediate stops out of 256. No bar means zero.',
             fontsize=9.2,color=g.MUTED)
    return fig
