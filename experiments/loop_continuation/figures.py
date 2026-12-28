"""Publication figures from numeric measures. The language model is not needed."""
import argparse
from pathlib import Path

import numpy as np
from .generate import ARMS
from .report import rows,select,one,REPORT,SPLITS

NAMES=["LoRA","LoRA + 历史响应","InfLoRA","InfLoRA + 历史响应"]
INK,GRAY,GRID="#122E43","#426071","#D8E2E7"
BLUE,TEAL,RED,GOLD="#19559B","#087562","#BE492A","#A56915"
COLORS=(BLUE,TEAL,RED,GOLD)
SYMBOLS=("o","s","^","D")


def loss_groups(row):
    lost,covered,at,back=[int(row[k]) for k in ("lost","covered","at_repair","return_c")]
    if not (lost>0 and lost>=covered>=at>=back>=0):
        raise ValueError("Invalid terminal loss partition")
    return 100*np.array([back,at-back,covered-at,lost-covered])/lost


def interval(row,key,factor):
    if row["status"]!="ok":
        return None
    return tuple(float(row[key+e])*factor for e in ("","_lo","_hi"))


def heading(fig,num,title,note):
    fig.text(.04,.935,f"{num}    /    旧任务的末轮纠错",color=BLUE,fontsize=11,weight="bold")
    fig.text(.96,.935,"OURO-1.4B    /    CRG     ·     256k     ·     SEED 101",
             ha="right",color=GRAY,fontsize=10)
    fig.text(.04,.858,title,color=INK,fontsize=20)
    fig.text(.04,.802,note,color=GRAY,fontsize=11.5)


def coverage(plt,data):
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(1,2,figsize=(13,6.5))
    heading(fig,"01","终点失答中，有多少再次出现第三轮的错词？",
            "分母为退出时答对、终点答错的整题。按生成首次偏离参考答案的位置分类，每题只计一次。")
    fig.subplots_adjust(left=.183,right=.97,bottom=.225,top=.654,wspace=.16)
    colors=[BLUE,"#5298B7","#B9D9DF","#E7EBF1"]
    for j,(ax,split) in enumerate(zip(axes,SPLITS)):
        ax.set(ylim=(3.5,-.5),xlim=(0,100))
        ax.set_yticks(range(4),NAMES if not j else [""]*4)
        ax.set_xticks(range(0,101,25),[f"{x}%" for x in range(0,101,25)])
        ax.tick_params(length=0,pad=6)
        ax.set_title(SPLITS[split],pad=15,fontsize=14)
        for i,arm in enumerate(ARMS):
            r=one(data,arm=arm,split=split,when="final")
            v=loss_groups(r)
            for k,(x,w,color) in enumerate(zip(np.cumsum(v)-v,v,colors)):
                ax.barh(i+.09,w,left=x,color=color,height=.39,zorder=2)
                if w>10:
                    ax.text(x+.5*w,i+.09,f"{w:.0f}%",ha="center",va="center",
                            color="white" if not k else INK,fontsize=10)
            ax.text(0,i-.24,f'重现原错词  {int(r["return_c"]):,} / {int(r["lost"]):,}',
                    ha="left",va="center",color=BLUE,fontsize=10.5)
            ax.text(100,i-.24,f'抽中且重现  {int(r["pick_return_c"]):,}',
                    ha="right",va="center",color=GRAY,fontsize=10)
    labels=["原纠错位置，重现原错词","原纠错位置，其他偏离","有纠错位置，偏离在别处","没有纠错位置"]
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,labels)],
               loc="lower center",bbox_to_anchor=(.52,.094),ncol=4,frameon=False,fontsize=10.5)
    fig.text(.04,.046,"柱内按全部合格位置统计。右上角计数进一步要求首次偏离落在该题退出时固定抽到的唯一位置。",
             color=GRAY,fontsize=10.5)
    return fig


def forecast_plot(plt,metrics):
    fig,axes=plt.subplots(1,2,figsize=(13.7,7.7))
    heading(fig,"02","加入旧状态续算后，下一阶段的首次失答更容易预测吗？",
            "同一批持续答对的旧题。点为相对基础模型的留出改善，线为按提示分组的 95% 配对区间。正值表示改善。")
    fig.subplots_adjust(left=.196,right=.897,bottom=.175,top=.681,wspace=.42)
    for j,(ax,key,title,scale) in enumerate(zip(axes,("dll_on","dap_on"),
            ("对数损失减少量   × 1,000","平均精确率增量   × 100"),(1000,100))):
        data=[one(metrics,arm=arm,split=s,level="overall",subset="all") for s in SPLITS for arm in ARMS]
        vs=[interval(r,key,scale) for r in data]
        ys=np.r_[np.arange(4),np.arange(4)+5.2]
        limit=max([abs(v) for triple in vs if triple for v in triple]+[.01])*1.12
        ax.set(ylim=(9,-.7),xlim=(-limit,limit))
        ax.axvline(0,lw=1.1,color=GRAY)
        ax.axhline(4.1,lw=.8,color=GRID)
        ax.grid(axis="x",lw=.7,color=GRID)
        ax.tick_params(length=0,labelsize=10.5,pad=8)
        ax.set_title(title,pad=22,fontsize=13)
        ax.set_yticks(ys,(NAMES*2 if j==0 else [""]*8))
        for z,(y,v) in enumerate(zip(ys,vs)):
            if not j and z%4==0:
                ax.text(-.43,y-.72,list(SPLITS.values())[z//4],fontsize=11,color=BLUE,
                        transform=ax.get_yaxis_transform(),weight="bold",va="center")
            if v is None:
                ax.text(.5,y,"样本不足",ha="center",va="center",color=GRAY,fontsize=10,
                        transform=ax.get_yaxis_transform(),bbox=dict(facecolor="white",edgecolor="none",pad=2))
                continue
            point,lo,hi=v
            color=TEAL if lo>0 else RED if hi<0 else BLUE
            ax.plot([lo,hi],[y,y],lw=2.4,color=color,solid_capstyle="round")
            ax.scatter([point],[y],s=45,color=color,marker=SYMBOLS[z%4],zorder=4)
            ax.text(1.03,y,f"{point:+.2f}",color=color,fontsize=10.5,va="center",transform=ax.get_yaxis_transform())
    fig.text(.04,.07,"训练池按原题提示留组，开发集只作外部评分。只用更早的转移拟合。区间以已拟合的预测为条件，未覆盖训练种子差异。",
             color=GRAY,fontsize=10.4)
    return fig


def slopes(plt,changes):
    fig,axes=plt.subplots(1,2,figsize=(13.5,6.9))
    heading(fig,"03","一阶预测与实际 logit 优势变化的误差",
            "开发集，每题只取一个退出位置。相对 RMSE 为预测误差除以假定优势不变时的误差。虚线为 1，向左更准。")
    fig.subplots_adjust(left=.188,right=.949,bottom=.237,top=.655,wspace=.31)
    z=select(changes,split="dev")
    points=[float(r["rmse_ratio"]) for r in z if r["level"] in ("next","final") and r["rmse_ratio"]]
    lo=min([1]+points)*.66
    hi=max([1]+points)*1.48
    for j,(ax,path) in enumerate(zip(axes,["full","last"])):
        ax.set_title(["更新完整四轮","固定旧状态，只更新末轮"][j],pad=16,fontsize=13)
        ax.set_ylim(3.65,-.65)
        ax.set_yticks(range(4),NAMES if j==0 else [""]*4)
        ax.set_xscale("log")
        ticks=[x for x in (.05,.1,.2,.5,1,2,5,10,20,50,100) if lo<=x<=hi]
        ax.set_xticks(ticks,[str(x) for x in ticks])
        ax.minorticks_off()
        ax.set_xlim(lo,hi)
        ax.tick_params(length=0,labelsize=10.5,pad=8)
        ax.grid(axis="x",lw=.65,color=GRID)
        ax.axvline(1,lw=1.3,color=GRAY,ls="--")
        for y,arm in enumerate(ARMS):
            vals=[float(one(z,arm=arm,path=path,level=l)["rmse_ratio"]) for l in ("next","final")]
            ax.plot(vals,[y-.14,y+.14],lw=1.2,color="#86A3B7")
            for idx,(v,marker,col,dy) in enumerate(zip(vals,("o","D"),(TEAL,BLUE),(-.14,.14))):
                ax.plot(v,y+dy,marker=marker,color=col,markersize=7,
                        label=["下一阶段","第十阶段"][idx] if not y else None)
                at_left=v<vals[1-idx]
                ax.annotate(f"{v:.2f}",(v,y+dy),xytext=(-9 if at_left else 9,0),
                            textcoords="offset points",va="center",ha="right" if at_left else "left",
                            color=col,fontsize=10.5,bbox=dict(facecolor="white",edgecolor="none",pad=.6))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,
               bbox_to_anchor=(.52,.087),frameon=False)
    fig.text(.04,.047,"横轴为对数尺度。两种干预使用同一固定竞争词。比较的是预测优势的数值，整题失答仍由原始判分器给出。",
             color=GRAY,fontsize=10.5)
    return fig


def coordinate(a):
    return np.arcsinh(np.asarray(a,float))


def restore_groups(row):
    x=np.array([int(row[k]) for k in ("prefix_only","each_alone","last_only","neither")])
    if x.sum()!=int(row["comparable"]) or not x.sum() or min(x)<0:
        raise ValueError("Invalid strict restorations")
    return x*100/x.sum()


def restore(plt,data):
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(1,2,figsize=(13.4,7.7))
    heading(fig,"05","固定首个出错位置，换回哪部分能恢复参考词？",
            "仅看终点失答中，两后端在该位置及之前一致、且退出时曾输出参考词的题。单独替换后，参考词须重新成为唯一首选。")
    fig.subplots_adjust(left=.19,right=.936,bottom=.213,top=.675,wspace=.23)
    colors=[BLUE,"#5FB5AD","#C35B29","#E0E7F0"]
    keys=("prefix_only","each_alone","last_only","neither")
    for j,(ax,subset) in enumerate(zip(axes,("all","repair"))):
        ys=np.r_[np.arange(4),np.arange(4)+5.25]
        ax.set(ylim=(8.94,-.8),xlim=(0,100))
        ax.set_yticks(ys,NAMES*2 if not j else [""]*8)
        ax.set_xticks(range(0,101,25),[f"{x}%" for x in range(0,101,25)])
        ax.tick_params(length=0,pad=9,labelsize=10.5)
        ax.set_title(["所有可比偏离","其中，偏离在原纠错位置"][j],pad=20,fontsize=13)
        ax.axhline(4.1,color=GRID,lw=.7)
        for z,y in enumerate(ys):
            s=list(SPLITS)[z//4]
            if not j and z%4==0:
                ax.text(-.36,y-.82,SPLITS[s],color=BLUE,weight="bold",size=11,transform=ax.get_yaxis_transform())
            r=one(data,arm=ARMS[z%4],split=s,when="final",subset=subset)
            v=restore_groups(r)
            for k,(x,w,color) in enumerate(zip(np.cumsum(v)-v,v,colors)):
                ax.barh(y,w,left=x,height=.62,color=color)
                if w>8:
                    ax.text(x+w/2,y,r[keys[k]],va="center",ha="center",fontsize=10,
                            color="white" if k in (0,2) else INK)
            ax.text(1.018,y,f'n={r["comparable"]}',va="center",fontsize=9.5,
                    transform=ax.get_yaxis_transform(),color=GRAY)
    labels=["仅换回旧前三轮有效","两种单换均有效","仅换回旧末轮有效","两种单换均未恢复"]
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,labels)],ncol=4,
               loc="lower center",bbox_to_anchor=(.52,.078),frameon=False,fontsize=10.5)
    fig.text(.04,.046,"柱长按该行可比题归一化，柱内为题数。两次替换都沿用相同的参考文本前缀。该词恢复后，整题仍可能答错。",
             color=GRAY,fontsize=10.5)
    return fig


def approximation(plt,risk):
    fig,axes=plt.subplots(1,3,figsize=(14.6,6.85))
    heading(fig,"04","从真实纠错风险到固定容量摘要",
            "训练池，每个点是一条轨迹上的一对前后阶段。横轴为前一步结果，纵轴为下一步估计。灰色斜线为两者相等。")
    cols=("actual_tail","approx_tail","upper","hashed","lowrank")
    table=select(risk,scope="task",split="train")
    scores=np.array([[float(r[k]) for k in cols] for r in table])
    lo=min(-.17,coordinate(scores).min()-.14)
    hi=max(1.5,coordinate(scores).max()+.25)
    available=sorted(set([-x for x in [100,10,3,1]]+[0,1,3,10,30,100,300,1000,3000,10000]))
    ticks=[v for v in available if lo<coordinate(v)<hi]
    fig.subplots_adjust(left=.053,right=.973,bottom=.243,top=.665,wspace=.21)
    for j,(ax,(x,y,xt,yt)) in enumerate(zip(axes,(
            (0,1,"实测尾均值","一阶尾均值"),(1,2,"一阶尾均值","精确矩上界"),
            (2,4,"精确矩上界","分桶与低秩压缩后")))):
        ax.set_title(["线性近似","矩上界","固定容量压缩"][j],pad=13,fontsize=13)
        ax.set(xlim=(lo,hi),ylim=(lo,hi))
        ax.set_aspect("equal")
        ax.set_xticks(coordinate(ticks),[str(v) for v in ticks])
        ax.set_yticks(coordinate(ticks),[str(v) for v in ticks])
        ax.set_xlabel(xt,labelpad=6)
        ax.set_ylabel(yt,labelpad=6)
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.grid(lw=.6,color=GRID)
        ax.plot([lo,hi],[lo,hi],color=GRAY,lw=1.)
        ax.axhline(coordinate(1),color=GRAY,lw=1,ls="--")
        ax.axvline(coordinate(1),color=GRAY,lw=1,ls="--")
        for k,arm in enumerate(ARMS):
            m=[r["arm"]==arm for r in table]
            v=coordinate(scores[m])
            ax.scatter(v[:,x],v[:,y],c=COLORS[k],s=20,marker=SYMBOLS[k],alpha=.7,
                       label=NAMES[k],linewidths=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",
               ncol=4,frameon=False,bbox_to_anchor=(.5,.075))
    fig.text(.04,.035,"两轴均作反双曲正弦变换，刻度标原值。虚线为触发边界 1。每点按同一任务中所选位置的最危险 10% 质量定义风险。",
             color=GRAY,fontsize=10)
    return fig


def switch_rates(row):
    n=int(row["n"])
    hits=np.array([int(row[f"restored_{k}"]) for k in (1,2,4,8)])
    sizes=np.array([int(row[f"min{k}"]) for k in range(1,5)])
    if (n<=0 or min(sizes)<0 or sizes.sum()!=n or min(hits)<0 or
            not max(hits)<=sizes[0]<=hits.sum()):
        raise ValueError("Inconsistent single and multi-call restorations")
    return 100*hits/n,100*sizes/n


def switches(plt,data):
    from matplotlib.patches import Patch,Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    fig,(left,right)=plt.subplots(1,2,figsize=(13.7,8.15))
    heading(fig,"06","只换回一轮时，各轮能恢复多少参考词？",
            "开发集。只看两后端偏离位置和错误词一致的失答。左图每格单独替换一次，右图穷举 16 种组合，再逐题取最少替换轮数。")
    fig.subplots_adjust(left=.223,right=.948,bottom=.214,top=.656,wspace=.16)
    ys=np.r_[np.arange(4),np.arange(4)+5.4]
    left.set(xlim=(0,4),ylim=(9.1,-.7))
    left.set_xticks(np.arange(4)+.5,["第 1 轮","第 2 轮","第 3 轮","第 4 轮"])
    left.xaxis.tick_top()
    right.set(xlim=(0,100),ylim=(9.1,-.7))
    right.set_xticks(range(0,101,25),[f"{x}%" for x in range(0,101,25)])
    right.xaxis.tick_top()
    cmap=LinearSegmentedColormap.from_list("recover",["#EFF4FA","#9AC7DF",BLUE])
    scale=[BLUE,"#409091","#D4AC61","#DDE5EE"]
    panels=[one(data,arm=arm,split="dev",when=w,subset="all",i="")
            for w in ("first","final") for arm in ARMS]
    for p,(ax,title) in enumerate(zip((left,right),("单独换回该轮的恢复率","最少替换轮数的分布"))):
        ax.set_title(title,fontsize=13,pad=15)
        ax.set_yticks(ys,[""]*8 if p else [f'{NAMES[j%4]}    {r["n"]:>3} 题' for j,r in enumerate(panels)])
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.axhline(4.2,color=GRID,lw=.7)
    for idx,(r,y) in enumerate(zip(panels,ys)):
        if idx%4==0:
            left.text(-.49,y-.84,["首次失答","终点失答"][idx//4],color=BLUE,weight="bold",size=11,
                      transform=left.get_yaxis_transform())
        hits,sizes=switch_rates(r)
        for j,v in enumerate(hits):
            left.add_patch(Rectangle((j+.013,y-.44),.974,.88,facecolor=cmap(v/100),edgecolor="none"))
            left.text(j+.5,y,f"{v:.1f}%",color="white" if v>73 else INK,ha="center",va="center",fontsize=10.5)
        for k,(start,w,c) in enumerate(zip(np.cumsum(sizes)-sizes,sizes,scale)):
            right.barh(y,w,height=.67,left=start,color=c)
            if w>=7:
                right.text(start+w/2,y,r[f"min{k+1}"],ha="center",va="center",
                           color="white" if k==0 else INK,fontsize=10)
    fig.legend(handles=[Patch(color=c,label=f"最少 {j+1} 轮") for j,c in enumerate(scale)],ncol=4,
               loc="lower center",bbox_to_anchor=(.737,.113),frameon=False,fontsize=9.5,columnspacing=1.)
    fig.text(.04,.143,"同一位置可被不同的单轮替换恢复，左图各行不求和。",fontsize=10.4,color=GRAY)
    fig.text(.04,.063,"右图柱内为题数。首次与终点失答可能重叠。只检查固定参考前缀下该词能否成为唯一首选，未用混合配置重新生成整题。",
             color=GRAY,fontsize=10.4)
    return fig


def precision_values(panels,index,row):
    x,y=[np.concatenate([d[k][index] for d in panels.values()]).astype(float)
         for k in ("delta","slope")]
    if (len(x)!=int(row["n"]) or x.shape!=y.shape or not np.isfinite([x,y]).all() or
        not np.isclose(np.linalg.norm(x-y)/np.linalg.norm(x),float(row["rmse_ratio"]))):
        raise ValueError("Scatter and reported RMSE do not agree")
    return x,y


def precision_plot(plt,table):
    from . import evidence
    fig,axes=plt.subplots(3,4,figsize=(15,12.6))
    heading(fig,"07","相同训练步在三种数值设置下的优势变化",
            "每个点为一个开发集抽中位置。横轴为实际变化，纵轴为步前方向导数。小图内两轴同尺度，斜线表示预测等于实测。")
    fig.subplots_adjust(left=.139,right=.969,bottom=.118,top=.716,hspace=.26,wspace=.26)
    modes=("bf16","fp32_rounded","fp32")
    names=("BF16 计算\n已舍入权重","FP32 计算\n已舍入权重","FP32 计算\nFP32 合并")
    for j,arm in enumerate(ARMS):
        folder=evidence.RECORDS
        meta=evidence.read(folder/f"{arm}-precision.json")
        panels=evidence.unpack(folder/f"{arm}-precision.npz",meta["file"])
        for i,mode in enumerate(modes):
            row=one(table,arm=arm,i="",mode=mode)
            x,y=precision_values(panels,i,row)
            top=float(np.max(np.abs([x,y])))
            scale=10**np.floor(np.log10(top))
            bound=np.ceil(top*1.03/scale*2)*scale/2
            ax=axes[i,j]
            ax.set(xlim=(-bound,bound),ylim=(-bound,bound),aspect="equal")
            ax.axvline(0,lw=.7,color=GRID)
            ax.axhline(0,lw=.7,color=GRID)
            ax.plot([-bound,bound],[-bound,bound],color=GRAY,lw=1.,ls="--")
            ax.scatter(x,y,color=COLORS[j],alpha=.48,s=11,linewidths=0)
            ax.text(.03,.93,'R = %.3f'%float(row["rmse_ratio"]),transform=ax.transAxes,color=INK,
                    va="center",fontsize=10)
            ticks=[-bound,0,bound]
            ax.set_xticks(ticks,[f"{t:g}" for t in ticks])
            ax.set_yticks(ticks,[f"{t:g}" for t in ticks])
            ax.tick_params(length=0,pad=4,labelsize=9)
            if i==0:
                ax.set_title(NAMES[j]+f'\n{len(x)} 题',pad=21,color=INK,fontsize=12.5)
            if j==0:
                ax.text(-.36,.5,names[i],transform=ax.transAxes,va="center",ha="right",
                        color=BLUE,fontsize=11.5,linespacing=1.5)
    fig.text(.04,.059,"R 为相对预测零变化的均方根误差。各小图保留全部点，范围依数据调整。前两行使用完全相同的合并矩阵。",
             color=GRAY,fontsize=11)
    fig.text(.04,.029,"仅复核第 15,600 至 15,601 步，投影覆盖四轮。三行均保留同一个冻结底座，FP32 运算可能使用不同计算内核。",
             color=GRAY,fontsize=11)
    return fig


def add_partition(r):
    parts = tuple(int(r[k]) for k in ("correct", "same", "other", "tie"))
    if min(parts) < 0 or sum(parts) != int(r["n"]):
        raise ValueError("Additive outcomes must partition the positions")
    return parts


def addition_plot(plt, data):
    fig = plt.figure(figsize=(14, 8.7))
    heading(fig, "08", "两处改动逐词相加后，参考词还能排第一吗？",
            "开发集终点失答。以退出模型为起点，加上只改前三轮、只改末轮各自产生的分数变化，再从整个词表中选出第一名。")
    ax = fig.add_axes([.04, .17, .92, .58])
    ax.set_xlim(0, 1)
    ax.set_ylim(-.65, 13.65)
    ax.axis("off")
    left, right = .255, .694
    colors = (TEAL, BLUE, "#CE7E27", "#BBC7D3")
    groups = (("all", "全部可比位置"), ("both", "两种单独替换都能恢复"),
              ("both_stable_wrong3", "再限原两轮均对、现第三轮错"))
    headers = ((.213, "位置数"), (.744, "参考词"), (.816, "实际错词"), (.894, "其他词"), (.972, "并列"))
    for x, text in headers:
        ax.text(x, 13.42, text, ha="center", va="center", color=INK, fontsize=11)
    for j, color in enumerate(colors):
        ax.plot([headers[j+1][0]-.021, headers[j+1][0]+.021], [13,13], color=color, lw=3.5)
    for t in range(5):
        ax.text(left + (right-left)*t/4, 13.42, f"{t*25}%", ha="center", va="center", color=GRAY)
    for b, (key, label) in enumerate(groups):
        y = 12.74 - 4.9*b
        ax.text(0, y+.49, label, va="center", color=BLUE, fontsize=11.5, weight="bold")
        if b:
            ax.plot([left, 1], [y+.49]*2, color=GRID, lw=.8)
        for j, arm in enumerate(ARMS):
            h = y-j*.96-.30
            row = one(data, arm=arm, when="final", i="", subset=key)
            counts = add_partition(row)
            n = sum(counts)
            ax.text(.164, h, NAMES[j], ha="right", va="center", color=INK, fontsize=11)
            ax.text(.213, h, str(n), ha="center", va="center", color=INK, fontsize=11)
            start = left
            for m, (v, color) in enumerate(zip(counts, colors, strict=True)):
                if v:
                    width = (right-left)*v/n
                    ax.barh(h, width, height=.59, left=start, color=color, edgecolor="none")
                    start += width
                ax.text(headers[m+1][0], h, str(v) if n else "—", va="center",
                        ha="center", fontsize=11, color=INK if v else GRAY)
            if not n:
                ax.text((right+left)*.5, h, "无符合条件的位置", ha="center", va="center", color=GRAY)
    fig.text(.04, .102, "每组横条显示四种首选结果的比例，右侧为位置数。并列单独计数。样本很少时优先看计数。", color=GRAY, fontsize=11)
    fig.text(.04, .055, "若参考词仍排第一，单靠两份分数变化相加不足以解释该处失答。只比较相同前缀上的读出，未用相加结果生成答案。", color=GRAY, fontsize=11)
    return fig


def run(out=REPORT):
    from experiments.long_training_retention.figures import setup,save
    plt=setup()
    for name,plot,path in (("loss-location",coverage,"summary/coverage.csv"),
                           ("forecast",forecast_plot,"forecast/metrics.csv"),
                           ("margin-error",slopes,"approximation/changes.csv"),
                           ("risk",approximation,"approximation/risk.csv"),
                           ("restoration",restore,"summary/restorations.csv"),
                           ("equal-calls",switches,"summary/calls.csv"),
                           ("precision",precision_plot,"approximation/precision.csv"),
                           ("additive",addition_plot,"summary/addition.csv")):
        save(plt,plot(plt,rows(out/path)),out/"figures",name)
        print(name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=REPORT)
    run(**vars(cli.parse_args()))
