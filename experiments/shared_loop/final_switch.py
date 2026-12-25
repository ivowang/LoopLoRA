"""Exploratory paired retention at the final task boundary, across complete matrices."""
from pathlib import Path
from statistics import fmean

import numpy as np

from experiments.working_memory.report import csv_file, table
from looplora import run
from looplora.scoring import task_metric
from .paired import retention
from .protocol import read, recipe, reference
from .report import LABEL, OUTPUT, summarize
from .stability import question_scores, transitions

PAIRS = (("lag","lora"),("lag-lora","lora"),("protect-sd-lora","sd-lora"),
         ("lag-sd-lora","sd-lora"),("lag-sd-lora","protect-sd-lora"),("lag-inflora","inflora"))
COUNTS = ("common","retained_both","only_treatment","only_control","lost_both")
POINTS = ("treatment_change","control_change","treatment_loss","control_loss","overlap_loss")


def compare(a,b,binary):
    """Columns are scores at T-1, T. A change is signed, a loss is nonnegative."""
    if a.shape != b.shape or a.ndim!=2 or a.shape[1]!=2:
        raise ValueError("Need aligned pairs of last two task scores.")
    sides = [transitions(x.T,binary) for x in (a,b)]
    left,right = (x[:,0]-x[:,1] for x in (a,b))
    overlap = float(100*np.maximum(0,np.minimum(left,right)).mean())
    counts = dict.fromkeys(COUNTS)
    if binary:
        paired = retention(a,b)
        counts = {k:paired[k] for k in COUNTS}
        if (counts["common"] != sum(counts[k] for k in COUNTS[1:])
                or abs(overlap*len(a)/100-counts["lost_both"])>1e-8):
            raise ValueError("Nonpartition of the jointly correct inputs.")
    return dict(n=len(a),**counts,treatment_change=-sides[0]["net_loss"],control_change=-sides[1]["net_loss"],
                treatment_loss=sides[0]["down"],control_loss=sides[1]["down"],overlap_loss=overlap)


def pool(rows):
    binary = [r for r in rows if r["common"] is not None]
    return dict(old_items=sum(r["n"] for r in rows),binary_items=sum(r["n"] for r in binary),
                **{k:sum(r[k] for r in binary) for k in COUNTS},
                **{k:fmean(r[k] for r in rows) for k in POINTS})


def case(model,bench):
    cfg = recipe(model,bench,"lag")
    order = reference(model,bench,"lora")[0]["order"]
    last = len(order)
    arms = sorted({k for pair in PAIRS for k in pair})
    records = {a:read(OUTPUT/f"{model}-{bench}"/f"{a}.json") for a in arms}
    for arm,r in records.items():
        if ((r["model"],r["benchmark"],r["arm"],r["order"])!=(model,bench,arm,order)
                or r["summary"]!=summarize(order,r["frozen"],r["matrix"])):
            raise ValueError("Wrong matrix.")
    items,groups = [],[]
    splits = {pair:[] for pair in PAIRS}
    for task in order[:-1]:
        targets = run.evaluation_records(cfg,Path(cfg.manifest),task,cfg.train_depth)
        if len({t["id"] for t in targets}) != len(targets):
            raise ValueError("Duplicate evaluation identity.")
        values = {a:np.column_stack([question_scores(model,bench,a,task,i,targets,r["matrix"][str(i)][task])[0]
                                     for i in (last-1,last)]) for a,r in records.items()}
        for pair in PAIRS:
            row = compare(*(values[k] for k in pair),task_metric(task)=="accuracy")
            splits[pair].append(dict(task=task,metric=task_metric(task)) | row)
    for (a,b),rows in splits.items():
        tag = dict(model=model,benchmark=bench,final_task=order[-1],method=a,control=b)
        group = pool(rows)
        for name,arm in (("treatment_change",a),("control_change",b)):
            M = records[arm]["matrix"]
            direct = 100*fmean(M[str(last)][k]["score"]-M[str(last-1)][k]["score"] for k in order[:-1])
            if abs(group[name]-direct)>1e-8:
                raise ValueError("Last-switch change differs from matrix.")
        items.extend(tag | r for r in rows)
        groups.append(tag | group)
    return items,groups


def main():
    tasks,summary = [],[]
    doc = ["# 最后一次切换中保留了哪些旧题",
           "[按方法对](final-switch.csv) · [逐任务](final-switch-tasks.csv) · [完整矩阵](overview.md) · [从首次学完到最后的轨迹](stability.md)",
           "探索性复核。比较最后一个任务训练前后，TRACE 为第 7、8 段，CRG 为第 9、10 段。只看此前已经训练过的任务。每一对方法单独取交集，各行分母随方法变化。",
           "前五列题数只在二值评分任务上计算。TRACE 包含 C-STANCE、FOMC、ScienceQA、NumGLUE-cm 和 NumGLUE-ds，CRG 包含前九项。以切换前双方答对的共同题目为分母，统计切换后双方答对、仅方法答对、仅参照答对和双方失答。合计按题数加总。不能直接对应任务等权的净遗忘。",
           "分差列为末阶段减前一阶段，按全部旧任务等权，单位为百分点，包含连续分数。共同下降为每题两方的正向损失中较小的值，若任一方未下降则取零。先在每个旧任务内平均，再对旧任务等权。此量不抵消同时发生的得分上升。"]
    for model in ("ouro","inkling"):
        for bench in ("trace","crg"):
            records,rows = case(model,bench)
            tasks.extend(records)
            summary.extend(rows)
            doc.extend([f"## {model.title()} · {bench.upper()} · {rows[0]['final_task']}",
                        table(["方法","参照","共同答对","双方保留","仅方法","仅参照","双方失答","方法分差","参照分差","共同下降"],
                              [[LABEL[r["method"]],LABEL[r["control"]],*[r[k] for k in COUNTS],
                                f'{r["treatment_change"]:+.2f}',f'{r["control_change"]:+.2f}',f'{r["overlap_loss"]:.2f}']
                               for r in rows],2)])
    if len(summary)!=24 or len(tasks)!=192:
        raise ValueError("Incomplete final-switch panel.")
    csv_file(OUTPUT/"final-switch.csv",summary)
    csv_file(OUTPUT/"final-switch-tasks.csv",tasks)
    (OUTPUT/"final-switch.md").write_text("\n\n".join(doc)+"\n")


if __name__ == "__main__":
    main()
