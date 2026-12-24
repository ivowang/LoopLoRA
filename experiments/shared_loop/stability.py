"""What happened to each question between its acquisition and the last stage?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np

from looplora import run
from looplora.crg_scoring import score_crg_example
from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task, task_metric
from experiments.working_memory.report import NAMES, csv_file, table
from .protocol import BENCHES, MODELS, CORE, read, recipe, reference
from .report import LABEL, HOST, REFERENCES, OUTPUT, predictions


def transitions(values, binary):
    if (values.ndim != 2 or not all(values.shape) or not ((values >= 0.) & (values <= 1.)).all()
            or (binary and not np.isin(values, [0,1]).all())):
        raise ValueError("Invalid score path.")
    start, end = values[0], values[-1]
    initial = start == 1.
    last = end == 1.
    ever_lost = initial & (values == 0.).any(0)
    delta = 100*(end-start)
    def count(x):
        return int(np.count_nonzero(x)) if binary else None
    return dict(n=len(start), I=100*float(start.mean()), F=100*float(end.mean()),net_loss=float(-delta.mean()),
                down=float(np.maximum(-delta,0.).mean()),up=float(np.maximum(delta,0.).mean()),
                initial_correct=count(initial), lost=count(initial & ~last), gained=count(last & ~initial),
                ever_lost=count(ever_lost), recovered=count(ever_lost & last), always=count(initial & ~ever_lost))


def omit(tasks, immediate, final):
    if (len(tasks)<3 or len(tasks)!=len(immediate) or len(tasks)!=len(final) or immediate[-1]!=final[-1]):
        raise ValueError("Cannot omit a task from this trajectory.")
    rows = []
    for i,task in enumerate(tasks):
        other = [j for j in range(len(tasks)) if j!=i]
        rows.append(dict(omit=task,F=fmean(final[j] for j in other), I=fmean(immediate[j] for j in other),
                         L=fmean(immediate[j]-final[j] for j in other if j < len(tasks)-1)))
    return rows


def question_scores(model,bench,arm,task,i,targets,mark):
    path = predictions(model,bench,arm,i,task)
    rows = read(path)
    if (run.dataset_hash(path) != mark["predictions_sha256"] or len(rows) != len(targets)
            or any(r["id"] != t["id"] or r["finish_reason"] not in ("stop","length")
                   for r,t in zip(rows,targets,strict=True))):
        raise ValueError("Misaligned or modified answer file.")
    text = [r["prediction"] for r in rows]
    tag = dict(model=model,benchmark=bench,method=arm,stage=i,task=task)
    sensitivity = tag | dict(n=len(rows), at_cap=sum(r["finish_reason"]=="length" for r in rows))
    if bench == "crg":
        valid, correct = np.array([score_crg_example(task,x,t) for x,t in zip(text,targets,strict=True)]).T
        values = correct.astype(float)
        if (correct & ~valid).any():
            raise ValueError("Wrong format attribution.")
        sensitivity.update(correct=int(correct.sum()),invalid=int((~valid).sum()),valid_wrong=int((valid & ~correct).sum()))
    else:
        values = np.array([score_task(task,[x],[t]) for x,t in zip(text,targets,strict=True)])
        if task.casefold() in TRACE_EXACT_MATCH_TASKS:
            trimmed = score_task(task,[s.strip() for s in text],[t | {"target":t["target"].strip()} for t in targets])
            sensitivity.update(trimmed=100*trimmed,trim_gain=100*(trimmed-values.mean()))
    sensitivity["strict"] = 100*float(values.mean())
    if not np.isclose(mark["score"],values.mean(),atol=1e-10,rtol=0):
        raise ValueError("The item decomposition changed a task score.")
    return values, sensitivity


def analyze(job):
    model,bench,arm = job
    cfg = recipe(model,bench,"lag")
    data = read(OUTPUT/f"{model}-{bench}"/f"{arm}.json")
    order = data["order"]
    if order != reference(model,bench,"lora")[0]["order"]:
        raise ValueError("Different task sequence.")
    results, supplemental = [], []
    base = dict(model=model,benchmark=bench,method=arm)
    for i,task in enumerate(order,1):
        targets = run.evaluation_records(cfg,Path(cfg.manifest),task,cfg.train_depth)
        values = []
        for j in range(i,len(order)+1):
            value,sensitive = question_scores(model,bench,arm,task,j,targets,data["matrix"][str(j)][task])
            values.append(value)
            supplemental.append(sensitive)
        row = transitions(np.asarray(values),task_metric(task)=="accuracy")
        if row["initial_correct"] is not None:
            if (row["lost"] + row["recovered"] != row["ever_lost"]
                    or row["ever_lost"]+row["always"] != row["initial_correct"]):
                raise ValueError("Incorrect recovery counts.")
        results.append(base | dict(task=task,stage=i) | row)
    removed = [base | x for x in omit(order,[x["I"] for x in results],[x["F"] for x in results])]
    if not np.isclose(fmean(x["net_loss"] for x in results[:-1]),data["summary"]["L"],atol=1e-9,rtol=0):
        raise ValueError("Item loss does not agree with negative BWT.")
    return results, supplemental, removed


def publish(out, arms):
    items, sensitive, removed = ([r for job in out for r in job[i]] for i in range(3))
    csv_file(OUTPUT/"item-changes.csv",items)
    columns = list(dict.fromkeys(c for r in sensitive for c in r))
    csv_file(OUTPUT/"format-checks.csv",[{k:r.get(k,"") for k in columns} for r in sensitive])
    csv_file(OUTPUT/"omit-one.csv",removed)
    overview, shifts = [], []
    for m in MODELS:
        for b in BENCHES:
            def selected(data,arm):
                return [x for x in data if (x["model"],x["benchmark"],x["method"]) == (m,b,arm)]
            for arm in (*REFERENCES,*arms):
                old = selected(items,arm)[:-1]
                loss = [fmean(x[k] for x in old) for k in ("down","up","net_loss")]
                if b=="crg":
                    totals = [sum(r[k] for r in old) for k in ("initial_correct","ever_lost","recovered","lost","gained")]
                    if (not np.isclose(loss[-1],(totals[-2]-totals[-1])/36.,atol=1e-8)
                            or totals[1]-totals[2] != totals[3]):
                        raise ValueError("Gross losses and gains do not reconcile.")
                    overview.append([NAMES[m],LABEL[arm],*totals,*[f"{v:.3f}" for v in loss]])
                if arm in arms:
                    pairs = list(zip(selected(removed,arm),selected(removed,HOST[arm]),strict=True))
                    if any(x["omit"] != y["omit"] for x,y in pairs):
                        raise ValueError("Omitted different columns.")
                    deltas = [x["F"]-y["F"] for x,y in pairs]
                    loss_deltas = [x["L"]-y["L"] for x,y in pairs]
                    shifts.append([f"{NAMES[m]} · {b.upper()}",LABEL[arm],LABEL[HOST[arm]],
                                   *[f"{x:+.3f}" for x in (min(deltas),max(deltas),min(loss_deltas),max(loss_deltas))]])
    text = ["# 旧题失答和逐项剔除",
            "[矩阵与总表](overview.md) · [逐任务失答及连续分数变化](item-changes.csv) · "
            "[输出格式与截断](format-checks.csv) · [逐项剔除](omit-one.csv) · [共同即时正确子集](paired.md)",
            "## CRG 旧九项，共 3,600 道题",
            "即时正确为刚学完时答对。曾失答为这些题中后续至少一次答错，恢复为其中最终答对，"
            "末次失答为最终仍答错。新增为即时答错且最终答对。降分和升分均取正数，净遗忘等于降分减升分，单位百分点。",
            table(["底座","方法","即时正确","曾失答","恢复","末次失答","新增","降分","升分","净遗忘"],
                  overview,left=2),
            "## 依次剔除一个任务的配对差值范围",
            "按列排除一个评测任务，保留原始训练过程和最后阶段。旧项净遗忘始终只在原先的前 T−1 项中聚合。"
            "每行列出历次剔除下的极值，单位百分点。未重新训练。",
            table(["设置","方法","参照","ΔF 最小","ΔF 最大","ΔL 最小","ΔL 最大"],shifts,left=3),
            "TRACE 的 ROUGE-L、编辑相似度和 SARI 先计算每题的正、负变化，再对题取平均。"
            "格式表保留严格得分，四个整串匹配任务另外剔除预测和目标两端空白复算。CRG 另列未通过格式和格式有效但答案错误的数量。"]
    (OUTPUT/"stability.md").write_text("\n\n".join(text)+"\n")


def main(extra=("protect-sd-lora",),workers=4):
    arms = (*CORE,*extra)
    jobs = [(m,b,a) for m in MODELS for b in BENCHES for a in (*REFERENCES,*arms)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        publish(list(pool.map(analyze,jobs)),arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extra",nargs="+",default=["protect-sd-lora"])
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    main(tuple(args.extra),args.workers)
