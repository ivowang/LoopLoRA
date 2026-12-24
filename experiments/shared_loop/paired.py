"""Matched prompt-cluster intervals and common-correct CRG transitions."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from looplora import run
from looplora.backends import model_snapshot
from experiments.working_memory import features, protocol as wm
from experiments.working_memory.report import BENCH_LABEL, NAMES, csv_file, table
from .protocol import CORE, BENCHES, MODELS, read, reference
from .report import HOST, LABEL, OUTPUT, REFERENCES, change, predictions, precision, summarize

uncertainty = import_module("experiments.fisher-paths-seed11.uncertainty")
METRICS = ("F", "I", "L", "oldF", "oldI", "last")


def retention(a,b):
    if (a.ndim != 2 or a.shape[1] != 2 or not len(a) or b.shape != a.shape
            or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all()):
        raise ValueError("Expected paired binary acquisition and final correctness decisions.")
    acquired, final = a.astype(bool).T
    before, control = b.astype(bool).T
    common = acquired & before
    def n(mask):
        return int(np.count_nonzero(mask))
    return dict(n=len(a), common=n(common), lost_treatment=n(common & ~final), lost_control=n(common & ~control),
                retained_both=n(common & control & final), lost_both=n(common & ~control & ~final),
                only_treatment=n(common & final & ~control), only_control=n(common & ~final & control),
                both_at_end=n(final & control),final_gain=n(final & ~control), final_loss=n(~final & control))


def intervals(order, answers, ids, comparisons, draws=2000):
    n = len(order)
    if (n < 2 or len(ids) != n or not comparisons or any(set(row) != set(order) for row in answers.values())):
        raise ValueError("Missing stages, prompts, or tasks.")
    pairs = []
    for task,clusters in zip(order,ids,strict=True):
        values = {}
        end = task == order[-1]
        mult = 0 if end else n/(n-1)
        for label, matrix in answers.items():
            entry = matrix[task]
            if entry.shape != (len(clusters),2) or not len(entry) or not ((entry>=0)&(entry<=1)).all():
                raise ValueError("Unaligned scores.")
            immediate, final = entry.T
            if end and not np.array_equal(immediate,final):
                raise ValueError("The last task is measured only once.")
            values[label] = 100*np.column_stack((final, immediate, (immediate-final)*mult, final*mult,
                                                 immediate*mult, final*n*int(end)))
        diff = np.column_stack([values[a]-values[b] for a,b in comparisons])
        pairs.append(np.stack((diff,np.zeros_like(diff)),axis=1))
    estimates = uncertainty.analysis.bootstrap(pairs, group_ids=ids, draws=draws, seed=11)
    rows = np.stack([x[1] for x in estimates],axis=1).reshape(len(comparisons),len(METRICS),3)
    return {f"{a}/{b}":dict(zip(METRICS,row.tolist(),strict=True)) for (a,b),row in zip(comparisons,rows,strict=True)}


def tie(model,bench,tokenizer,arms):
    cfg = wm.recipe(model,bench,"wm")
    receipt = features.receipt(cfg,bench)
    order = reference(model,bench,"lora")[0]["order"]
    labels = (*REFERENCES,*arms)
    data = {a:read(OUTPUT/f"{model}-{bench}/{a}.json") for a in labels}
    comparisons = [(a,b) for a in arms for b in REFERENCES]
    comparisons += [(a,"lag") for a in arms if a in CORE and a != "lag"]
    comparisons += [(a,b) for a,b in (("lag-sd-lora","protect-sd-lora"),("lag-inflora","protect-inflora"),
                                      ("lag","now2"),("lag","single"),("lag-lora","single")) if b in arms]
    answers, clusters, populations = {a:{} for a in labels}, [], []
    for arm,record in data.items():
        if (record["order"] != order or record["model"] != model or record["benchmark"] != bench
                or record["arm"] != arm or record["summary"] != summarize(order,record["frozen"],record["matrix"])):
            raise ValueError("Different matrix and item records.")
    for i,task in enumerate(order,1):
        rows = run.evaluation_records(cfg,Path(cfg.manifest),task,cfg.train_depth)
        ids = features.eval_inputs(tokenizer,cfg,task,rows)
        features.load_keys(cfg,receipt,task,cfg.eval_split,ids)
        cluster = uncertainty.analysis.clusters(ids)
        clusters.append(cluster)
        populations.append(dict(model=model,benchmark=bench,task=task,n=len(rows),clusters=len(set(cluster))))
        for arm in labels:
            values = {j:uncertainty.individual(predictions(model,bench,arm,j,task), task,rows,
                                              data[arm]["matrix"][str(j)][task])
                      for j in dict.fromkeys((i,len(order)))}
            answers[arm][task] = np.column_stack((values[i],values[len(order)]))
    result = intervals(order,answers,clusters,comparisons)
    attribution, acquisition = [], []
    for a,b in comparisons:
        index = dict(model=model, benchmark=bench, method=a, control=b)
        expected = change(data[a]["summary"], data[b]["summary"],len(order))
        for key, values in result[f"{a}/{b}"].items():
            if not np.isclose(values[0], expected[key], atol=1e-8,rtol=0.) or values[1] > values[2]:
                raise ValueError("Paired score does not reconstruct the trajectory contrast.")
        for t in order:
            immediate, last = (100 * (answers[a][t] - answers[b][t])).mean(0)
            attribution.append(index | dict(task=t, delta_immediate=immediate, delta_final=last,
                                             delta_loss=immediate-last, contribution=last/len(order)))
        if bench == "crg":
            old_a, old_b = (np.vstack([answers[m][t] for t in order[:-1]]) for m in (a,b))
            combined = retention(old_a,old_b)
            if (combined["n"] != 3600
                    or not np.isclose((combined["final_gain"]-combined["final_loss"])/36.,expected["oldF"])):
                raise ValueError("Paired decisions differ from old-task scores.")
            acquisition.append(index | dict(task="old") | combined)
            for t in order[:-1]:
                acquisition.append(index | dict(task=t) | retention(answers[a][t],answers[b][t]))
    return result, attribution, acquisition, populations


def publish(results, by_task, common, sizes):
    run.write_json(OUTPUT/"paired.json", results)
    csv_file(OUTPUT/"task-contributions.csv",by_task)
    csv_file(OUTPUT/"crg-retention.csv",common)
    csv_file(OUTPUT/"test-clusters.csv",sizes)
    entries = []
    displays = []
    for model in MODELS:
        for bench in BENCHES:
            d = precision(bench)
            values = results[f"{model}-{bench}"]
            for key,fields in values.items():
                a,b = key.split("/")
                for k,(point,lo,hi) in fields.items():
                    entries.append(dict(model=model,benchmark=bench,method=a,control=b,metric=k,delta=point,lower=lo,upper=hi))
                if HOST[a] != b and b in REFERENCES:
                    continue
                def interval(k):
                    x,lo,hi = fields[k]
                    return f"{x:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"
                displays.append([f"{NAMES[model]} · {BENCH_LABEL[bench]}",LABEL[a],LABEL[b],*[interval(k)
                                 for k in ("F","I","L","oldF")]])
    csv_file(OUTPUT/"intervals.csv",entries)
    lines = ["# 逐题配对复核", "[主表与矩阵](overview.md) · [所有方法差值](intervals.csv) · "
             "[逐任务贡献](task-contributions.csv) · [逐任务失答](crg-retention.csv) · [提示簇计数](test-clusters.csv)",
             "在每个模型和任务内，按实际分词和截断后的完全相同提示聚类。每次重抽整个提示簇。"
             "同一抽样同时用于所有方法和刚学完、最终两个检查点。每个任务等权，种子 11，2,000 次，"
             "百分位区间 95%。这些区间仅描述固定训练轨迹下的测试样本波动，未校正多重比较，不包含训练或顺序方差。",
             "Δ 按左列方法减参照，单位为百分点。净遗忘 ΔL 为负表示旧任务损失减小。"
             "CSV 另列每种新方法相对全部五个原方法的差值。",
             table(["设置","方法","参照","ΔF","ΔI","ΔL","Δ旧项最终"],displays,left=3),
             "## CRG 共同即时正确题的去向",
             "仅计前九项。集合由两组在各题刚学完时均答对的题构成，随配对变化。"
             "分别列出这批题在最终阶段是否仍答对。全体旧题新增与失去按末阶段两方法比较，以 3,600 题为分母。",
             table(["底座","方法","参照","共同答对","均保留","仅方法保留","仅参照保留","均失答","全体新增","全体失去"],[
                 [NAMES[r["model"]], LABEL[r["method"]], LABEL[r["control"]],
                  *[r[k] for k in ("common","retained_both","only_treatment","only_control","lost_both",
                                   "final_gain","final_loss")]] for r in common
                 if r["task"]=="old" and r["control"]==HOST[r["method"]]],left=3)]
    (OUTPUT/"paired.md").write_text("\n\n".join(lines)+"\n")


def main(extra=("protect-sd-lora",)):
    from transformers import AutoTokenizer
    results, by_task, common, sizes = {}, [], [], []
    for model in MODELS:
        folder = model_snapshot(model,wm.recipe(model,"trace","wm").cache_dir)
        tok = AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=model=="ouro")
        for b in BENCHES:
            result, rows, old, groups = tie(model,b,tok,(*CORE,*extra))
            results[f"{model}-{b}"] = result
            by_task.extend(rows)
            common.extend(old)
            sizes.extend(groups)
            run.event("paired",model=model,benchmark=b)
    publish(results,by_task,common,sizes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extra",nargs="+",default=["protect-sd-lora"])
    main(tuple(p.parse_args().extra))
