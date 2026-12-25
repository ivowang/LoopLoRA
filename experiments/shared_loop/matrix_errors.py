"""Post-hoc breakdown of the two matrix tasks using archived CRG test outputs."""
import csv
from math import isclose
from pathlib import Path
from statistics import fmean

from experiments.working_memory.report import csv_file, table
from looplora import run
from looplora.crg_scoring import CRG_TASKS, _parse_matrix, _WHITESPACE, score_crg_example
from .protocol import check_data
from .report import CORE, LABEL, MODELS, OUTPUT, REFERENCES, predictions, read, recipe

ARMS = (*REFERENCES, "protect-sd-lora", *CORE)
TASKS = ("binary_matrix", "rotate_matrix")
PAIR = ("lag-inflora", "inflora")
KINDS = ("correct", "invalid", "copy_error", "other_error")


def evaluate(task, record, answer):
    """Reparse with the CRG scorer. Only a valid, incorrect output can be a copy error."""
    if task not in TASKS:
        raise ValueError("This diagnostic is specific to matrix tasks.")
    matrix = record["metadata"]["matrix"]
    n = len(matrix)
    valid, exact = score_crg_example(task, answer, record)
    predicted = _parse_matrix(answer.strip(_WHITESPACE), n) if valid else None
    truth = _parse_matrix(record["target"].strip(_WHITESPACE), n)
    if (not truth or not score_crg_example(task, record["target"], record)[1]
            or valid != (predicted is not None) or exact != (predicted == truth)):
        raise ValueError("Target or parsed answer disagrees with the CRG scorer.")
    kind = "correct" if exact else ("invalid" if not valid else
                                   ("copy_error" if predicted == matrix else "other_error"))
    matches = [(task == "binary_matrix" and cell >= 2, valid and predicted[i][j] == cell)
               for i, row in enumerate(truth) for j, cell in enumerate(row)]
    return dict(id=record["id"], cells=n*n, correct_cells=sum(ok for _, ok in matches),
                far_cells=sum(far for far, _ in matches), correct_far=sum(far and ok for far, ok in matches),
                **{k: int(kind == k) for k in KINDS})


def aggregate(cases, subset=None):
    index = {x["id"]: x for x in cases}
    if (not cases or len(index) != len(cases) or
            (subset is not None and (not subset or not subset <= index.keys()))):
        raise ValueError("Inconsistent question coverage.")
    rows = cases if subset is None else [x for x in cases if x["id"] in subset]
    counts = {k: sum(r[k] for r in rows) for k in (*KINDS, "cells", "correct_cells", "far_cells", "correct_far")}
    if sum(counts[k] for k in KINDS) != len(rows):
        raise ValueError("Nonexclusive error categories.")
    return dict(n=len(rows), **counts, pass_pct=100*counts["correct"]/len(rows),
                cell_pct=100*fmean(r["correct_cells"]/r["cells"] for r in rows),
                far_pct=100*counts["correct_far"]/counts["far_cells"] if counts["far_cells"] else None)


def archive(name):
    with (OUTPUT / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def index_unique(rows, fields, expected):
    result = {tuple(row[f] for f in fields): row for row in rows}
    if len(result) != len(rows) or len(rows) != expected:
        raise ValueError("Wrong number of distinct archive rows.")
    return result


def load(task, model, arm, j, targets, mark):
    path = predictions(model, "crg", arm, j, task)
    if run.dataset_hash(path) != mark["predictions_sha256"]:
        raise ValueError("Wrong prediction file.")
    cases = []
    for row, target in zip(read(path), targets, strict=True):
        case = evaluate(task, target, row["prediction"])
        if (case["id"] != row["id"] or case["correct"] != row["correct"]
                or case["invalid"] != (not row["format_valid"])):
            raise ValueError("Row identity or grading disagreement.")
        cases.append(case)
    return cases


def analyze(model, task, previous, retained):
    cfg = recipe(model, "crg", "lag")
    targets = run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth)
    start = CRG_TASKS.index(task)+1
    if len(targets) != 400:
        raise ValueError("Wrong CRG denominator.")
    records, matched = [], {}
    for arm in ARMS:
        main = read(OUTPUT / f"{model}-crg" / f"{arm}.json")
        if tuple(main["order"]) != CRG_TASKS:
            raise ValueError("Wrong acquisition index.")
        for j in range(start, len(CRG_TASKS)+1):
            mark = main["matrix"][str(j)][task]
            cases = load(task, model, arm, j, targets, mark)
            count = aggregate(cases)
            tag = dict(model=model, task=task, method=arm, stage=j, learned=CRG_TASKS[j-1])
            ref = previous[model, task, arm, str(j)]
            if (not isclose(mark["score"]*100, count["pass_pct"], abs_tol=1.e-8, rel_tol=0)
                    or tuple(int(ref[k]) for k in ("correct", "invalid", "valid_wrong"))
                    != (count["correct"], count["invalid"], count["copy_error"]+count["other_error"])):
                raise ValueError("Disagreement with the full-stage report.")
            records.append(tag | dict(cohort="all") | count)
            if arm in PAIR:
                matched[arm, j] = tag, cases
    shared = set.intersection(*[{r["id"] for r in matched[arm, start][1] if r["correct"]} for arm in PAIR])
    pair = retained[model, task]
    if len(shared) != int(pair["common"]):
        raise ValueError("Different paired cohort.")
    for (arm, j), (tag, cases) in matched.items():
        count = aggregate(cases, shared)
        if j == len(CRG_TASKS):
            col = "lost_treatment" if arm == PAIR[0] else "lost_control"
            if count["n"]-count["correct"] != int(pair[col]):
                raise ValueError("Disagreement with the paired endpoint.")
        records.append(tag | dict(cohort="common") | count)
    return records


def render(rows):
    parts = [
        "# CRG 两项矩阵任务的答案变化",
        "[十项全表](overview.md) · [逐阶段计数](matrix-errors.csv) · [旧题配对](crg-retention.csv) · "
        "[评分格式](format-checks.csv) · [复算](../matrix_errors.py)",
        "这是查看全表后的探索性拆分。使用测试集原有贪心生成，不增减主分中的题目。每项 400 题。"
        "每次按原规则检验格式与整题正确性。正确、格式无效、照抄错误和其他有效错误互斥。"
        "照抄错误指解析后等于输入矩阵，且与正确答案不同。输入本身就是答案时记正确。"
        "这一定义描述可观测输出，不能区分模型内部计算过程。",
        "单元格正确率先在每题内平均，再对题等权，格式无效的题记零。"
        "距离至少 2 限于 binary_matrix，按所有参考答案中到最近零点距离至少为 2 的位置合并计数，"
        "格式无效也保留在分母中。这些位置的正确值一定与二元输入不同。主表仍按整题 pass@1。",
        "## 完整题集",
    ]

    def pair(a, b, field, pct=False):
        if pct:
            return f"{a[field]:.2f} → {b[field]:.2f}"
        return f"{a[field]} → {b[field]}"

    for task in TASKS:
        start = CRG_TASKS.index(task) + 1
        parts.append(f"### {task}，阶段 {start} → 10")
        columns = ["底座", "方法", "答对", "无效", "照抄错误", "其他有效错误", "单元格 %"]
        if task == TASKS[0]:
            columns.append("距离至少 2 的位置 %")
        cells = []
        for model in MODELS:
            for arm in ARMS:
                block = [r for r in rows if (r["cohort"], r["model"], r["task"], r["method"])
                         == ("all", model, task, arm)]
                first, last = block[0], block[-1]
                line = [model.capitalize(), LABEL[arm], *[pair(first, last, k) for k in KINDS],
                        pair(first, last, "cell_pct", True)]
                if task == TASKS[0]:
                    line.append(pair(first, last, "far_pct", True))
                cells.append(line)
        parts.append(table(columns, cells, left=2))
    parts.extend(["## 两组刚学完时共同答对的题",
                  "仅在同一底座和任务内取 Lag + InfLoRA 与 InfLoRA 刚学完时正确题的交集。"
                  "下表是最后阶段的计数。CSV 中 all 和 common 分别对应全体题与固定交集。"])
    parts.append(table(["底座", "任务", "方法", "共同答对", "最终答对", "无效", "照抄错误", "其他有效错误"],
                       [[r["model"].capitalize(), r["task"], LABEL[r["method"]], r["n"], *[r[k] for k in KINDS]]
                        for r in rows if r["cohort"] == "common" and r["stage"] == len(CRG_TASKS)], left=3))
    return "\n\n".join(parts)+"\n"


def main():
    for model in MODELS:
        check_data(recipe(model, "crg", "lag"), "crg", ["test"])
    previous = index_unique([r for r in archive("format-checks.csv") if r["benchmark"] == "crg"
                             and r["task"] in TASKS], ("model", "task", "method", "stage"), 220)
    retained = index_unique([r for r in archive("crg-retention.csv") if r["method"] == PAIR[0]
                             and r["control"] == PAIR[1] and r["task"] in TASKS], ("model", "task"), 4)
    rows = [r for model in MODELS for task in TASKS for r in analyze(model, task, previous, retained)]
    if len(rows) != 264 or sum(r["n"] for r in rows if r["cohort"] == "all") != 88000:
        raise ValueError("Incomplete matrix diagnostics.")
    csv_file(OUTPUT / "matrix-errors.csv", rows)
    (OUTPUT / "matrix-errors.md").write_text(render(rows))


if __name__ == "__main__":
    main()
