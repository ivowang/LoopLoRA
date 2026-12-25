"""Exploratory sensitivity of TRACE retention to exact-match boundary whitespace."""
import csv
from pathlib import Path

import numpy as np

from looplora import run
from looplora.backends import model_snapshot
from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task, task_metric
from experiments.working_memory import features, protocol as wm
from experiments.working_memory.report import csv_file, table
from . import paired
from .final_switch import COUNTS, PAIRS
from .protocol import read
from .report import OUTPUT, predictions
from .result_view import LABELS, equal, pairs

METRICS = (*paired.METRICS, "boundary")
RULES = ("strict", "trimmed", "strict_minus_trimmed")


def trimmed(task, answers, refs, raw):
    """Do not parse the first word, change case, or remove interior whitespace."""
    if (task.casefold() not in TRACE_EXACT_MATCH_TASKS or any(not y.strip() for y in refs)
            or len(answers) != len(refs) or raw.shape != (len(refs),)):
        raise ValueError("Need nonblank targets for one of the four exact-match tasks.")
    direct = np.array([bool(x) and x == y for x, y in zip(answers, refs, strict=True)])
    if not np.array_equal(raw, direct):
        raise ValueError("Raw and official string scores differ.")
    return np.array([score_task(task, [x.strip()], [{"target": y.strip()}])
                     for x, y in zip(answers, refs, strict=True)])


def columns(immediate, previous, final, n, last):
    """Per-item values before task means. Zero out the last task in old-task averages."""
    if (n < 2 or last != (previous is None) or immediate.shape != final.shape
            or (last and not np.array_equal(immediate, final))
            or (not last and previous.shape != final.shape)):
        raise ValueError("Need corresponding acquisition, penultimate and final predictions.")
    weight = 0 if last else n / (n - 1)
    boundary = np.zeros_like(final) if last else (final - previous) * weight
    return 100 * np.column_stack((final, immediate, (immediate - final) * weight,
                                  final * weight, immediate * weight, n * last * final, boundary))


def bootstrap(strict, stripped, clusters, draws=2000):
    """Resample the same prompt groups for both scoring rules and their difference."""
    joint = []
    for a, b, c in zip(strict, stripped, clusters, strict=True):
        if a.shape != b.shape or a.ndim != 2 or len(a) != len(c):
            raise ValueError("Different prompt rows or metric columns.")
        x = np.column_stack((a, b, a - b))
        joint.append(np.stack((x, np.zeros_like(x)), axis=1))
    estimates = paired.uncertainty.analysis.bootstrap(joint, seed=11, draws=draws, group_ids=clusters)
    return np.stack([v[1] for v in estimates], axis=-1).reshape(len(RULES), -1, 3)


def retained(a, b):
    """Keep the penultimate strict intersection fixed when rescoring final answers."""
    cases = [paired.retention(a[:, [0, i]], b[:, [0, i]]) for i in (1, 2)]
    return [{k: d[k] for k in COUNTS} for d in cases]


def one_task(model, arm, record, task, targets, stage, check):
    path = predictions(model, "trace", arm, stage, task)
    strict = paired.uncertainty.individual(path, task, targets, record["matrix"][str(stage)][task])
    equal(100 * float(strict.mean()), float(check["strict"]))
    if task.casefold() not in TRACE_EXACT_MATCH_TASKS:
        if check["trimmed"] != "":
            raise ValueError("Unexpected score change outside exact-match tasks.")
        return strict, strict
    answers = [r["prediction"] for r in read(path)]
    after = trimmed(task, answers, [r["target"] for r in targets], strict)
    equal(100 * float(after.mean()), float(check["trimmed"]))
    return strict, after


def compute(model, audit):
    from transformers import AutoTokenizer

    cfg = wm.recipe(model, "trace", "wm")
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot(model, cfg.cache_dir)),
                                              local_files_only=True, trust_remote_code=model == "ouro")
    receipt = features.receipt(cfg, "trace")
    tasks = wm.order(cfg, "trace")
    n = len(tasks)
    folder = OUTPUT / f"{model}-trace"
    source = {a: read(folder / f"{a}.json") for a in LABELS}
    if n != 8 or any((r["order"], r["arm"], r["model"], r["benchmark"]) != (tasks, a, model, "trace")
                     for a, r in source.items()):
        raise ValueError("Wrong trajectory.")
    groups, strict, after, counts = [], [], [], []
    binary = {a: [] for a in LABELS}
    total = {a: np.zeros((2, len(METRICS))) for a in LABELS}
    combos = pairs()
    for i, task in enumerate(tasks, 1):
        rows = run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth)
        ids = features.eval_inputs(tokenizer, cfg, task, rows)
        features.load_keys(cfg, receipt, task, cfg.eval_split, ids)
        groups.append(paired.uncertainty.analysis.clusters(ids))
        data = {}
        for a, record in source.items():
            vals = {stage: one_task(model, a, record, task, rows, stage, audit[model, a, stage, task])
                    for stage in sorted({i, n - 1, n}) if stage >= i}
            data[a] = np.stack([columns(vals[i][k], vals[n - 1][k] if i < n else None, vals[n][k], n, i == n)
                                for k in range(2)])
            total[a] += data[a].mean(1) / n
            if i < n and task_metric(task) == "accuracy":
                binary[a].append(np.column_stack((vals[n - 1][0], *vals[n])))
            if task.casefold() in TRACE_EXACT_MATCH_TASKS:
                lost = (vals[n - 1][0] == 1) & (vals[n][0] == 0)
                counts.append(dict(model=model, method=a, task=task, n=len(rows),
                                   before=int(vals[n - 1][0].sum()), final=int(vals[n][0].sum()),
                                   final_trimmed=int(vals[n][1].sum()), lost=int(lost.sum()),
                                   lost_correct_when_trimmed=int(vals[n][1][lost].sum())))
        for j, dest in enumerate((strict, after)):
            dest.append(np.column_stack([data[a][j] - data[b][j] for a, b in combos]))
    draws = bootstrap(strict, after, groups).reshape(len(RULES), len(combos), len(METRICS), 3)
    original = read(OUTPUT / "paired.json")[f"{model}-trace"]
    scores, deltas = [], []
    for a, values in total.items():
        for k, x in zip(METRICS, values[0], strict=True):
            if k != "boundary":
                equal(x, source[a]["summary"][k])
        for rule, values_ in zip(RULES[:2], values, strict=True):
            d = dict(zip(METRICS, values_, strict=True))
            equal(d["oldI"] - d["oldF"], d["L"])
            equal(d["I"] - d["L"] * (n - 1) / n, d["F"])
            scores.append(dict(model=model, method=a, rule=rule, **d))
    for j, (a, b) in enumerate(combos):
        for k, metric in enumerate(METRICS):
            if metric != "boundary":
                for val, orig in zip(draws[0, j, k], original[f"{a}/{b}"][metric], strict=True):
                    equal(val, orig)
            expected = total[a][:, k] - total[b][:, k]
            for q, val in enumerate((*expected, expected[0] - expected[1])):
                point, lo, hi = draws[q, j, k]
                equal(point, val)
                deltas.append(dict(model=model, method=a, control=b, rule=RULES[q],
                                   metric=metric, delta=point, lower=lo, upper=hi))
    with (OUTPUT / "final-switch.csv").open() as f:
        reference = {(r["method"], r["control"]): r for r in csv.DictReader(f)
                     if r["model"] == model and r["benchmark"] == "trace"}
    common = []
    for a, b in PAIRS:
        raw, adjusted = retained(np.vstack(binary[a]), np.vstack(binary[b]))
        if any(raw[k] != int(reference[a, b][k]) for k in COUNTS):
            raise ValueError("Different penultimate common-correct rows.")
        for rule, items in zip(RULES[:2], (raw, adjusted), strict=True):
            common.append(dict(model=model, method=a, control=b, rule=rule, **items))
    return scores, deltas, counts, common


def render(scores, deltas, counts, common):
    lines = ["# TRACE 严格计分对首尾空白的敏感性",
             "[逐方法](whitespace-scores.csv) · [配对区间](whitespace-pairs.csv) · [逐项失答](whitespace-counts.csv) · "
             "[共同保留](whitespace-common.csv) · [严格计分主表](overview.md) · [逐阶段格式](format-checks.csv)",
             "追加复核。使用相同预测和参考答案，主结果保留严格计分。只对 C-STANCE、FOMC、NumGLUE-cm、NumGLUE-ds "
             "同时去掉预测与目标两端的空白，保留大小写和内部空白。ScienceQA 仍按首字符，另外三项仍按原连续分数。"
             "训练、推理、题目和每个任务的权重均不变。",
             "每个任务内按截断后的提示簇配对重抽 2,000 次。每次重抽同时用于所有方法、训练阶段和两种计分规则。"
             "区间为固定轨迹下的点态 95% 百分位区间，未校正多重比较，不含训练和顺序变动。"
             "表中 Δ 表示方法减参照，单位为百分点。ΔF 的两列均独立报告区间。CSV 还给出两个分差之差的配对区间。",
             "最后切换为学完 20Minuten 后旧七项均分减之前的均分。失答数只统计四项整串匹配题中"
             "第 7 段严格答对、第 8 段严格失答的行数。末列在这些行内统计去空白后第 8 段答对的行数。"
             "这一步不处理其他格式变化，不能将剩下的误差全部归于知识遗忘。",
             "每个底座的第三张表固定第 7 段两方严格计分都答对的旧题，在同一批题上只改变第 8 段的计分。"
             "与[末次切换](final-switch.md)相同，这张表包含 ScienceQA，先按行计数，再求和。"]
    for model in ("ouro", "inkling"):
        subset = {(r["method"], r["rule"]): r for r in scores if r["model"] == model}
        intervals = {(r["method"], r["control"], r["metric"], r["rule"]): r
                     for r in deltas if r["model"] == model}
        def col(a, b, metric, rule):
            d = intervals[a, b, metric, rule]
            point = f"{d['delta']:+.3f}"
            return point + (f" [{d['lower']:+.3f}, {d['upper']:+.3f}]" if metric == "F" else "")
        rows = []
        for a, label in LABELS.items():
            lost = [r for r in counts if r["model"] == model and r["method"] == a]
            rows.append([label, *[f"{subset[a, rule][k]:.3f}" for k in ("F", "L", "boundary") for rule in RULES[:2]],
                         *[sum(r[k] for r in lost) for k in ("lost", "lost_correct_when_trimmed")]])
        lines.extend([f"## {model.title()}",
                      table(["方法", "严格 F", "去空白 F", "严格 L", "去空白 L", "严格最后切换", "去空白最后切换",
                             "严格失答", "其中去空白后答对"], rows),
                      table(["方法", "参照", "严格 ΔF", "去空白 ΔF", "严格 ΔL", "去空白 ΔL",
                             "严格最后切换差", "去空白最后切换差"],
                            [[LABELS[a], LABELS[b], *[col(a, b, k, rule) for k in ("F", "L", "boundary")
                                                      for rule in RULES[:2]]] for a, b in PAIRS], left=2),
                      table(["方法", "参照", "末阶段计分", "共同答对", "双方保留", "仅方法", "仅参照", "双方失答"],
                            [[LABELS[x["method"]], LABELS[x["control"]], "严格" if x["rule"]=="strict" else "去空白",
                              *[x[k] for k in COUNTS]] for x in common if x["model"] == model], left=3)])
    return "\n\n".join(lines) + "\n"


def main():
    with (OUTPUT / "format-checks.csv").open() as f:
        audit = {(r["model"], r["method"], int(r["stage"]), r["task"]): r
                 for r in csv.DictReader(f) if r["benchmark"] == "trace"}
    records = [compute(m, audit) for m in ("ouro", "inkling")]
    scores, deltas, counts, common = [[r for group in records for r in group[i]] for i in range(4)]
    if (len(scores), len(deltas), len(counts), len(common)) != (40, 1218, 80, 24):
        raise ValueError("Incomplete TRACE diagnostics.")
    csv_file(OUTPUT / "whitespace-scores.csv", scores)
    csv_file(OUTPUT / "whitespace-pairs.csv", deltas)
    csv_file(OUTPUT / "whitespace-counts.csv", counts)
    csv_file(OUTPUT / "whitespace-common.csv", common)
    (OUTPUT / "whitespace.md").write_text(render(scores, deltas, counts, common))


if __name__ == "__main__":
    main()
