"""Stratified paired score intervals, within-run forgetting and between-run changes."""

from importlib import import_module
from math import isclose
from pathlib import Path

import numpy as np

from looplora import run
from looplora.backends import model_snapshot
from . import features
from .breakdown import ADAPTERS, SERIES, case
from .protocol import ARMS, BENCHES, MODELS, recipe, reference
from .report import NAMES, OUTPUT, csv_file, table

uncertainty = import_module("experiments.fisher-paths-seed11.uncertainty")
PAIRS = {f"{a}/{b}": (a, b) for b in ADAPTERS for a in ("wm", "wm-" + b)}
FIELDS = {"A": "average", "I": "immediate", "BWT": "bwt"}


def transitions(values):
    """Columns are [before, after] for time comparisons or [control, treatment] for contrasts."""
    if values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isin(values, [0, 1]).all():
        raise ValueError("Paired binary decisions are required.")
    before, after = values.T
    lost, gained = int((before > after).sum()), int((after > before).sum())
    return {"n": len(values), "before": int(before.sum()), "after": int(after.sum()),
            "lost": lost, "gained": gained, "net": gained - lost}


def final_changes(order, treatment, control):
    paired = [np.column_stack([control[t][:, 1], treatment[t][:, 1]]) for t in order]
    return {"old": transitions(np.vstack(paired[:-1])), "last": transitions(paired[-1])}


def contrasts(order, answers, clusters, stats):
    expected = {tag: {k: 100 * (stats[a][f] - stats[b][f]) for k, f in FIELDS.items()}
                for tag, (a, b) in PAIRS.items()}
    estimates = uncertainty.intervals(order, answers, clusters, PAIRS)
    uncertainty.check(estimates, expected)
    return estimates


def old_intervals(order, answers, clusters):
    """Resample the final scores of tasks 1..T-1. Keep task weights equal, regardless of size."""
    if len(order) < 2 or len(order) != len(clusters):
        raise ValueError("Missing old tasks or prompt clusters.")
    pairs = []
    for t in order[:-1]:
        differences = np.column_stack([answers[a][t][:, 1] - answers[b][t][:, 1] for a, b in PAIRS.values()])
        pairs.append(np.stack((100 * differences, np.zeros_like(differences)), axis=1))
    point, lo, hi = uncertainty.analysis.bootstrap(pairs)
    _, clustered_lo, clustered_hi = uncertainty.analysis.bootstrap(pairs, group_ids=clusters[:-1])
    values = np.stack([v[1] for v in (point, lo, hi, clustered_lo, clustered_hi)], axis=-1)
    columns = ("delta", "lower", "upper", "prompt_lower", "prompt_upper")
    return {name: dict(zip(columns, row.tolist(), strict=True)) for name, row in zip(PAIRS, values, strict=True)}


def decisions(model, bench, tokenizer):
    order = reference(model, bench, "lora")[0]["order"]
    cfg = recipe(model, bench, "wm")
    receipt = features.receipt(cfg, bench)
    cases = {arm: case(model, bench, arm) for arm in SERIES}
    stats = {arm: parts[1] for arm, parts in cases.items()}
    answers, clusters = {arm: {} for arm in SERIES}, []
    for i, task in enumerate(order, 1):
        rows = run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth)
        ids = features.eval_inputs(tokenizer, cfg, task, rows)
        # Validate the tokenizer and truncation against the token hash used by the deployed model.
        features.load_keys(cfg, receipt, task, cfg.eval_split, ids)
        clusters.append(uncertainty.analysis.clusters(ids))
        for arm, (matrix, _, directory) in cases.items():
            suffix = "" if model == "ouro" or arm in ARMS else f"-depth-{cfg.train_depth}"
            scored = {}
            for step in dict.fromkeys((i, len(order))):
                source = directory / "predictions" / f"stage-{step}{suffix}" / f"{task}.json"
                scored[step] = uncertainty.individual(source, task, rows, matrix[str(step)][task])
            answers[arm][task] = np.column_stack([scored[i], scored[len(order)]])
    result = {"order": order, "tasks": {t: {"items": len(c), "clusters": len(set(c))}
                                         for t, c in zip(order, clusters, strict=True)},
              "intervals": contrasts(order, answers, clusters, stats),
              "old_final": old_intervals(order, answers, clusters)}
    for tag, (a, b) in PAIRS.items():
        final = result["intervals"][tag]["A"]["delta"]
        last = 100 * (stats[a]["per_task"][order[-1]]["final"] - stats[b]["per_task"][order[-1]]["final"])
        if not isclose((len(order)-1) * result["old_final"][tag]["delta"] + last, len(order) * final,
                       rel_tol=0., abs_tol=1e-8):
            raise ValueError("Old-task scores and final-task scores do not reconstruct the overall contrast.")
    if bench == "crg":
        history, changes = {}, {}
        for arm, decisions in answers.items():
            v = transitions(np.vstack([decisions[t] for t in order[:-1]]))
            if v["n"] != 3600 or not isclose(v["net"] / v["n"], stats[arm]["bwt"], abs_tol=1e-12):
                raise ValueError("Lost and gained items do not reconstruct BWT.")
            history[arm] = v
        for tag, (a, b) in PAIRS.items():
            v = final_changes(order, answers[a], answers[b])
            delta = result["intervals"][tag]["A"]["delta"]
            if v["last"]["n"] != 400 or not isclose((v["old"]["net"] + v["last"]["net"]) / 40, delta,
                                                     abs_tol=1e-9):
                raise ValueError("Final answer transitions differ from the score contrast.")
            changes[tag] = v
        result.update(history=history, changes=changes)
    return result


def publish(data):
    rows, intervals, history, changes, panels = [], [], [], [], []
    old, old_rows = [], []
    for model in MODELS:
        for bench in BENCHES:
            record = data[f"{model}-{bench}"]
            panel = f"{NAMES[model]} {bench.upper()}"
            panels.append([panel, *[sum(d[k] for d in record["tasks"].values()) for k in ("items", "clusters")]])
            digits = 2 if bench == "trace" else 3
            for tag, (a, b) in PAIRS.items():
                row = [panel, SERIES[a], SERIES[b]]
                previous = record["old_final"][tag]
                old.append(dict(model=model, benchmark=bench, treatment=a, control=b, **previous))
                old_rows.append(row + [f"{previous[k]:+.{digits}f}" for k in ("delta", "prompt_lower", "prompt_upper")])
                for key, label in FIELDS.items():
                    v = record["intervals"][tag][key]
                    intervals.append(dict(model=model, benchmark=bench, treatment=a, control=b, metric=label, **v))
                    f = {k: f"{value:+.{digits}f}" for k, value in v.items()}
                    row.append(f"{f['delta']} [{f['prompt_lower']}, {f['prompt_upper']}]")
                rows.append(row)
        crg = data[f"{model}-crg"]
        for arm, v in crg["history"].items():
            history.append([NAMES[model], SERIES[arm], v["before"], v["lost"], v["gained"], v["after"],
                            f"{100*v['net']/v['n']:+.3f}"])
        for tag, (a, b) in PAIRS.items():
            diff = crg["changes"][tag]
            changes.append([NAMES[model], SERIES[a], SERIES[b],
                            *[f"{v['gained']} / {v['lost']} / {v['net']:+d}" for v in (diff["old"], diff["last"])],
                            f"{diff['old']['net'] + diff['last']['net']:+d}"])
    csv_file(OUTPUT / "intervals.csv", intervals)
    csv_file(OUTPUT / "old-final-intervals.csv", old)
    run.write_json(OUTPUT / "paired.json", {"draws": uncertainty.analysis.DRAWS, "seed": 11, "settings": data})
    page = "\n\n".join([
        "# 测试题配对区间与 CRG 答案变化",
        "[主表](overview.md) · [逐任务分差](pairs.csv) · [逐题及按提示聚类的区间](intervals.csv) · "
        "[完整统计](paired.json) · [计算方法](../../../docs/studies/working-memory/README.md#逐题配对区间与-crg-答案变化)",
        "## 实验组减对照组",
        "表中为百分点差及按提示重抽的 95% 区间。Ouro 采用原检查点的同路径 eager 复测，Inkling 采用原始 eager 记录。"
        "每个任务单独重抽，所有组和时点按题配对。每轮抽取与原任务相同数量的提示簇，"
        "同一簇中的题目全部保留，簇由截断后的输入 token 序列定义。固定任务权重、训练结果和生成，"
        "种子 11，2,000 次重抽。区间不包含重新训练、改变任务顺序或重复解码的波动，未作多重比较校正。",
        table(["设置", "实验组", "对照组", "最终差", "即时差", "BWT 差"], rows, 3),
        table(["设置", "题数", "任务内提示簇总数"], panels),
        "## 旧任务最终均分的配对区间",
        "这里比较前七项 TRACE 或前九项 CRG 任务在末阶段的分数，排除末任务。各任务等权。"
        "BWT 差另见上表，它包含两组各自刚学完时的分数。"
        " [旧任务逐题与聚类区间](old-final-intervals.csv) · [旧任务即时差与 BWT 差的分解](old-tasks.md)",
        table(["设置", "实验组", "对照组", "旧任务最终差", "2.5% 分位数", "97.5% 分位数"], old_rows, 3),
        "## CRG 同一方法在两个阶段的答题变化",
        "前九个任务共 3,600 题。即时为各任务刚学完的答对数，最终为学完 ab 后的答对数。"
        "BWT 等于错转对减对转错，再除以 3,600 并换算为百分点。",
        table(["底座", "方法", "即时", "对转错", "错转对", "最终", "BWT"], history, 2),
        "## CRG 两种方法在末阶段的答题差异",
        "每组三个数分别为仅实验组答对、仅对照组答对、两者之差。最后一列为前九项与末项之和，每 40 题对应 1 个百分点。",
        table(["底座", "实验组", "对照组", "前九项（3,600 题）", "末项 ab（400 题）", "全表净增"], changes, 3)
    ])
    (OUTPUT / "paired.md").write_text(page + "\n", encoding="utf8")


def main():
    from transformers import AutoTokenizer
    data = {}
    for model in MODELS:
        path = model_snapshot(model, recipe(model, "trace", "wm").cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=model == "ouro")
        for bench in BENCHES:
            data[f"{model}-{bench}"] = decisions(model, bench, tokenizer)
            run.event("paired", model=model, bench=bench)
    publish(data)


if __name__ == "__main__":
    main()
