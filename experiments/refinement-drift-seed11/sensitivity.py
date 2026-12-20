"""Secondary checks added after the first full Ouro TRACE rank-8 trajectory."""

import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np

from looplora import run
from looplora.scoring import score_task, task_metric
from .analysis import GROUPS, read_trajectory, write_csv
from .protocol import DEPTH, HERE, ROOT, archive, checked, config, read
from .report import BASELINES, FOCUS, NAMES, TITLE, table, value


def omit(values):
    """Return the original task mean and all equally weighted leave-one-task-out means."""
    if len(values) < 2:
        raise ValueError("Need at least two old tasks.")
    return mean(values), [mean(values[:j] + values[j + 1:]) for j in range(len(values))]


def omissions(model, bench, order, profile):
    """Repeat the endpoint contrast set with each old task omitted in turn."""
    rows, display = [], []
    for ref, arms in ((FOCUS, [a for a in profile if a != FOCUS]), ("ours-rank32", BASELINES)):
        for arm in arms:
            diffs = [x - y for x, y in zip(profile[ref], profile[arm], strict=True)]
            estimate, reduced = omit(diffs)
            for t, x, y in zip(order[:-1], diffs, reduced, strict=True):
                rows.append(dict(model=model, bench=bench, reference=ref, subtract=arm, omitted=t,
                                 full=estimate, omitted_delta=x, remaining_mean=y))
            display.append([8 if ref == FOCUS else 32, NAMES[arm], value(estimate, True),
                            value(min(reduced), True), value(max(reduced), True),
                            f"{sum(v < 0 for v in reduced)}/{len(reduced)}"])
    return rows, display


def by_outcome(old, new, measurements):
    """One task at a time, including all four outcome transitions. Larger means greater drift."""
    masks = {"retained": old & new, "lost": old & ~new, "gained": ~old & new, "both_wrong": ~old & ~new}
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    if sum(counts.values()) != len(old) or old.dtype != bool or new.dtype != bool:
        raise ValueError("Nonbinary task outcomes.")
    for key, data in measurements.items():
        if data.shape != old.shape or not np.isfinite(data).all():
            raise ValueError("Missing or mismatched rows.")
        for group, mask in masks.items():
            counts[f"{group}_{key}"] = float(data[mask].mean()) if counts[group] else None
        concordance = None
        if counts["lost"] and counts["retained"]:
            lost = data[masks["lost"]]
            kept = np.sort(data[masks["retained"]])
            small = np.searchsorted(kept, lost, side="left")
            small_or_equal = np.searchsorted(kept, lost, side="right")
            concordance = float((small + small_or_equal).mean() / (2 * len(kept)))
        counts[f"auc_{key}"] = concordance
    return counts


def outcomes(record, task, stage, rows):
    cfg = config(record)
    suffix = "" if "training" in record["config"] else f"-depth-{cfg.train_depth}"
    path = Path(cfg.run_dir) / "predictions" / f"stage-{stage}{suffix}" / f"{task}.json"
    cell = record["matrix"][str(stage)][task]
    prediction = read(checked(path, cell["predictions_sha256"]))
    if [x["id"] for x in prediction] != [x["id"] for x in rows]:
        raise ValueError("Prediction order differs from the reference order.")
    text = [p["prediction"] for p in prediction]
    correct = np.array([score_task(task, [p], [r]) for p, r in zip(text, rows, strict=True)])
    if not np.isin(correct, [0., 1.]).all() or not math.isclose(float(correct.mean()), cell["score"], abs_tol=1e-12):
        raise ValueError(f"{task} record outcomes differ from the main table.")
    return text, correct.astype(bool)


def transitions(model, bench, arm, samples):
    data, record = archive(model, bench, arm)
    order = data["order"]
    manifest = Path(config(record).manifest)
    results = []
    for i, task in enumerate(order[:-1], 1):
        if task_metric(task) != "accuracy":
            continue
        checked(manifest.parent / task / "test.jsonl", data["samples"][task]["test_sha256"])
        rows = run.load_rows(manifest, task, "test")
        before, old = outcomes(record, task, i, rows)
        after, new = outcomes(record, task, len(order), rows)
        changes = sum(a != b for a, b in zip(before, after, strict=True))
        measures = {k: samples[task][f"all_{v}"] for k, v in (("R", "R"), ("M", "M"), ("last", f"L{DEPTH[model]}"))}
        results.append(dict(model=model, bench=bench, arm=arm, task=task, records=len(rows),
                            text_changes=changes, **by_outcome(old, new, measures)))
    return results


def sensitivity(root, output):
    lines = ["# 任务影响与逐题正确性变化", "", "[统计定义与追加检查的时点](../README.md#观察首条轨迹后的两项检查) · "
             "[逐次剔除结果](leave-one-out.csv) · [逐任务的正确性变化](transitions.csv) · [主分析](overview.md)", "",
             "下列两项检查在首条完整轨迹后追加，所有方法使用相同规则。区间端点表示分别剔除单项任务后的最小值与最大值，"
             "不表示抽样置信区间。漂移表使用 $10^{-3}$ nat，CSV 使用 nat。", ""]
    ranges, changes = [], []
    for model, bench in GROUPS:
        name = f"{model}-{bench}"
        parent = root / name
        info = read(parent / "inputs.json")
        order = info["order"]
        profile = {}
        concordance = []
        for arm in NAMES:
            if arm not in info["runs"]:
                continue
            _, samples, _, _ = read_trajectory(parent / arm, info, arm)
            profile[arm] = [float(samples[task]["all_R"].mean()) for task in order[:-1]]
            records = transitions(model, bench, arm, samples)
            changes.extend(records)
            active = [x for x in records if x["auc_R"] is not None]
            avgs = [f"{mean(x['auc_' + key] for x in active):.3f}" if active else "—" for key in ("R", "M", "last")]
            totals = [sum(x[key] for x in records) for key in ("retained", "lost", "gained", "both_wrong")]
            concordance.append([NAMES[arm], *totals, f"{len(active)}/{len(records)}", *avgs])
        rows, influence = omissions(model, bench, order, profile)
        ranges.extend(rows)
        lines += [f"## {TITLE[name]}", "", "### 逐一剔除一项旧任务", "",
                  "ΔR 为表中指定秩的 Multi-depth Fisher 减去相应对照。最后一列统计剔除后 ΔR 为负值的次数。", "",
                  table(["秩", "对照", "全旧任务 ΔR", "剔除后最小", "剔除后最大", "负值次数"], influence, 2), "",
                  "### 旧任务答题变化与漂移排序", "",
                  "使用原始贪心生成和各任务的二元计分规则。四种答题变化的计数覆盖全部可按对错计分的旧任务。"
                  "只在原先答对的记录中比较后来变错与仍然正确的记录。AUROC 是同一任务内变错者的漂移较大的概率，"
                  "并列各计一半。三个指标都对存在两类记录的相同任务等权平均。任务覆盖率随方法而异。"
                  "数值均为回顾性关联。", "",
                  table(["方法", "均对", "对转错", "错转对", "均错", "有效任务", "R AUROC", "M AUROC", "末轮 KL AUROC"],
                        concordance), ""]
    write_csv(output / "leave-one-out.csv", ranges)
    write_csv(output / "transitions.csv", changes)
    (output / "sensitivity.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "report")
    args = parser.parse_args()
    sensitivity(args.root, args.output)
