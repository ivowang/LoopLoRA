"""Independently regrade the item journals, reconstruct drift and export the paper tables."""
import argparse
import csv
import json
from collections import Counter
import math
from pathlib import Path
from statistics import mean

import torch

from looplora import run
from looplora.crg_scoring import CRG_TASKS, score_crg_example
from looplora.memory.controller import History
from looplora.metrics import summarize_depth
from . import features
from .audit import verify_all, verify_trajectory
from .evaluate import stage_path
from .protocol import (ARMS, BENCHES, HERE, LABEL, MODELS, RADIUS, ROOT, device_load, digest, read, recipe,
                       reference)

OUTPUT = HERE / "report"
NAMES = {"ouro": "Ouro", "inkling": "Inkling"}
FIELDS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
BENCH_LABEL = {"trace": "TRACE", "crg": "CRG"}
UNITS = {"trace": "OP", "crg": "pass@1"}


def frozen(data):
    return data["frozen_scores"] if "frozen_scores" in data else data["frozen_reference"]["scores"]


def metrics(tasks, reference_row, matrix):
    if set(matrix) != {str(i) for i in range(1, len(tasks) + 1)} or any(set(row) != set(tasks) for row in matrix.values()):
        raise ValueError("Incomplete stage matrix.")
    cube = {key: {"native": row} for key, row in (matrix | {"0": reference_row}).items()}
    stats = summarize_depth(cube, tasks, "native")
    identity = stats["immediate"] + (len(tasks) - 1) / len(tasks) * stats["bwt"]
    if abs(identity - stats["average"]) > 1e-12:
        raise ArithmeticError("Acquisition-retention identity failed.")
    return stats


def regrade(task, samples, pred, expected):
    if [p["id"] for p in pred] != [s["id"] for s in samples]:
        raise ValueError("Item order or identity changed.")
    text = [p["prediction"] for p in pred]
    if task in CRG_TASKS:
        for sample, raw in zip(samples, pred, strict=True):
            if (raw["format_valid"], raw["correct"]) != score_crg_example(task, raw["prediction"], sample):
                raise ValueError("CRG verifier mismatch.")
    checked = run.measured_score(task, samples, text)
    for key, value in checked.items():
        if value != expected[key] and (key != "score" or abs(value - expected[key]) > 1e-12):
            raise ValueError(f"Stage score does not match the saved generation: {task}/{key}")
    return {"count": len(pred), "finish": dict(Counter(p["finish_reason"] for p in pred)),
            "empty": sum(not t for t in text), "trailing_newline": sum(t.endswith("\n") for t in text)}


def check_drift(state, records, keys):
    """Reconstruct all individual historical contributions, without using the saved aggregate."""
    x = state["controller"].double()
    keys = keys.double()
    moment = keys.T @ keys / len(keys)
    records.append((x, moment))
    individual = []
    for old, cov in records:
        delta = x - old
        power = float(((delta @ cov) * delta).sum() / x.size(0))
        individual.append(math.sqrt(max(0., power)))
    squared = sum(d*d for d in individual)
    stored = float(History(**state["history"]).risk(x))
    if abs(stored - squared) > 1e-10 or squared > RADIUS**2 + 1e-12:
        raise ValueError(f"Inconsistent controller budget: {stored} vs {squared}.")
    return {"rms_by_task": individual, "cumulative_rms": math.sqrt(squared),
            "statistic_discrepancy": abs(squared - stored)}


def table(headers, rows, left=1):
    def row(values):
        if len(values) != len(headers):
            raise ValueError("Malformed Markdown table.")
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(headers), row(["---"] * left + ["---:"] * (len(headers) - left)),
                      *(row(r) for r in rows)])


def render_matrix(tasks, matrix):
    rows = []
    for i, task in enumerate(tasks, 1):
        cols = [f"{matrix[str(i)][t]['score'] * 100:.2f}" for t in tasks]
        cols[i - 1] = f"**{cols[i- 1]}**"
        rows.append([f"{i} · {task}", *cols])
    return table(["训练至", *tasks], rows)



def decomposition(stats, control, count):
    diff = {name: 100 * (stats[name] - control[name]) for name in ("average", "immediate", "bwt")}
    diff["subsequent"] = (count - 1) * diff["bwt"] / count
    if abs(diff["average"] - diff["immediate"] - diff["subsequent"]) > 1e-8:
        raise ValueError("Incorrect number of tasks or inconsistent score identity.")
    return diff


def aggregate(model, bench, arm):
    cfg = recipe(model, bench, arm)
    directory = Path(cfg.run_dir)
    info = features.receipt(cfg, bench)
    verify_trajectory(model, bench, arm, info, False)
    data = reference(model, bench, "lora")[0]
    tasks = data["order"]
    matrix, outputs, stages = {}, {}, {}
    samples = {task: run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth) for task in tasks}
    history = []
    for stage, task in enumerate(tasks, 1):
        key = str(stage)
        evaluated = read(stage_path(directory, stage))
        trained = read(directory / f"stage-{stage}.json")
        matrix[key] = evaluated["scores"]
        outputs[key] = {}
        for t, rows in samples.items():
            records = read(directory / "predictions" / f"stage-{stage}" / f"{t}.json")
            outputs[key][t] = regrade(t, rows, records, matrix[key][t])
        state = device_load(directory / f"stage-{stage}.pt")
        keys = device_load(features.folder(cfg) / f"{task}-train.pt")["keys"]
        drift = check_drift(state, history, keys)
        if abs(drift["cumulative_rms"] - trained["statistics"]["end_history_rms"]) > 1e-7:
            raise ValueError("Historical budget journal mismatch.")
        stages[key] = {"training": trained["statistics"], "drift": drift, "inference": evaluated["routing"],
                       "weight_sha256": trained["sha256"], "verified_qv": evaluated["verified_qv"],
                       "evaluation_seconds": evaluated["seconds"], "state_tensor_bytes": run.tensor_bytes(state),
                       "stage_journal_sha256": run.dataset_hash(stage_path(directory, stage))}
        del state
    stats = metrics(tasks, frozen(data), matrix)
    pred_count = sum(r["count"] for stage in outputs.values() for r in stage.values())
    if pred_count != (62352 if bench == "trace" else 40000):
        raise ValueError("Unexpected evaluation volume.")
    comparison = {}
    for key in ("lora", "inflora", "ours-rank8"):
        control, record = reference(model, bench, key)
        base = metrics(tasks, frozen(control), record["matrix"])
        for field in FIELDS:
            if abs(base[field] - record["metrics"][field]) > 1e-10:
                raise ValueError("Baseline summary differs from recomputed scores.")
        comparison[key] = decomposition(stats, base, len(tasks))
    log = [json.loads(row) for row in (directory / "updates.jsonl").read_text().splitlines()]
    record = {"config": read(directory / "config.json"), "model": model, "benchmark": bench, "arm": arm,
              "order": tasks, "frozen": frozen(data), "matrix": matrix, "metrics": stats,
              "deltas_pp": comparison, "stages": stages, "regraded": outputs, "predictions": pred_count,
              "feature_receipt_sha256": digest(info), "inference_sources": evaluated["binding"]["inference_sources"],
              "updates_sha256": run.dataset_hash(directory / "updates.jsonl")}
    destination = OUTPUT / f"{model}-{bench}"
    destination.mkdir(parents=True, exist_ok=True)
    run.write_json(destination / f"{arm}.json", record)
    csv_file(destination / f"{arm}-training.csv", log)
    (destination / f"{arm}.md").write_text(trajectory_markdown(record), encoding="utf-8")
    run.event("regraded", model=model, bench=bench, arm=arm, count=pred_count,
              **{k: stats[k] * 100 for k in FIELDS})
    return record


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores(stats, bench):
    d = 2 if bench == "trace" else 3
    return [f"{stats[k]*100:.{d}f}" if i < 2 else f"{stats[k]*100:+.{d}f}" for i, k in enumerate(FIELDS)]


def trajectory_markdown(record):
    arm, model, b = record["arm"], record["model"], record["benchmark"]
    name = f"{NAMES[model]} · {BENCH_LABEL[b]} · {LABEL[arm]}"
    tasks = record["order"]
    stats, stages = record["metrics"], record["stages"]
    total = lambda key: sum(v["training"][key] for v in stages.values())
    depth = MODELS[model][2]
    items = []
    budgets = []
    for i, task in enumerate(tasks, 1):
        p = stats["per_task"][task]
        items.append([task, *(f"{p[k]*100:.2f}" for k in ("frozen", "before", "acquired", "final")),
                      f"{(p['acquired']-p['before'])*100:+.2f}", f"{(p['final']-p['acquired'])*100:+.2f}"])
        stage = stages[str(i)]
        s = stage["training"]
        budgets.append([task, f"{s['train_examples']:,}", s["updates"], f"{s['tokens']:,}",
                        f"{s['trainable_parameters']:,}", s["projected"], f"{s['max_history_rms']:.6f}",
                        f"{stage['drift']['cumulative_rms']:.6f}", f"{s['seconds']/60:.1f}",
                        f"{stage['evaluation_seconds']/60:.1f}"])
    intro = (f"种子 11，仅在原生末轮 $D={depth}$ 监督和解码。共 {total('updates'):,} 步，"
             f"{total('tokens'):,} 个监督 token，逐题复算 {record['predictions']:,} 条生成。")
    return "\n\n".join([
        f"# {name}",
        f"[汇总](../overview.md) · [协议](../../README.md) · [阶段记录与精确分数]({arm}.json) · [训练日志]({arm}-training.csv)",
        intro, table(["方法", f"最终 {UNITS[b]}", "即时", "净习得", "BWT", "FWT"], [[LABEL[arm], *scores(stats, b)]]),
        "## 训练阶段 × 测试任务", "各列为测试任务，百分制。加粗的对角线为任务刚学完时的分数。",
        render_matrix(tasks, record["matrix"]), "## 分任务习得和保留",
        "后续变化为最终分减即时分，单位为百分点。最后一项没有后续任务，在计算 BWT 时排除。",
        table(["任务", "冻结", "学习前", "即时", "最终", "净习得", "后续变化"], items),
        "## 预算与训练日志", "投影步数统计超过历史约束后投回可行集的更新。末步累计 RMS 用各历史阶段的控制器和训练键重新计算。"
        "训练和评测用时单位为分钟，不含独立的键提取和引擎启动。",
        table(["任务", "样本", "优化步", "监督 token", "训练参数", "投影步", "最大 RMS", "末步 RMS", "训练", "评测"], budgets)
    ]) + "\n"



def diagnostic_row(reports):
    if len(reports) != len(ARMS):
        raise ValueError("Missing development comparator.")
    rows = []
    for report in reports:
        summary = {key: sum(report[k][key] for k in ("zero", "nonzero")) for key in ("top1", "topk", "total")}
        summary.update({key: sum(report["details"][k][key] for k in ("zero", "nonzero"))
                        for key in ("second_total", "second_top10")})
        summary.update({k: report[k] for k in ("greedy_changed", "changed", "rank_delta_cosine")})
        rows.append(summary)
    if any(row != rows[0] for row in rows[1:]):
        raise ValueError("Do not conflate different development canary results.")
    return rows[0]


def development():
    verify_all(True)
    rows, cases, probes = [], {}, {}
    for model in MODELS:
        for bench in BENCHES:
            reports = []
            for arm in ARMS:
                directory = Path(recipe(model, bench, arm, dev=True).run_dir)
                key = f"{model}/{bench}/{arm}"
                results = [read(stage_path(directory, i)) for i in (1, 2)]
                reports.append(read(directory / "canary.json"))
                cases[key] = {"training_signature": read(directory / "training.json")["signature"],
                              "controller_check_sha256": run.dataset_hash(directory / "canary.json"),
                              "verified_qv_per_stage": [r["verified_qv"] for r in results],
                              "checkpoints": [r["binding"]["checkpoint_sha256"] for r in results],
                              "requests": sum(sum(m["requests"] for m in r["routing"].values()) for r in results)}
            summary = diagnostic_row(reports)
            probes[f"{model}/{bench}"] = summary
            rows.append([NAMES[model], BENCH_LABEL[bench], summary["greedy_changed"],
                         f"{summary['top1']}/{summary['total']}", f"{summary['topk']}/{summary['total']}",
                         f"{summary['second_top10']}/{summary['second_total']}", f"{summary['rank_delta_cosine']:.3f}"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run.write_json(OUTPUT / "preflight.json", {"cases": cases, "probes": probes, "status": "passed",
                                               "evaluation": results[0]["binding"]["inference_sources"]})
    doc = "\n\n".join([
        "# 跨轮工作记忆的真实模型预检", "[方法与检查规则](../README.md) · [按配置查看校验摘要](preflight.json)",
        "12 组独立配置均完成前两阶段训练、每阶段两项开发集评测和权重核验。合计 24 个检查点、288 条开发集预测。"
        "组合版在每个阶段逐位核对训练端与 vLLM 侧的循环核 Q/V 投影，每个 Ouro 阶段 48 个，Inkling 阶段 24 个。",
        "另取每套底座和基准的 8 条开发提示。对冻结底座分别用零控制和固定随机非零控制，产生 16 个首 token 对照。"
        "三次独立启动时测得的指标相同，表中每组只统计一次。第一项计数表示 vLLM 控制干预后首选 token 变化的提示数。"
        "余弦比较两套引擎上干预前后的候选倒数名次变化。缓存续写只比较首 token 相同的前缀。",
        table(["底座", "基准", "首选改变 / 8", "首选相同", "首选在 HF 前十", "续写在 HF 前十", "变化余弦"], rows, 2),
        "首 token 不一致的情况保留在统计中。正式评测使用各任务原生生成上限、EOS 和全量测试集。以上开发集生成与检查点均不计入主表。"
    ])
    (OUTPUT / "preflight.md").write_text(doc + "\n")

