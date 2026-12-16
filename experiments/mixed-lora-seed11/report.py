"""Offline joint LoRA. Portable checks of scores and committed optimizer logs."""

from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from io import StringIO
from itertools import accumulate
import math
import re
from statistics import mean

from .protocol import HERE, archive, digest, plan, read, reference

REPORT = HERE / "report"
LOGS = HERE / "logs"
COLUMNS = ("update", "epoch", "examples", "tasks", "target_tokens", "padded_tokens",
           "batch_loss", "grad_norm", "seconds", "peak_bytes")


def encode_csv(rows):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def decode_csv(text):
    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames != list(COLUMNS):
        raise ValueError("Unexpected training log fields.")
    decimals = ("batch_loss", "grad_norm", "seconds")
    return [{k: (float(v) if k in decimals else int(v)) for k, v in row.items()} for row in reader]


def audit_budget(history, batches, rows):
    total = sum(r["updates"] for r in history)
    if len(rows) != total or sum(map(len, batches)) != total:
        raise ValueError("The mixed and sequential update budgets differ.")
    coverage, sizes = Counter(), Counter()
    expected = [(t, i) for t, r in enumerate(history) for i in range(r["train_examples"])]
    seen = 0
    last_seconds = 0.
    for epoch, groups in enumerate(batches, 1):
        if sorted(pair for group in groups for pair in group) != expected:
            raise ValueError("Missing or repeated examples within an epoch.")
        start = seen
        for group in groups:
            row = rows[seen]
            seen += 1
            tasks = len({t for t, _ in group})
            sizes[str(len(group))] += 1
            coverage[str(tasks)] += 1
            if (row["epoch"] != epoch or row["update"] != seen or row["examples"] != len(group)
                    or row["tasks"] != tasks or tasks < 2 or not 0 < row["target_tokens"] <= row["padded_tokens"]
                    or row["peak_bytes"] <= 0 or row["seconds"] < last_seconds
                    or not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("batch_loss", "grad_norm", "seconds"))):
                raise ValueError(f"Invalid mixed update {seen}.")
            last_seconds = row["seconds"]
        tokens = sum(row["target_tokens"] for row in rows[start:seen])
        if tokens * len(batches) != sum(r["tokens"] for r in history):
            raise ValueError("Per-epoch supervision does not match the sequential data.")
    examples = sum(r["examples"] for r in rows)
    if examples != sum(r["example_exposures"] for r in history):
        raise ValueError("Wrong sample exposure budget.")
    return dict(updates=total, examples=examples, tokens=sum(r["target_tokens"] for r in rows),
                padded_tokens=sum(r["padded_tokens"] for r in rows), seconds=last_seconds,
                peak_bytes=max(r["peak_bytes"] for r in rows), task_coverage=dict(coverage),
                batch_sizes=dict(sizes))


def summarize(matrix, samples, bench):
    """The last fixed budget is the sole endpoint. There is no task-arrival diagonal."""
    if set(matrix) != {str(i) for i in range(1, len(samples) + 1)}:
        raise ValueError("Incomplete budget coverage.")
    scores = {}
    for k, row in matrix.items():
        if set(samples) != set(row):
            raise ValueError("Incomplete task coverage.")
        for t, point in row.items():
            if (any(point.get(f) != samples[t][f] for f in ("count", "ids_sha256"))
                    or not re.fullmatch("[0-9a-f]{64}", point.get("predictions_sha256", ""))
                    or not 0 <= point["score"] <= 1):
                raise ValueError(f"Inconsistent score or sample identity at {k}/{t}.")
            if bench == "crg" and (not 0 <= point["correct"] <= point["format_valid"] <= point["count"]
                                    or point["correct"] / point["count"] != point["score"]):
                raise ValueError("Invalid pass@1 counts.")
        scores[k] = mean(p["score"] for p in row.values())
    return dict(average=scores[str(len(samples))], scores=scores,
                generations=sum(point["count"] for row in matrix.values() for point in row.values()))


def percent(value, bench, signed=False):
    digits = 2 if bench == "trace" else 3
    rounded = Decimal(f"{value * 100:.12f}").quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:+.{digits}f}" if signed else f"{rounded:.{digits}f}"


def verify(model, bench, data, text):
    cfg, tasks, history = reference(model, bench)
    source, sequential = archive(model, bench)
    batches = plan([h["train_examples"] for h in history], cfg.effective_batch, cfg.epochs, cfg.seed)
    meta = data["meta"]
    if (data["config"] != dict(sequential["config"], run_dir=cfg.run_dir)
            or meta["order"] != tasks or meta["budget_cuts"] != list(accumulate(h["updates"] for h in history))
            or meta["plan_sha256"] != digest(batches) or meta["history_sha256"] != digest(history)
            or meta["optimizer"] != "continuous_adamw" or meta["scheme"] != "offline_joint_lora"
            or data["log_sha256"] != sha256(text.encode()).hexdigest()
            or data["trainable_parameters"] != history[0]["trainable_parameters"]):
        raise ValueError("Training configuration, batch plan or log mismatch.")
    if audit_budget(history, batches, decode_csv(text)) != data["budget"]:
        raise ValueError("Inconsistent published budget.")
    metrics = summarize(data["matrix"], source["samples"], bench)
    checks = data["checkpoints"]
    if (metrics != data["metrics"] or data["final"] != data["matrix"][str(len(tasks))]
            or checks.keys() != data["matrix"].keys() or meta["task_coverage"] != data["budget"]["task_coverage"]
            or data["sequential_average"] != sequential["metrics"]["average"]):
        raise ValueError("Inconsistent published scores or coverage.")
    for index, row in data["matrix"].items():
        record = checks[index]
        if (record["update"] != meta["budget_cuts"][int(index) - 1] or record["scores_sha256"] != digest(row)
                or not all(re.fullmatch("[0-9a-f]{64}", record[k]) for k in
                           ("journal_sha256", "checkpoint_sha256", "factors_sha256"))):
            raise ValueError("Invalid checkpoint or evaluation identity.")
    if len({r["factors_sha256"] for r in checks.values()}) != len(tasks):
        raise ValueError("A budget checkpoint was reused.")
    return metrics


def render(model, bench, data):
    tasks = data["meta"]["order"]
    cfg = data["config"]
    name = "Ouro-1.4B" if model == "ouro" else "Inkling 2 Mini Base"
    metric = "OP" if bench == "trace" else "pass@1"
    metrics = data["metrics"]
    value = percent(metrics["average"], bench)
    baseline = percent(data["sequential_average"], bench)
    diff = percent(metrics["average"] - data["sequential_average"], bench, True)
    budget = data["budget"]
    stem = f"{model}-{bench}"
    lines = [f"# {name} · {bench.upper()} · LoRA + mixed training", "",
             f"原生第 {cfg['train_depth']} 轮，种子 11，秩 8。最后一步的宏平均 {metric} 为 **{value}**，"
             f"顺序 LoRA 为 {baseline}，差值 {diff} 个百分点。", "",
             "行对应累计优化步数。所有任务从第一步起均可访问。每个检查点独立评测完整测试集，"
             "各任务及宏平均均用百分制。", "",
             "| 优化步 | " + " | ".join(tasks) + f" | {metric} |",
             "| " + " | ".join(["---:"] * (len(tasks) + 2)) + " |"]
    for i, step in enumerate(data["meta"]["budget_cuts"], 1):
        key = str(i)
        scores = [percent(data["matrix"][key][t]["score"], bench) for t in tasks]
        lines.append("| " + " | ".join([str(step), *scores, percent(metrics["scores"][key], bench)]) + " |")
    lines.extend(["", f"训练共 {budget['examples']:,} 次样本使用、{budget['tokens']:,} 个监督 token、"
                  f"{budget['updates']:,} 个优化步。可训练参数 {data['trainable_parameters']:,} 个。"
                  f"全量评测共 {metrics['generations']:,} 条生成记录，均已从逐条预测复算。", "",
                  f"[精确分数与核验摘要]({stem}.json) · [逐步训练日志](../logs/{stem}.csv) · "
                  f"[SwanLab]({data['swanlab']['url']}) · [训练方案](../README.md) · "
                  "[主结果索引](../../../docs/README.md)", ""])
    return "\n".join(lines)


def published(model, bench):
    stem = f"{model}-{bench}"
    data = read(REPORT / f"{stem}.json")
    metrics = verify(model, bench, data, (LOGS / f"{stem}.csv").read_text())
    if (REPORT / f"{stem}.md").read_text() != render(model, bench, data):
        raise ValueError("The manuscript matrix differs from the audited scores.")
    return metrics


if __name__ == "__main__":
    for model in ("ouro", "inkling"):
        for bench in ("trace", "crg"):
            scores = published(model, bench)
            print(model, bench, percent(scores["average"], bench), scores["generations"])
