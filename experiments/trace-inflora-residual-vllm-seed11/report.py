"""Verify and report the paired static InfLoRA and residual vLLM results."""

import argparse
from pathlib import Path

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _read_json
from looplora.metrics import summarize_depth, summarize_run
from looplora.run import Config, read_frozen_reference


ORDERS = ("order1", "order2")
METHODS = ("inflora", "inflora_residual")


def matching_panel(result):
    return {
        stage: {depth: {task: point.get("panel", point) for task, point in tasks.items()}
                for depth, tasks in depths.items()}
        for stage, depths in result["scores"].items()
    }


def read_verified(root, order, method):
    config = Config(**_read_json(root / "config.json"))
    run = _Run(config)
    path = root / "results.json"
    result = _read_json(path)
    run.check_protocol(result["meta"], path)
    if result["meta"]["evaluator"] != run.evaluator or result["meta"]["order"] != run.order:
        raise ValueError(f"Unexpected evaluator or TRACE order in {path}.")
    if config.order != order or run.order != list(TASK_ORDERS["trace"][order]) or config.seed != 11:
        raise ValueError(f"Expected the complete eight-task seed-11 experiment in {path}.")
    if config.method != method or config.eval_backend != "vllm":
        raise ValueError(f"Unexpected method or engine in {path}.")
    if result["scores"]["0"] != read_frozen_reference(config.frozen_reference, run.protocol, backend="vllm"):
        raise ValueError(f"Wrong frozen reference in {path}.")
    for depth in config.depths:
        run.validate_scores(result["scores"]["0"][str(depth)], 0, depth, path, complete=True)
    for stage in range(1, 9):
        digest = run.checkpoint_hash(stage)
        if result["steps"][str(stage)]["task"] != run.order[stage - 1]:
            raise ValueError(f"Wrong trained task at stage {stage} in {path}.")
        for depth in config.depths:
            scores = run.read_shard(stage, depth, run.shard_metadata(stage, depth, digest), complete=True)
            if scores != result["scores"][str(stage)][str(depth)]:
                raise ValueError(f"Result differs from its depth shard at stage {stage}, depth {depth} in {path}.")
    summary = summarize_run(result["scores"], run.order, config.depths, config.train_depth)
    if result["summary"] != summary:
        raise ValueError(f"Result summary differs from its scores in {path}.")
    return result


def verify_pair(baseline, residual):
    for field in ("evaluation", "evaluator", "order"):
        if baseline["meta"][field] != residual["meta"][field]:
            raise ValueError(f"Unmatched InfLoRA comparison field {field}.")
    if baseline["scores"]["0"] != residual["scores"]["0"]:
        raise ValueError("The two methods must use the same frozen scores.")
    variant = {"method", "run_dir", "residual_rank", "residual_warmup", "residual_learning_rate"}
    if ({k: v for k, v in baseline["meta"]["config"].items() if k not in variant}
            != {k: v for k, v in residual["meta"]["config"].items() if k not in variant}):
        raise ValueError("The two methods have unmatched training or evaluation settings.")
    for stage in baseline["steps"]:
        for field in ("task", "updates", "tokens", "padded_tokens"):
            if baseline["steps"][stage][field] != residual["steps"][stage][field]:
                raise ValueError(f"Mismatched training {field} at stage {stage}.")


def pct(value):
    return f"{100 * value:.2f}"


def report(root):
    lines = ["# TRACE 两顺序的逐轮残差 InfLoRA", "",
             "Ouro-1.4B，种子 11，两条官方顺序各八个任务。静态 InfLoRA 与逐轮残差均用 vLLM 0.18.0 评测。", "",
             "| 顺序 | 深度与样本 | 静态最终 | 残差最终 | 差值 | 静态即时 | 残差即时 | 静态 BWT | 残差 BWT |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    tasks, costs = [], []
    for index, order in enumerate(ORDERS, 1):
        baseline, residual = [read_verified(root / order / method, order, method) for method in METHODS]
        verify_pair(baseline, residual)
        run_order = baseline["meta"]["order"]
        pairs = [("2，配对面板", baseline["summary"]["2"], residual["summary"]["2"]),
                 ("4，完整测试", baseline["summary"]["4"], residual["summary"]["4"]),
                 ("4，配对面板", summarize_depth(matching_panel(baseline), run_order, 4),
                  summarize_depth(matching_panel(residual), run_order, 4))]
        for label, before, after in pairs:
            delta = 100 * (after["average"] - before["average"])
            values = [pct(before["average"]), pct(after["average"]), f"{delta:+.2f}",
                      pct(before["immediate"]), pct(after["immediate"]), pct(before["bwt"]), pct(after["bwt"])]
            lines.append(f"| {index} | {label} | " + " | ".join(values) + " |")
        tasks.extend(["", f"## 顺序 {index} 最终逐任务", "",
                      "| 任务 | 静态 2 轮 | 残差 2 轮 | 静态 4 轮 | 残差 4 轮 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for task in run_order:
            values = [pct(result["summary"][depth]["per_task"][task]["final"])
                      for depth in ("2", "4") for result in (baseline, residual)]
            tasks.append(f"| {task} | " + " | ".join(values) + " |")
        calibration = [step["residual"] for step in residual["steps"].values()]
        target_tokens = sum(step["calibration_target_tokens"] for step in calibration)
        calibration_min = sum(step["calibration_seconds"] for step in calibration) / 60
        peak_gib = max(step["peak_bytes"] for step in residual["steps"].values()) / 2**30
        costs.append(f"| {index} | {target_tokens:,} | {calibration_min:.2f} | {peak_gib:.2f} |")
    lines.extend(["", "最终分数与即时习得按百分制报告，差值和 BWT 用百分点表示。",
                  *tasks, "", "## 逐轮残差的额外成本", "",
                  "| 顺序 | 方向选择的目标 token | 方向选择耗时（分钟） | 阶段峰值显存（GiB） |",
                  "| --- | ---: | ---: | ---: |", *costs, ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    markdown = report(args.root)
    if args.output is None:
        print(markdown)
    else:
        args.output.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
