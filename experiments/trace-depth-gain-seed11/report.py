"""Verify complete TRACE runs and write full four-round phase matrices."""

import argparse
from importlib import import_module
import math
from pathlib import Path

import torch

from looplora.deferred import _Run, _read_json
from looplora.metrics import summarize_run
from looplora.run import dataset_hash, write_json


study = import_module("experiments.trace-depth-gain-seed11.runner")
pass_at_1 = import_module("experiments.trace-spectral-fisher-depths-seed11.four_depth_report").pass_at_1
DEPTH = str(study.DEPTH)
LABELS = {
    "depth_gain_lora": "四轮增益 LoopLoRA",
    "shared_incremental_lora": "固定增益 LoRA",
    "inflora": "InfLoRA",
    "sd_lora": "SD-LoRA",
}


def audit_factors(bank, previous, method, stage):
    expected = {f"core.{layer}.{projection}_proj" for layer in range(24) for projection in ("q", "v")}
    if bank.keys() != expected:
        raise ValueError("A checkpoint does not contain the 48 Ouro Q/V projections.")
    histories = {}
    reference_gains, reference_amplitudes = None, None
    for name, layer in bank.items():
        past = previous.get(name, ())
        if method == "inflora":
            branches = [dict(a=a, b=b) for a, b in layer["updates"]]
            count_valid = len(branches) - len(past) in (0, 1)
        else:
            branches = layer["all"]["branches"]
            count_valid = len(branches) == stage
        if not count_valid:
            raise ValueError(f"Stage {stage} has the wrong branch count at {name}.")
        if method in ("depth_gain_lora", "shared_incremental_lora"):
            gains = torch.stack([branch["gains"] for branch in branches])
            if (gains.shape != (stage, 4) or not torch.isfinite(gains).all() or (gains < 0.).any()
                    or not torch.allclose(gains.mean(dim=1), torch.ones(stage))
                    or (method == "shared_incremental_lora" and not torch.equal(gains, torch.ones_like(gains)))
                    or (reference_gains is not None and not torch.equal(reference_gains, gains))):
                raise ValueError(f"Stage {stage} has invalid shared loop gains at {name}.")
            reference_gains = gains
        elif method == "sd_lora":
            amplitudes = torch.stack([branch["c"] for branch in branches])
            if (amplitudes.shape != (stage, 1) or not torch.isfinite(amplitudes).all()
                    or (reference_amplitudes is not None and not torch.equal(amplitudes, reference_amplitudes))):
                raise ValueError(f"Stage {stage} has invalid SD-LoRA amplitudes at {name}.")
            reference_amplitudes = amplitudes
        # SD-LoRA's old amplitudes are trainable. All methods commit the factors.
        history = [{key: value for key, value in branch.items() if key != "c"} for branch in branches]
        for branch in history:
            rank = branch["a"].shape[0]
            if (not 1 <= rank <= 8 or branch["a"].shape != (rank, 2048) or branch["b"].shape != (2048, rank)
                    or (method != "inflora" and rank != 8)
                    or not torch.isfinite(branch["a"]).all() or not torch.isfinite(branch["b"]).all()):
                raise ValueError(f"Stage {stage} has an invalid LoRA rank or factor at {name}.")
        for earlier, current in zip(past, history[:len(past)], strict=True):
            if earlier.keys() != current.keys() or any(not torch.equal(value, current[key])
                                                        for key, value in earlier.items()):
                raise ValueError(f"Stage {stage} changed frozen history at {name}.")
        histories[name] = history
    if all(len(history) == len(previous.get(name, ())) for name, history in histories.items()):
        raise ValueError(f"Stage {stage} has no new committed LoRA updates.")
    return histories, None if reference_gains is None else reference_gains[-1].tolist()


def training_budget(steps, order):
    budget = {}
    for stage, task in enumerate(order, start=1):
        step = steps[str(stage)]
        epochs = step["epochs"]
        if (step["task"] != task or len(epochs) != 5 or "auxiliary_loss" in step
                or [row["epoch"] for row in epochs] != list(range(1, 6))
                or not math.isfinite(step["loss"]) or step["trainable_parameters"] <= 0):
            raise ValueError(f"Stage {stage} has incompatible four-round training statistics.")
        targets = [epoch["target_tokens"] for epoch in epochs]
        if min(targets) < 1 or sum(targets) != step["tokens"] or step["updates"] <= 0:
            raise ValueError(f"Stage {stage} has an invalid training budget.")
        budget[task] = [step["updates"], step["tokens"], step["padded_tokens"], targets]
    if sum(row[0] for row in budget.values()) != 2220 or sum(row[1] for row in budget.values()) != 2199155:
        raise ValueError("Expected the full TRACE seed-11 training budget.")
    return budget


def verified_run(config, frozen, receipt):
    study.archive_runner.validate_fresh_training(config, receipt)
    run = _Run(config)
    training = _read_json(run.root / "training.json")
    result = _read_json(run.root / "results.json")
    for payload in (training, result):
        run.check_protocol(payload["meta"], run.root)
        if payload["meta"]["order"] != run.order:
            raise ValueError(f"Task order changed in {run.root}.")
    if (training["done"] != len(study.STAGES) or result["steps"] != training["steps"]
            or training["scores"] != {"0": frozen} or result["scores"]["0"] != frozen
            or result["meta"]["evaluator"] != receipt["evaluator"] or run.evaluator != receipt["evaluator"]):
        raise ValueError(f"Incompatible finalized training or evaluator in {run.root}.")
    if (result["scores"].keys() != {"0", *map(str, study.STAGES)}
            or any(depths.keys() != {DEPTH} for depths in result["scores"].values())):
        raise ValueError(f"Unexpected evaluation stage or depth in {run.root}.")
    run.validate_scores(frozen[DEPTH], 0, study.DEPTH, study.FROZEN, complete=True)
    budget = training_budget(result["steps"], run.order)
    history, gains, artifacts = {}, {}, {}
    for stage in study.STAGES:
        path = run.checkpoint(stage)
        digest = run.checkpoint_hash(stage)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        run.check_protocol(checkpoint, path, checkpoint=True)
        if checkpoint["done"] != stage or checkpoint["steps"] != {
                str(index): result["steps"][str(index)] for index in range(1, stage + 1)}:
            raise ValueError(f"Checkpoint step metadata differs in {path}.")
        previous = history
        history, gain = audit_factors(checkpoint["bank"], previous, config.method, stage)
        step = result["steps"][str(stage)]
        if gain is not None:
            if gain != step["depth_gains"]:
                raise ValueError(f"Logged and committed gains differ in {path}.")
            gains[str(stage)] = gain
        elif config.method == "sd_lora":
            projection = next(iter(checkpoint["bank"].values()))
            amplitudes = [branch["c"].item() for branch in projection["all"]["branches"]]
            if amplitudes != step["sd_lora"]["amplitudes"]:
                raise ValueError(f"Logged and committed SD-LoRA amplitudes differ in {path}.")
        elif config.method == "inflora":
            ranks = [branches[-1]["a"].shape[0] if len(branches) > len(previous.get(name, ())) else 0
                     for name, branches in history.items()]
            stats = step["inflora"]
            if (min(ranks), max(ranks), ranks.count(0)) != (
                    stats["min_rank"], stats["max_rank"], stats["zero_rank_projections"]):
                raise ValueError(f"Logged and committed InfLoRA ranks differ in {path}.")
        meta = run.shard_metadata(stage, study.DEPTH, digest)
        scores = run.read_shard(stage, study.DEPTH, meta, complete=True)
        if any(not 0 <= point["score"] <= 1 for point in scores.values()):
            raise ValueError(f"Stage {stage} has a TRACE score outside the unit interval.")
        if scores != result["scores"][str(stage)][DEPTH] or sum(p["count"] for p in scores.values()) != study.SAMPLES:
            raise ValueError(f"Finalized stage {stage} does not match its full test shard.")
        artifacts[str(stage)] = {"checkpoint_sha256": digest,
                                 "evaluation_sha256": dataset_hash(run.journal(stage, study.DEPTH))}
    metrics = summarize_run(result["scores"], run.order, (study.DEPTH,), study.DEPTH)
    if metrics != result["summary"]:
        raise ValueError(f"Stored metrics differ from fresh computation in {run.root}.")
    return {
        "task_order": run.order, "steps": result["steps"], "scores": result["scores"], "metrics": metrics[DEPTH],
        "budget": budget, "depth_gains": gains,
        "pass_at_1": pass_at_1(result["scores"][str(len(study.STAGES))][DEPTH], run.root),
        "artifacts": artifacts, "results_sha256": dataset_hash(run.root / "results.json"),
    }


def summarize(root):
    receipt, configs = study.verified_preparation(root)
    frozen = _read_json(root / study.FROZEN)
    if frozen["meta"] != {key: receipt[key] for key in ("evaluation", "evaluator")}:
        raise ValueError("The frozen scores came from a different evaluator.")
    if any(not 0 <= point["score"] <= 1 for point in frozen["scores"]["0"][DEPTH].values()):
        raise ValueError("The frozen reference has a TRACE score outside the unit interval.")
    orders = {order: {} for order in study.ORDERS}
    for (order, method), config in configs.items():
        orders[order][method] = verified_run(config, frozen["scores"]["0"], receipt)
    for order, methods in orders.items():
        if any(row["budget"] != methods["inflora"]["budget"] for row in methods.values()):
            raise ValueError(f"Training budgets are not matched in {order}.")
    return {"preparation": receipt, "orders": orders}


def render_matrices(order, methods):
    tasks = methods["inflora"]["task_order"]
    lines = [f"# TRACE {order} 四轮阶段矩阵", "", "每行是完成相应任务后的模型，每列是完整测试得分。"]
    for method, result in methods.items():
        lines += ["", f"## {LABELS[method]}", "",
                  "| 训练阶段 | " + " | ".join(tasks) + " |",
                  "| --- |" + " ---: |" * len(tasks)]
        for stage, task in enumerate(tasks, start=1):
            scores = result["scores"][str(stage)][DEPTH]
            cells = " | ".join(f"{100 * scores[test]['score']:.2f}" for test in tasks)
            lines.append(f"| {stage} {task} | {cells} |")
    return "\n".join(lines) + "\n"


def render_summary(summary):
    lines = ["# TRACE 四轮增益结果", "",
             "最终、即时和 pass@1 为百分制得分。即时增益和 BWT 以百分点计。pass@1 对五个准确率任务取宏平均。",
             "", "| 顺序 | 方法 | 最终 | 即时 | 即时增益 | BWT | pass@1 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for order, methods in summary["orders"].items():
        for method, result in methods.items():
            metrics = result["metrics"]
            scores = " | ".join(f"{100 * metrics[key]:.2f}" for key in ("average", "immediate", "acquisition", "bwt"))
            lines.append(f"| {order} | {LABELS[method]} | {scores} | {100 * result['pass_at_1']['macro']:.2f} |")
    lines += ["", "[顺序 1 阶段矩阵](order-1.md) · [顺序 2 阶段矩阵](order-2.md)"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    summary = summarize(root)
    output = args.output or root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    for index, (order, methods) in enumerate(summary["orders"].items(), start=1):
        (output / f"order-{index}.md").write_text(render_matrices(order, methods), encoding="utf-8")
    print(f"Verified eight training trajectories and 64 full depth-4 scoring shards. Reports in {output}.")


if __name__ == "__main__":
    main()
