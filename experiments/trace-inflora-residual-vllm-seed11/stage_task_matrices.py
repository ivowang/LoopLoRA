"""Complete and render the eight-stage TRACE score matrices."""

import argparse
import fcntl
from pathlib import Path

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _read_json, _validate_point
from looplora.run import Config, dataset_hash, evaluate_scores, event, write_json
from report import METHODS, ORDERS, pct


BUNDLE = Path(__file__).resolve().parent
DEPTHS = (2, 4)
METHOD_LABELS = {"inflora": "静态 InfLoRA", "inflora_residual": "Ours（逐轮残差 InfLoRA）"}
DEPTH_LABELS = {2: "固定测试子集", 4: "完整测试集"}


def matrix_metadata(result, order, method, depth):
    return {
        "order": order,
        "method": method,
        "depth": depth,
        "task_order": result["meta"]["order"],
        "evaluation": result["meta"]["evaluation"],
        "evaluator": result["meta"]["evaluator"],
    }


def missing_tasks(result, stage, depth):
    archived = result["scores"][str(stage)][str(depth)]
    return [task for task in result["meta"]["order"] if task not in archived]


def validate_stage(record, tasks, frozen, checkpoint_sha, location):
    if record["checkpoint_sha256"] != checkpoint_sha or record["scores"].keys() != set(tasks):
        raise ValueError(f"Unexpected checkpoint or supplementary tasks in {location}.")
    for task, point in record["scores"].items():
        reference = frozen[task]
        _validate_point(point, (reference["count"], reference["ids_sha256"]), f"{location}, {task}")
        if "panel" in reference:
            panel = reference["panel"]
            _validate_point(point.get("panel"), (panel["count"], panel["ids_sha256"]),
                            f"{location}, matched panel for {task}")
        elif "panel" in point:
            raise ValueError(f"Unexpected nested panel for {task} in {location}.")


def evaluate_missing(root, order, method, depth, output):
    import torch

    from looplora.vllm_backend import VLLMBackend

    directory = root / order / method
    config = Config(**_read_json(directory / "config.json"))
    run = _Run(config)
    result = _read_json(directory / "results.json")
    run.check_protocol(result["meta"], directory / "results.json")
    if (config.order != order or config.method != method or config.seed != 11
            or config.eval_backend != "vllm" or len(run.order) != 8 or depth not in config.depths
            or result["meta"]["order"] != run.order or result["meta"]["evaluator"] != run.evaluator):
        raise ValueError(f"Expected the archived seed-11 vLLM protocol in {directory}.")
    metadata = matrix_metadata(result, order, method, depth)
    supplement = _read_json(output) if output.exists() else {"meta": metadata, "stages": {}}
    stages = {str(stage): missing_tasks(result, stage, depth) for stage in range(1, 9)}
    stages = {stage: tasks for stage, tasks in stages.items() if tasks}
    if supplement["meta"] != metadata or supplement["stages"].keys() - stages.keys():
        raise ValueError(f"Incompatible supplementary scores in {output}.")
    frozen = result["scores"]["0"][str(depth)]
    backend = None
    for key, tasks in stages.items():
        stage = int(key)
        checkpoint_sha = run.checkpoint_hash(stage)
        original = run.read_shard(stage, depth, run.shard_metadata(stage, depth, checkpoint_sha), complete=True)
        if original != result["scores"][key][str(depth)]:
            raise ValueError(f"The archived scores differ from the stage {stage} shard in {directory}.")
        if key in supplement["stages"]:
            validate_stage(supplement["stages"][key], tasks, frozen, checkpoint_sha, output)
            continue
        checkpoint_path = run.checkpoint(stage)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        run.check_protocol(checkpoint, checkpoint_path, checkpoint=True)
        if checkpoint.get("done") != stage or "bank" not in checkpoint:
            raise ValueError(f"Expected a complete stage {stage} checkpoint in {checkpoint_path}.")
        if backend is None:
            backend = VLLMBackend(config, depth, tasks=len(run.order))
        backend.restore(checkpoint["bank"])
        del checkpoint
        points = evaluate_scores(config, run.manifest, {depth: tasks}, backend.predict)[str(depth)]
        record = {"checkpoint_sha256": checkpoint_sha, "scores": points}
        validate_stage(record, tasks, frozen, checkpoint_sha, output)
        supplement["stages"][key] = record
        write_json(output, supplement)
        event("stage_matrix_completed", order=order, method=method, depth=depth, stage=stage, tasks=len(tasks))


def order_label(order):
    return order.replace("order", "order-", 1)


def read_matrix(artifact, order, method, depth, supplement_dir):
    entry = artifact["runs"][order][method]
    path = BUNDLE / entry["reference_dir"] / "results.json"
    if dataset_hash(path) != entry["results_sha256"]:
        raise ValueError(f"Unexpected result digest in {path}.")
    result = _read_json(path)
    supplement_path = supplement_dir / order_label(order) / method / f"depth-{depth}.json"
    supplement = _read_json(supplement_path)
    if supplement["meta"] != matrix_metadata(result, order, method, depth):
        raise ValueError(f"Evaluation metadata differs from the archive in {supplement_path}.")
    tasks = result["meta"]["order"]
    if tasks != list(TASK_ORDERS["trace"][order]):
        raise ValueError(f"Unexpected TRACE task order in {path}.")
    matrix = {}
    expected_stages = set()
    depth_key = str(depth)
    for stage in range(1, 9):
        key = str(stage)
        row = result["scores"][key][depth_key].copy()
        missing = missing_tasks(result, stage, depth)
        if missing:
            expected_stages.add(key)
            record = supplement["stages"][key]
            validate_stage(record, missing, result["scores"]["0"][depth_key],
                           entry["checkpoints"][key]["sha256"], supplement_path)
            row.update(record["scores"])
        if row.keys() != set(tasks):
            raise ValueError(f"Incomplete eight-task matrix row {stage} in {supplement_path}.")
        matrix[stage] = row
    if supplement["stages"].keys() != expected_stages:
        raise ValueError(f"Unexpected supplementary stages in {supplement_path}.")
    return tasks, matrix


def render_matrices(supplement_dir, output_dir):
    artifact = _read_json(BUNDLE / "artifacts.json")
    columns = TASK_ORDERS["trace"]["order1"]
    for number, order in enumerate(ORDERS, 1):
        lines = [
            f"# 逐轮残差 InfLoRA 对照 · TRACE 顺序 {number}", "",
            "Ouro-1.4B，种子 11。行表示完成该任务训练后的检查点，粗体标出刚训练完的任务得分。",
            "任务列在两个顺序中均按官方顺序 1 排列。分数以百分制呈现，保留两位小数。", "",
            "[文档索引](../../README.md) · [实验总览](README.md) · "
            "[顺序敏感性分析](order-sensitivity.md)", "",
        ]
        for depth in DEPTHS:
            lines.extend([f"## 深度 {depth}，{DEPTH_LABELS[depth]}", ""])
            for method in METHODS:
                tasks, matrix = read_matrix(artifact, order, method, depth, supplement_dir)
                lines.extend([f"### {METHOD_LABELS[method]}", "",
                              "| 阶段与训练任务 | " + " | ".join(columns) + " |",
                              "| --- | " + " | ".join(["---:"] * len(columns)) + " |"])
                for stage, trained in enumerate(tasks, 1):
                    cells = [pct(matrix[stage][task]["score"]) for task in columns]
                    just_trained = columns.index(trained)
                    cells[just_trained] = f"**{cells[just_trained]}**"
                    lines.append(f"| {stage} · {trained} | " + " | ".join(cells) + " |")
                lines.append("")
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"order-{number}.md"
        output.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote four 8 × 8 score matrices to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    evaluator = commands.add_parser("evaluate", help="Evaluate previously missing task scores.")
    evaluator.add_argument("--root", type=Path, required=True)
    evaluator.add_argument("--order", choices=ORDERS, required=True)
    evaluator.add_argument("--method", choices=METHODS, required=True)
    evaluator.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    evaluator.add_argument("--output", type=Path, required=True)
    renderer = commands.add_parser("render", help="Render both orders from the archived scores.")
    renderer.add_argument("--supplement-dir", type=Path, default=BUNDLE / "supplementary-scores")
    renderer.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "evaluate":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another evaluator owns {args.output}.") from error
            evaluate_missing(args.root, args.order, args.method, args.depth, args.output)
    else:
        render_matrices(args.supplement_dir, args.output_dir)


if __name__ == "__main__":
    main()
