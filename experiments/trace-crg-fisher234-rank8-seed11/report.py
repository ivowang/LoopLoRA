"""Verify completed trajectories and render their stage matrices."""

import argparse
from importlib import import_module
from pathlib import Path
from statistics import mean

from looplora.report import _table
from looplora.run import Config, dataset_hash, evaluation_records, write_json


STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
MAIN_SUMMARY = STUDY.BUNDLE.parent / "trace-crg-seven-methods-seed11/report/summary.json"
LABELS = {"trace": "TRACE 官方顺序 1", "crg": "CRG Algorithmic"}
METRICS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


def audit(root, name, benchmark, receipt, rank=8):
    directory = root / name / "looplora"
    config_path = directory / "config.json"
    config_digest = receipt["configs"][config_path.relative_to(root).as_posix()]
    config = Config(**STUDY.read(STUDY.require_digest(config_path, config_digest)))
    if (config.method != "looplora_spectral" or config.spectral_gamma != 1 or config.rank != rank
            or tuple(config.spectral_fisher_depths) != STUDY.READOUTS or config.train_depth != 4
            or tuple(config.depths) != (4,) or config.stage_limit or config.eval_cap
            or config.eval_split != "test" or config.seed != 11 or not config.full_task_grid
            or config.initial_stage_checkpoint):
        raise ValueError(f"Unexpected study recipe in {config_path}.")
    STUDY.JOBS.verify_training(config, receipt["source_sha256"])
    result = STUDY.finalize(config)
    meta = result["meta"]
    order = benchmark["order"]
    if meta["order"] != order or MAIN.common_protocol(meta["evaluation"]) != MAIN.common_protocol(
        benchmark["frozen_reference"]["evaluation"]
    ):
        raise ValueError(f"The task stream or test protocol differs from the main experiment in {directory}.")
    MAIN.verify_evaluator(meta["evaluator"], benchmark["frozen_reference"]["evaluator"], directory)

    frozen = result["scores"]["0"]["4"]
    matrix = {stage: scores["4"] for stage, scores in result["scores"].items() if stage != "0"}
    identities = {task: (row["count"], row["ids_sha256"]) for task, row in benchmark["samples"].items()}
    MAIN.validate_row(frozen, identities, directory)
    MAIN.validate_grid(matrix, identities, directory)
    frozen_deltas = {task: frozen[task]["score"] - benchmark["frozen_reference"]["scores"][task]["score"]
                     for task in order}

    reference = benchmark["methods"]["ours"]["training"]
    encoded = MAIN.encoded_train_counts(directory / "train.log") if name == "trace" else None
    settings = {"order": order, "samples": benchmark["samples"], "epochs": benchmark["train_epochs"]}
    training = MAIN.training_budget(result["steps"], settings, directory, encoded=encoded)
    for stage, row in training.items():
        prior = reference[stage]
        if any(row[field] != prior[field] for field in MAIN.EXPOSURE_FIELDS):
            raise ValueError(f"Training budget differs from the main experiment in {directory}, stage {stage}.")
        fisher = row["calibration"]
        expected = {str(depth): prior["calibration"]["tokens"] for depth in STUDY.READOUTS}
        if fisher["tokens_by_depth"] != expected or fisher["rank"] != config.spectral_history_rank:
            raise ValueError(f"Unexpected Fisher calibration in {directory}, stage {stage}.")

    rescored = {}
    if name == "crg":
        for task in order:
            examples = evaluation_records(config, Path(config.manifest), task, 4)
            for stage, row in ({"0": frozen} | matrix).items():
                parent = Path(config.frozen_reference).parent if stage == "0" else directory
                path = parent / "predictions" / f"stage-{stage}-depth-4" / f"{task}.json"
                rescored[path.relative_to(root).as_posix()] = MAIN.audit_predictions(path, task, examples, row[task])
    files = [config_path, directory / "training.json", directory / "results.json", Path(config.frozen_reference)]
    checkpoints = {}
    for stage in matrix:
        journal = directory / f"evaluation-{stage}-depth-4.json"
        files.append(journal)
        checkpoints[f"stage-{stage}.pt"] = STUDY.read(journal)["_meta"]["checkpoint_sha256"]
    return {"order": order, "config": meta["config"], "evaluation": meta["evaluation"],
            "evaluator": meta["evaluator"], "frozen": frozen, "matrix": matrix,
            "frozen_score_deltas": frozen_deltas, "metrics": MAIN.metrics(matrix, frozen, order),
            "training": training, "files": {path.relative_to(root).as_posix(): dataset_hash(path) for path in files},
            "checkpoints": checkpoints, "rescored_predictions": rescored}


def render_matrix(name, run):
    order = run["order"]
    percent = MAIN.percent
    rows = [["0 · 冻结 Ouro", *(percent(run["frozen"][task]["score"]) for task in order)]]
    for stage, task in enumerate(order, 1):
        scores = run["matrix"][str(stage)]
        rows.append([f"{stage} · {task}", *(percent(scores[target]["score"]) for target in order)])
    metric = "TRACE 任务指标" if name == "trace" else "逐题精确 pass@1"
    return "\n".join([f"# {LABELS[name]} 阶段 × 任务矩阵", "",
                      f"总秩 {run['config']['rank']}，Fisher(2,3,4)，种子 11，四轮 vLLM。单元格为百分制{metric}。", "",
                      *_table(["阶段 · 已训练任务", *order], rows), ""])


def render_summary(runs, main):
    rank = runs["trace"]["config"]["rank"]
    lines = [f"# 三读出 Fisher 与总秩 {rank} 的结果", "",
             "最终和即时分数为百分制。净增益、BWT 和 FWT 以百分点计。", ""]
    for name, run in runs.items():
        benchmark = main[name]
        rows = []
        for label, metrics in ((f"Ours，秩 {rank}，Fisher(2,3,4)", run["metrics"]),
                               ("历史 Ours，秩 32，Fisher(2,4)", benchmark["methods"]["ours"]["metrics"]),
                               ("主实验 InfLoRA，秩 8", benchmark["methods"]["inflora"]["metrics"])):
            rows.append([label, *(MAIN.percent(metrics[key], signed=index > 1)
                                  for index, key in enumerate(METRICS))])
        changes = tuple(run["frozen_score_deltas"].values())
        updates = sum(row["updates"] for row in run["training"].values())
        tokens = sum(row["tokens"] for row in run["training"].values())
        lines.extend([f"## {LABELS[name]}", "",
                      f"[完整阶段矩阵]({name}-matrix.md)", "",
                      *_table(["方法", "最终", "即时", "净增益", "BWT", "FWT"], rows), "",
                      f"新轨迹共 {updates:,} 次更新和 {tokens:,} 个监督目标 token。"
                      f"冻结参考与主实验的宏平均分差为 {MAIN.percent(mean(changes), signed=True)} 点。", ""])
    lines.extend(["[精确分数和归档摘要](summary.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(8, 32), default=8)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    preparation_path = root / "preparation.json"
    receipt = STUDY.read(preparation_path)
    main_results = STUDY.read(MAIN_SUMMARY)["benchmarks"]
    runs = {name: audit(root, name, main_results[name], receipt, args.rank) for name in LABELS}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", {"source_root": str(root), "benchmarks": runs,
                                             "preparation_sha256": dataset_hash(preparation_path)})
    for name, run in runs.items():
        (args.output / f"{name}-matrix.md").write_text(render_matrix(name, run), encoding="utf-8")
    (args.output / "summary.md").write_text(render_summary(runs, main_results), encoding="utf-8")


if __name__ == "__main__":
    main()
