"""Assemble the main results from verified Ours trajectories and baselines."""

import argparse
from importlib import import_module
from pathlib import Path

from looplora.report import _table
from looplora.run import dataset_hash, write_json


STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
ARCHIVE = STUDY.BUNDLE.parent / "trace-crg-seven-methods-seed11/report/summary.json"
KEYS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
PAIRED_LABELS = MAIN.LABELS | {"ours": "Ours (rank 8)", "ours-rank32": "Ours (rank 32)"}


def replace_ours(archive, run, root, benchmark):
    order = archive["order"]
    identities = {task: (value["count"], value["ids_sha256"]) for task, value in archive["samples"].items()}
    config = run["config"]
    if (run["order"] != order or config["method"] != "looplora_spectral" or config["rank"] != 8
            or config["spectral_fisher_depths"] != [2, 3, 4] or config["train_depth"] != 4
            or config["depths"] != [4] or config["seed"] != 11):
        raise ValueError(f"Unexpected primary Ours recipe for {benchmark}.")
    if MAIN.common_protocol(run["evaluation"]) != MAIN.common_protocol(archive["frozen_reference"]["evaluation"]):
        raise ValueError(f"Incompatible evaluation protocol for {benchmark}.")
    MAIN.verify_evaluator(run["evaluator"], archive["frozen_reference"]["evaluator"], benchmark)
    MAIN.validate_row(run["frozen"], identities, benchmark)
    frozen = root / benchmark / "frozen-reference.json"
    ours = {"origin": "fresh rank-8 training and vLLM scores", "run_directory": str(root / benchmark / "looplora"),
            **{key: run[key] for key in ("config", "matrix", "training")},
            "artifacts": {key: run[key] for key in ("files", "checkpoints", "rescored_predictions")}}
    methods = archive["methods"] | {"ours": ours}
    MAIN.assert_matched_budgets(methods)
    for method, row in methods.items():
        MAIN.validate_grid(row["matrix"], identities, f"{benchmark}/{method}")
    methods = {key: row | {"metrics": MAIN.metrics(row["matrix"], run["frozen"], order)} for key, row in methods.items()}
    reference = {"path": str(frozen), "sha256": dataset_hash(frozen), "scores": run["frozen"],
                 "evaluation": run["evaluation"], "evaluator": run["evaluator"]}
    return archive | {"methods": methods, "frozen_reference": reference,
                      "frozen_score_deltas": run["frozen_score_deltas"]}


def add_rank32(primary, run, root, benchmark):
    rank8 = primary["methods"]["ours"]
    rank32 = run["config"]
    local = {"run_dir", "frozen_reference", "rank"}
    if rank32["rank"] != 32 or {k: v for k, v in rank32.items() if k not in local} != {
        k: v for k, v in rank8["config"].items() if k not in local
    }:
        raise ValueError(f"Rank-32 Ours differs beyond rank and output paths on {benchmark}.")
    order = primary["order"]
    reference = primary["frozen_reference"]
    if (run["order"] != order or run["frozen"] != reference["scores"]
            or run["evaluation"] != reference["evaluation"] or run["evaluator"] != reference["evaluator"]):
        raise ValueError(f"Rank-32 Ours uses a different test protocol or frozen reference on {benchmark}.")
    identities = {task: (value["count"], value["ids_sha256"]) for task, value in primary["samples"].items()}
    MAIN.validate_grid(run["matrix"], identities, f"{benchmark}/ours-rank32")
    if any(row["trainable_parameters"] != 4 * rank8["training"][stage]["trainable_parameters"]
           for stage, row in run["training"].items()):
        raise ValueError(f"Rank-32 Ours has an unexpected trainable parameter budget on {benchmark}.")
    entry = {"origin": "fresh rank-32 training and vLLM scores", "run_directory": str(root / benchmark / "looplora"),
             **{key: run[key] for key in ("config", "matrix", "training")},
             "artifacts": {key: run[key] for key in ("files", "checkpoints", "rescored_predictions")},
             "metrics": MAIN.metrics(run["matrix"], reference["scores"], order)}
    methods = primary["methods"] | {"ours-rank32": entry}
    MAIN.assert_matched_budgets(methods)
    stages = len(methods) * len(order)
    coverage = {"matrices": len(methods), "trained_stages": stages, "score_cells": stages * len(order)}
    return primary | {"methods": methods, "coverage": coverage}


def render(benchmarks, labels=MAIN.LABELS):
    paired = "ours-rank32" in labels
    variants = ("Ours 的总秩为 8 与 32，分别每轮至多使用 2 与 8 个方向。"
                "两种配置都使用降序硬谱分段和联合 Fisher(2,3,4)。" if paired else
                "Ours 使用总秩 8 的降序硬谱分段、每轮 2 个分量与联合 Fisher(2,3,4)。")
    lines = ["# Ouro-1.4B 主结果", "",
             variants +
             "其他六种方法沿用已核验的四轮 vLLM 轨迹。各阶段评测全部测试任务。", "",
             "最终与即时为百分制。净增益、BWT 和 FWT 用百分点计。"
             "同一 benchmark 的迁移指标使用共同的阶段零参考。", ""]
    for name, benchmark in benchmarks.items():
        title = "TRACE 官方顺序 1" if name == "trace" else "CRG Algorithmic"
        count = "八" if paired else "七"
        lines.extend([f"## {title}", "", f"[{count}张完整阶段矩阵]({name}-matrices.md)", ""])
        rows = []
        for key, label in labels.items():
            run = benchmark["methods"][key]
            metrics = [MAIN.percent(run["metrics"][field], signed=i > 1) for i, field in enumerate(KEYS)]
            parameters = max(row["trainable_parameters"] for row in run["training"].values())
            rows.append([label, *metrics, f"{parameters:,}"])
        lines.extend(_table(["方法", "最终", "即时", "净增益", "BWT", "FWT", "峰值可训练参数"], rows))
        lines.append("")
    baselines = "../../trace-crg-seven-methods-seed11" if paired else "../../../trace-crg-seven-methods-seed11"
    lines.extend(["[精确分数与溯源](main-summary.json) · "
                  f"[六个基线的原始核验]({baselines}/review.md)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--rank32-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    ours_file = root / "report/summary.json"
    archive, ours = (STUDY.read(file)["benchmarks"] for file in (ARCHIVE, ours_file))
    benchmarks = {name: replace_ours(archive[name], ours[name], root, name) for name in ("trace", "crg")}
    provenance = {"baseline_archive_sha256": dataset_hash(ARCHIVE), "ours_report_sha256": dataset_hash(ours_file)}
    labels = MAIN.LABELS
    if args.rank32_root is not None:
        rank32_root = args.rank32_root.resolve(strict=True)
        rank32_file = rank32_root / "report/summary.json"
        paired = STUDY.read(rank32_file)["benchmarks"]
        benchmarks = {name: add_rank32(data, paired[name], rank32_root, name) for name, data in benchmarks.items()}
        provenance["rank32_report_sha256"] = dataset_hash(rank32_file)
        labels = PAIRED_LABELS
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "main-summary.json", {"benchmarks": benchmarks, **provenance})
    (args.output / "main-summary.md").write_text(render(benchmarks, labels), encoding="utf-8")
    for name, benchmark in benchmarks.items():
        (args.output / f"{name}-matrices.md").write_text(MAIN.render_matrices(name, benchmark, labels=labels),
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
