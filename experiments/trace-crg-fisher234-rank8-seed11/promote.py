"""Assemble seven-method main results from completed rank-8 Ours and verified baselines."""

import argparse
from importlib import import_module
from pathlib import Path

from looplora.report import _table
from looplora.run import dataset_hash, write_json


STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
ARCHIVE = STUDY.BUNDLE.parent / "trace-crg-seven-methods-seed11/report/summary.json"
KEYS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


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


def render(benchmarks):
    lines = ["# Ouro-1.4B 主结果", "",
             "Ours 使用总秩 8 的降序硬谱分段、每轮 2 个分量与联合 Fisher(2,3,4)。"
             "其他六种方法沿用已核验的四轮 vLLM 轨迹。各阶段评测全部测试任务。", "",
             "最终与即时为百分制。净增益、BWT 和 FWT 用百分点计。"
             "同一 benchmark 的迁移指标使用共同的阶段零参考。", ""]
    for name, benchmark in benchmarks.items():
        title = "TRACE 官方顺序 1" if name == "trace" else "CRG Algorithmic"
        lines.extend([f"## {title}", "", f"[七张完整阶段矩阵]({name}-matrices.md)", ""])
        rows = []
        for key, label in MAIN.LABELS.items():
            run = benchmark["methods"][key]
            metrics = [MAIN.percent(run["metrics"][field], signed=i > 1) for i, field in enumerate(KEYS)]
            parameters = max(row["trainable_parameters"] for row in run["training"].values())
            rows.append([label, *metrics, f"{parameters:,}"])
        lines.extend(_table(["方法", "最终", "即时", "净增益", "BWT", "FWT", "峰值可训练参数"], rows))
        lines.append("")
    lines.extend(["[精确分数与溯源](main-summary.json) · "
                  "[六个基线的原始核验](../../../trace-crg-seven-methods-seed11/review.md)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    ours_file = root / "report/summary.json"
    archive, ours = (STUDY.read(file)["benchmarks"] for file in (ARCHIVE, ours_file))
    benchmarks = {name: replace_ours(archive[name], ours[name], root, name) for name in ("trace", "crg")}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "main-summary.json", {"benchmarks": benchmarks,
               "baseline_archive_sha256": dataset_hash(ARCHIVE), "ours_report_sha256": dataset_hash(ours_file)})
    (args.output / "main-summary.md").write_text(render(benchmarks), encoding="utf-8")
    for name, benchmark in benchmarks.items():
        (args.output / f"{name}-matrices.md").write_text(MAIN.render_matrices(name, benchmark), encoding="utf-8")


if __name__ == "__main__":
    main()
