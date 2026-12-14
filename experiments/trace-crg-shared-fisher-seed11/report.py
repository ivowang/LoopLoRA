"""Audit the new trajectories and render the main and ablation matrices."""

import argparse
import hashlib
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean

import torch

from looplora.deferred import _read_json
from looplora.report import _table
from looplora.run import Config, dataset_hash, evaluation_records, tensor_bytes, write_json


STUDY = import_module(f"experiments.{Path(__file__).resolve().parent.name}.runner")
MAIN = STUDY.MAIN
LABELS = {key: value for key, value in MAIN.LABELS.items() if key != "ours"} | {
    "ours-rank8": "Ours (rank 8)", "ours-rank32": "Ours (rank 32)",
}
ABLATIONS = {
    "ours-rank8": "Ours (rank 8, Fisher 2/3/4)",
    "without-fisher": "No Fisher",
    "final-fisher": "Fisher 4",
    "fisher24": "Fisher 2/4",
}
TITLES = {"trace": "TRACE 官方顺序 1", "crg": "CRG Algorithmic"}
METRICS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


def check_stage(path, stage, config, earlier, stats):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    bank = checkpoint["bank"]
    if (checkpoint["done"] != stage or not bank or (earlier is not None and bank.keys() != earlier.keys())
            or tensor_bytes(bank) != stats["adapter_state_tensor_bytes"]):
        raise ValueError(f"Invalid state at {path}.")
    trainable = 0
    for name, record in bank.items():
        part = record["all"]
        branches = part["branches"]
        history = part["history"]
        if len(branches) != stage or len(history) != (stage if config.strength else 0):
            raise ValueError(f"Unexpected branch or Fisher count in {path}, projection {name}.")
        a, b = branches[-1]["a"], branches[-1]["b"]
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != config.rank or b.shape[1] != config.rank
                or not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in (a, b))
                or (history and (history[-1].shape != (a.shape[1], config.shared_fisher_rank)
                                 or history[-1].dtype != torch.float32 or not torch.isfinite(history[-1]).all()))):
            raise ValueError(f"Invalid factor or Fisher shape in {path}, projection {name}.")
        if earlier is not None:
            previous = earlier[name]["all"]
            for old, new in zip(previous["branches"], branches[:-1], strict=True):
                if any(not torch.equal(old[key], new[key]) for key in ("a", "b")):
                    raise ValueError(f"An older LoRA branch changed in {path}, projection {name}.")
            for old, new in zip(previous["history"], history[:-1], strict=True):
                if not torch.equal(old, new):
                    raise ValueError(f"An older Fisher summary changed in {path}, projection {name}.")
        trainable += a.numel() + b.numel()
    if trainable != stats["trainable_parameters"]:
        raise ValueError(f"Saved branch size differs from the optimized parameter budget in {path}.")
    return bank


def factor_digest(bank):
    digest = hashlib.sha256()
    for name, record in sorted(bank.items()):
        digest.update(name.encode())
        branch, = record["all"]["branches"]
        for factor in ("a", "b"):
            digest.update(branch[factor].contiguous().numpy().tobytes())
    return digest.hexdigest()


def audit(root, benchmark, arm, reference, receipt):
    config_path = STUDY.config_path(root, benchmark, arm)
    directory = config_path.parent
    config = Config(**_read_json(config_path))
    STUDY.JOBS.verify_training(config, receipt["source_sha256"])
    result = STUDY.finalize(config)
    meta = result["meta"]
    order = reference["order"]
    if (meta["order"] != order or MAIN.common_protocol(meta["evaluation"])
            != MAIN.common_protocol(reference["frozen_reference"]["evaluation"])):
        raise ValueError(f"The task stream or evaluation protocol differs in {directory}.")
    MAIN.verify_evaluator(meta["evaluator"], reference["frozen_reference"]["evaluator"], directory)
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in reference["samples"].items()}
    frozen = result["scores"]["0"]["4"]
    matrix = {stage: row["4"] for stage, row in result["scores"].items() if stage != "0"}
    MAIN.validate_row(frozen, identities, directory)
    MAIN.validate_grid(matrix, identities, directory)
    prior = reference["methods"]["ours"]["training"]
    budget = {"order": order, "samples": reference["samples"], "epochs": reference["train_epochs"]}
    encoded = MAIN.encoded_train_counts(directory / "train.log") if benchmark == "trace" else None
    training = MAIN.training_budget(result["steps"], budget, directory, encoded=encoded)
    previous = None
    files = [config_path, directory / "train.log", directory / "training.json", directory / "results.json"]
    checkpoints = {}
    first_factors = None
    for stage_number in range(1, len(order) + 1):
        stage = str(stage_number)
        step = result["steps"][stage]
        row = training[stage]
        if any(row[field] != prior[stage][field] for field in MAIN.EXPOSURE_FIELDS):
            raise ValueError(f"Mismatched supervised exposure in {directory}, stage {stage}.")
        location = f"{directory} stage {stage}"
        STUDY.check_calibration(row, config, location, expected_tokens=prior[stage]["calibration"]["tokens"])
        penalty = step["mean_weighted_regularizer"]
        if (not isfinite(penalty) or penalty < 0
                or ((stage_number == 1 or not config.strength) and penalty != 0)
                or (stage_number > 1 and config.strength and penalty <= 0)):
            raise ValueError(f"Unexpected regularizer value at {location}.")
        row["mean_weighted_regularizer"] = penalty
        path = directory / f"stage-{stage}.pt"
        journal = directory / MAIN.journal_name(stage)
        checkpoint_digest = _read_json(journal)["_meta"]["checkpoint_sha256"]
        checkpoints[path.name] = {"sha256": checkpoint_digest, "bytes": path.stat().st_size}
        previous = check_stage(path, stage_number, config, previous, row)
        if stage_number == 1:
            first_factors = factor_digest(previous)
        row["fisher_tensor_bytes"] = sum(tensor_bytes(layer["all"]["history"]) for layer in previous.values())
        files.append(journal)

    predictions = {}
    if benchmark == "crg":
        for task in order:
            examples = evaluation_records(config, Path(config.manifest), task, 4)
            for stage, row in matrix.items():
                path = MAIN.prediction_path(directory, stage, task)
                predictions[path.relative_to(root).as_posix()] = MAIN.audit_predictions(path, task, examples, row[task])
    return {"origin": "fresh shared LoRA training and stage evaluation", "run_directory": str(directory),
            "config": meta["config"], "matrix": matrix, "training": training,
            "metrics": MAIN.metrics(matrix, frozen, order),
            "artifacts": {"files": {path.relative_to(root).as_posix(): dataset_hash(path) for path in files},
                          "checkpoints": checkpoints, "stage1_factors_sha256": first_factors,
                          "rescored_predictions": predictions}}


def summarize(root):
    receipt = STUDY.prepared(root)
    STUDY.check_canaries(root, receipt)
    archive = _read_json(STUDY.PRIOR)["benchmarks"]
    benchmarks = {}
    for benchmark in STUDY.BENCHMARKS:
        baseline = archive[benchmark]
        order, samples = (baseline[key] for key in ("order", "samples"))
        stage0_path = root / benchmark / "frozen-reference.json"
        reference = _read_json(stage0_path)
        frozen = reference["scores"]["0"]["4"]
        fresh = {arm: audit(root, benchmark, arm, baseline, receipt) for arm in STUDY.ARMS}
        model_parameters = fresh["ours-rank8"]["training"]["1"]["trainable_parameters"]
        for arm, run in fresh.items():
            expected = (STUDY.ARMS[arm][0] // 8) * model_parameters
            if any(row["trainable_parameters"] != expected for row in run["training"].values()):
                raise ValueError(f"Unexpected rank scaling in {benchmark}/{arm}.")
        rescored = {}
        if benchmark == "crg":
            config = STUDY.recipe(root, benchmark, "ours-rank8")
            for task in order:
                examples = evaluation_records(config, Path(config.manifest), task, 4)
                path = MAIN.prediction_path(stage0_path.parent, 0, task)
                rescored[path.relative_to(root).as_posix()] = MAIN.audit_predictions(path, task, examples, frozen[task])
        methods = {method: run | {"metrics": MAIN.metrics(run["matrix"], frozen, order)}
                   for method, run in baseline["methods"].items() if method in LABELS} | {
                       arm: fresh[arm] for arm in LABELS if arm in fresh
                   }
        controls = {arm: fresh[arm] for arm in ABLATIONS}
        identities = {task: (row["count"], row["ids_sha256"]) for task, row in samples.items()}
        for run in methods.values():
            MAIN.validate_grid(run["matrix"], identities, run["run_directory"])
        budgets = {key: {"training": dict(sorted(run["training"].items()))}
                   for key, run in (methods | controls).items()}
        MAIN.assert_matched_budgets(budgets)
        benchmarks[benchmark] = {
            "order": order, "samples": samples, "methods": methods, "ablations": controls,
            "frozen_reference": {"scores": frozen, "path": str(stage0_path), "sha256": dataset_hash(stage0_path),
                                 "rescored_predictions": rescored, **reference["meta"],
                                 "archived_score_deltas": {
                                     task: frozen[task]["score"] - baseline["frozen_reference"]["scores"][task]["score"]
                                     for task in order
                                 }},
        }
    return {"benchmarks": benchmarks, "source_root": str(root), "baseline_archive_sha256": dataset_hash(STUDY.PRIOR),
            "preparation_sha256": dataset_hash(root / "preparation.json"),
            "preflight_sha256": {
                path.outputs[0].name: dataset_hash(path.outputs[0]) for path in STUDY.canary_jobs(root).values()
            }}


def metrics_table(runs, labels, *, ablation):
    rows = []
    primary = runs["ours-rank8"]["metrics"]["average"]
    for arm, label in labels.items():
        run = runs[arm]
        values = [MAIN.percent(run["metrics"][key], signed=i > 1) for i, key in enumerate(METRICS)]
        training = run["training"]
        if ablation:
            values.append(MAIN.percent(run["metrics"]["average"] - primary, signed=True))
            values.append(f"{sum(row.get('calibration', {}).get('seconds', 0.) for row in training.values()):.1f}")
        else:
            values.append(f"{max(row['trainable_parameters'] for row in training.values()):,}")
        rows.append([label, *values])
    suffix = ["最终 Δ", "标定秒数"] if ablation else ["峰值可训练参数"]
    return _table(["方法", "最终", "即时", "净增益", "BWT", "FWT", *suffix], rows)


def resources(benchmark):
    last = str(len(benchmark["order"]))
    rows = []
    for arm in ("ours-rank8", "ours-rank32"):
        run = benchmark["methods"][arm]
        step = run["training"][last]
        fisher = step["fisher_tensor_bytes"]
        adapters = step["adapter_state_tensor_bytes"] - fisher
        seconds = sum(row["calibration"]["seconds"] for row in run["training"].values())
        rows.append([LABELS[arm], f"{adapters / 2**20:.2f}", f"{fisher / 2**20:.2f}", f"{seconds:.1f}"])
    return _table(["方法", "末阶段 LoRA 状态 (MiB)", "末阶段 Fisher 状态 (MiB)", "累计标定秒数"], rows)


def render_summary(summary, *, ablation):
    title = "共享 LoRA 的联合 Fisher 消融" if ablation else "共享 LoRA 与多深度 Fisher 主结果"
    intro = ("消融以秩 8 的 Ours 为参照。最终 Δ 是相对该方法的最终分变化。标定秒数为整条轨迹之和。"
             if ablation else "Ours 两档秩均在四轮复用同一组 LoRA 权重。六条基线沿用已核验的轨迹。")
    points = "净增益、BWT、FWT 和最终 Δ" if ablation else "净增益、BWT 和 FWT"
    lines = [f"# {title}", "", intro, "", f"最终和即时分数为百分制。{points}以百分点计。", ""]
    for name in STUDY.BENCHMARKS:
        benchmark = summary["benchmarks"][name]
        lines.extend([f"## {TITLES[name]}", "",
                      f"[完整阶段矩阵]({name}-{'ablations' if ablation else 'matrices'}.md)", ""])
        key, labels = ("ablations", ABLATIONS) if ablation else ("methods", LABELS)
        lines.extend([*metrics_table(benchmark[key], labels, ablation=ablation), ""])
        if ablation:
            digests = {run["artifacts"]["stage1_factors_sha256"] for run in benchmark[key].values()}
            equality = ("四条秩 8 轨迹的首阶段 LoRA 因子逐张量一致。" if len(digests) == 1
                        else f"四条秩 8 轨迹的首阶段 LoRA 因子共有 {len(digests)} 个不同的张量摘要。")
            primary = benchmark[key]["ours-rank8"]["matrix"]["1"]
            score_deltas = [
                [run["matrix"]["1"][task]["score"] - point["score"] for task, point in primary.items()]
                for run in benchmark[key].values()
            ]
            stage1_macro = 100 * max(abs(mean(row)) for row in score_deltas)
            stage1_task = 100 * max(abs(delta) for row in score_deltas for delta in row)
            lines.extend([equality + f"首阶段独立评测相对参照的最大宏平均差为 {stage1_macro:.4f} 点，"
                          f"最大单任务差为 {stage1_task:.4f} 点。", ""])
        else:
            lines.extend([*resources(benchmark), ""])
            deltas = tuple(benchmark["frozen_reference"]["archived_score_deltas"].values())
            lines.extend([f"新冻结参考相对归档的平均变化为 {100 * mean(deltas):+.4f} 点，"
                          f"最大单任务绝对变化为 {100 * max(map(abs, deltas)):.4f} 点。", ""])
    return "\n".join([*lines, "[精确分数和溯源](summary.json)", ""])


def publish(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    for ablation in (False, True):
        name = "ablation-summary.md" if ablation else "main-summary.md"
        (output / name).write_text(render_summary(summary, ablation=ablation), encoding="utf-8")
    for name, benchmark in summary["benchmarks"].items():
        matrices = MAIN.render_matrices(name, benchmark, labels=LABELS)
        (output / f"{name}-matrices.md").write_text(matrices, encoding="utf-8")
        controls = benchmark | {"methods": benchmark["ablations"]}
        (output / f"{name}-ablations.md").write_text(MAIN.render_matrices(name, controls, labels=ABLATIONS),
                                                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(summarize(args.root.resolve(strict=True)), args.output.resolve())


if __name__ == "__main__":
    main()
