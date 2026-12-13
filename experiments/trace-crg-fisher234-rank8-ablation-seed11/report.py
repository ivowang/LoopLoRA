"""Verify full ablation grids and compare each control with the rank-8 main run."""

import argparse
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import torch

from looplora.adapters import Basis
from looplora.report import _table
from looplora.reproduce import require_digest
from looplora.run import Config, configuration_settings, dataset_hash, evaluation_records, write_json
from looplora.spectral import SpectralAdapter
from looplora.spectral_fisher import penalty


RUNNER = import_module("experiments.trace-crg-fisher234-rank8-ablation-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
PRIMARY_SUMMARY = RUNNER.MAIN / "report" / "summary.json"
BENCHMARKS = {"trace": "TRACE 官方顺序 1", "crg": "CRG Algorithmic"}
ARM_LABELS = {
    "without-fisher": "去掉 Fisher 正则",
    "diagonal-fisher": "逐轮 Fisher",
    "shared": "四轮共享谱增量",
    "reverse": "反序分配谱段",
    "bandwise": "逐段正交",
    "fisher24": "Fisher(2,4)",
}
KEYS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


def audit(shared, benchmark, arm, primary):
    batch = "initial" if (benchmark, arm) == ("crg", "without-fisher") else "complete"
    root = shared / batch
    config_path = RUNNER.config_path(root, benchmark, arm)
    directory = config_path.parent
    receipt = RUNNER.read(root / "preparation.json")
    config = Config(**RUNNER.read(require_digest(config_path, receipt["configs"][config_path.relative_to(root).as_posix()])))
    expected = RUNNER.config_for(root, benchmark, arm)
    settings = json.loads(json.dumps(configuration_settings(config)))
    if settings != json.loads(json.dumps(configuration_settings(expected))):
        raise ValueError(f"Ablation recipe differs from the paired primary recipe in {config_path}.")

    result = RUNNER.read(directory / "results.json")
    training = RUNNER.read(directory / "training.json")
    meta = result["meta"]
    order = primary["order"]
    replay = (benchmark, arm) == RUNNER.TRACE_REPLAY
    if (meta["config"] != settings or meta["order"] != order or training["done"] != len(order)
            or result["steps"] != training["steps"] or training["meta"] != {k: v for k, v in meta.items() if k != "evaluator"}
            or ("replay_of" in meta) != replay or meta["evaluator"]["source_sha256"] != receipt["source_sha256"]
            or (not replay and meta["source_sha256"] != receipt["source_sha256"])):
        raise ValueError(f"Invalid training or evaluation provenance in {directory}.")
    if MAIN.common_protocol(meta["evaluation"]) != MAIN.common_protocol(primary["evaluation"]):
        raise ValueError(f"Ablation evaluation differs from the primary protocol in {directory}.")
    MAIN.verify_evaluator(meta["evaluator"], primary["evaluator"], directory)
    identities = {task: (row["count"], row["ids_sha256"]) for task, row in primary["frozen"].items()}
    frozen = result["scores"]["0"]["4"]
    matrix = {stage: scores["4"] for stage, scores in result["scores"].items() if stage != "0"}
    MAIN.validate_row(frozen, identities, directory)
    MAIN.validate_grid(matrix, identities, directory)
    if result["steps"].keys() != primary["training"].keys():
        raise ValueError(f"Incomplete training counts in {directory}.")

    files, checkpoints = {}, {}
    replay_meta = RUNNER.read(directory / "replay.json") if replay else None
    for stage, step in result["steps"].items():
        prior = primary["training"][stage]
        if any(step[key] != prior[key] for key in ("task", "updates", "tokens", "trainable_parameters")):
            raise ValueError(f"Unmatched training budget in {directory}, stage {stage}.")
        if step["calibration"]["tokens_by_depth"] != {
            str(depth): prior["calibration"]["tokens"] for depth in config.spectral_fisher_depths
        }:
            raise ValueError(f"Incorrect calibration counts in {directory}, stage {stage}.")
        if arm == "without-fisher" and step["mean_weighted_regularizer"] != 0:
            raise ValueError(f"The no-Fisher comparison used a historical penalty in {directory}.")
        journal = directory / f"evaluation-{stage}-depth-4.json"
        shard = RUNNER.read(journal)
        header = shard["_meta"]
        if (shard["4"] != matrix[stage] or header["config"] != settings or header["stage"] != int(stage)
                or header["depth"] != 4 or header["evaluation"] != meta["evaluation"]
                or header["evaluator"] != meta["evaluator"]):
            raise ValueError(f"Invalid vLLM evaluation shard {journal}.")
        filename = f"stage-{stage}.pt"
        checkpoint = Path(replay_meta["directory"]) / filename if replay else directory / filename
        require_digest(checkpoint, header["checkpoint_sha256"])
        if replay and header["checkpoint_sha256"] != replay_meta["stages"][stage]["sha256"]:
            raise ValueError(f"Invalid replayed checkpoint in {journal}.")
        checkpoints[filename] = {"path": str(checkpoint), "sha256": header["checkpoint_sha256"]}
        files[journal.name] = dataset_hash(journal)

    rescored = {}
    if benchmark == "crg":
        for task in order:
            examples = evaluation_records(config, Path(config.manifest), task, 4)
            for stage, row in ({"0": frozen} | matrix).items():
                parent = Path(config.frozen_reference).parent if stage == "0" else directory
                path = parent / "predictions" / f"stage-{stage}-depth-4" / f"{task}.json"
                rescored[path.relative_to(root).as_posix()] = MAIN.audit_predictions(path, task, examples, row[task])
    for name in ("config.json", "training.json", "results.json"):
        files[name] = dataset_hash(directory / name)
    return {"directory": str(directory), "order": order, "matrix": matrix, "frozen": frozen, "meta": meta,
            "metrics": MAIN.metrics(matrix, primary["frozen"], order), "training": result["steps"],
            "checkpoint_files": checkpoints, "files": files, "rescored_predictions": rescored}


class AnchorDisplacement:
    def __init__(self, part, index):
        self.part = part
        self.in_features = part.in_features
        self._anchor = part._anchor
        self.history = [part.history[index]]
        self.index = index

    def update_on(self, columns, step, after):
        return self.part.update_on(columns, step, after + self.index)


@torch.no_grad()
def check_cross_terms(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    stage = state["done"]
    sums = [[0., 0.] for _ in range(stage - 1)]
    for projection in state["bank"].values():
        payload = projection["all"]
        factors = payload["branches"][-1]["factors"]
        part = SpectralAdapter(factors["a"].shape[1], factors["b"].shape[0],
                               Basis("independent", 4, continuation="zero"), device="cpu")
        part.restore(payload)
        for index, pair in enumerate(sums):
            anchor = [AnchorDisplacement(part, index)]
            pair[0] += float(penalty(anchor))
            pair[1] += float(penalty(anchor, diagonal=True))
    return [{"anchor": index, "age": stage - index, "joint": joint,
             "diagonal": diagonal, "cross_term": joint - diagonal}
            for index, (joint, diagonal) in enumerate(sums, 1)]


def render_matrix(control, data):
    order = data["order"]
    rows = [[f"{stage} · {task}", *(MAIN.percent(data["matrix"][str(stage)][target]["score"]) for target in order)]
            for stage, task in enumerate(order, 1)]
    return [f"## {ARM_LABELS[control]}", "", *_table(["阶段 · 已训练任务", *order], rows), ""]


def generation_cost(directory, matrix):
    counters = ("requests", "prompt_tokens", "generated_tokens")
    totals = dict.fromkeys(counters, 0) | {"seconds": 0., "logs": {}}
    for stage, scores in matrix.items():
        log = directory / f"evaluate-{stage}-{stage}-depth-4.log"
        events = {}
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith('{"event": "vllm_generation"'):
                    event = json.loads(line)
                    events[event["task"]] = event
        if events.keys() != scores.keys():
            raise ValueError(f"Incomplete vLLM generation records in {log}.")
        for task, row in events.items():
            if (row["depth"] != 4 or row["requests"] != scores[task]["count"]
                    or any(type(row[key]) is not int or row[key] < 0 for key in counters)
                    or not isfinite(row["seconds"]) or row["seconds"] <= 0):
                raise ValueError(f"Invalid vLLM generation counts or timing in {log} for {task}.")
            for key in counters:
                totals[key] += row[key]
            totals["seconds"] += row["seconds"]
        totals["logs"][log.name] = dataset_hash(log)
    return totals


def render_summary(runs, primary, reference_diagnostics):
    lines = ["# 总秩 8 的 LoopLoRA 消融", "",
             "同一 benchmark 的净增益与 FWT 使用共同的主实验冻结参考。"
             "最终、即时为百分制，其余变化量为百分点。", ""]
    for benchmark, controls in runs.items():
        name = BENCHMARKS[benchmark]
        reference = primary[benchmark]["metrics"]
        rows = []
        for label, values in (("Ours", reference), *((ARM_LABELS[arm], run["metrics"]) for arm, run in controls.items())):
            values_text = [MAIN.percent(values[key], signed=i > 1) for i, key in enumerate(KEYS)]
            rows.append([label, *values_text, MAIN.percent(values["average"] - reference["average"], signed=True)])
        lines.extend([f"## {name}", "", f"[六张完整矩阵]({benchmark}-matrices.md)", "",
                      *_table(["对照", "最终", "即时", "净增益", "BWT", "FWT", "最终分差"], rows), ""])
        diagnostic_rows = []
        diagnostics = [("Ours", 2, reference_diagnostics[benchmark])]
        diagnostics.extend((ARM_LABELS[arm], 8 if arm == "shared" else 2, run) for arm, run in controls.items())
        for label, rank, run in diagnostics:
            norms = [mean(step["spectral"]["phase_norms"][index] for step in run["training"].values())
                     for index in range(4)]
            calibration = sum(step["calibration"]["seconds"] for step in run["training"].values())
            generation = run["generation"]
            diagnostic_rows.append([label, str(rank), *(f"{norm:.3f}" for norm in norms),
                                    f"{calibration:.1f}", f"{generation['seconds']:.1f}",
                                    f"{generation['generated_tokens'] / generation['seconds']:.1f}"])
        lines.extend(_table(["对照", "单轮名义秩", "轮 1 范数", "轮 2 范数", "轮 3 范数", "轮 4 范数",
                             "标定秒数", "生成秒数", "生成 token/s"], diagnostic_rows))
        lines.append("")
    lines.extend(["逐轮范数取每任务新分支在阶段末的投影均值，再跨任务平均。"
                  "生成统计汇总正式阶段日志的 vLLM 生成调用，覆盖相同的测试输入。"
                  "生成长度随模型输出变化，时间包含底座与适配器的计算。"
                  "精确记录还包含请求数和输入、输出 token 数。 [精确分数、日志摘要及跨轮项核验](summary.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.shared.resolve(strict=True)
    primary = RUNNER.read(PRIMARY_SUMMARY)["benchmarks"]
    runs = {benchmark: {arm: audit(root, benchmark, arm, primary[benchmark]) for arm in ARM_LABELS}
            for benchmark in BENCHMARKS}
    cross_terms, reference_diagnostics = {}, {}
    for benchmark in BENCHMARKS:
        diagonal = Path(runs[benchmark]["diagonal-fisher"]["directory"])
        ours = RUNNER.MAIN / benchmark / "looplora"
        reference = primary[benchmark]
        raw = require_digest(ours / "results.json", reference["files"][f"{benchmark}/looplora/results.json"])
        reference_diagnostics[benchmark] = {
            "training": RUNNER.read(raw)["steps"], "generation": generation_cost(ours, reference["matrix"])
        }
        for run in runs[benchmark].values():
            run["generation"] = generation_cost(Path(run["directory"]), run["matrix"])
        cross_terms[benchmark] = {label: {str(stage): check_cross_terms(directory / f"stage-{stage}.pt")
                                         for stage in (2, len(primary[benchmark]["order"]))}
                                  for label, directory in (("ours", ours), ("diagonal", diagonal))}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", {"benchmarks": runs, "primary_report_sha256": dataset_hash(PRIMARY_SUMMARY),
                                             "reference_diagnostics": reference_diagnostics, "cross_terms": cross_terms})
    (args.output / "summary.md").write_text(render_summary(runs, primary, reference_diagnostics), encoding="utf-8")
    for benchmark, controls in runs.items():
        lines = [f"# {BENCHMARKS[benchmark]}消融阶段矩阵", "", "单元格为百分制的四轮测试成绩。", ""]
        for arm, data in controls.items():
            lines.extend(render_matrix(arm, data))
        (args.output / f"{benchmark}-matrices.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
