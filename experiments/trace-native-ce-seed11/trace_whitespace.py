"""Measure TRACE answer-format sensitivity from the audited vLLM outputs."""

import argparse
import json
from pathlib import Path

from looplora.data import ORDERS, TRACE_EVALUATION_REVISION
from looplora.deferred import _read_json, _sample_identity
from looplora.metrics import summarize_depth
from looplora.report import _table
from looplora.reproduce import require_digest
from looplora.run import dataset_hash, load_rows, measured_score, verify_split_hash, write_json
from looplora.scoring import TRACE_EXACT_MATCH_TASKS

from .comparison import (
    ARCHIVE_REPORT, BASE, BUNDLE, INKLING_CONTROLS, INKLING_READOUTS, LABELS, METHODS, TABLE_METHODS,
    all_runs, inkling_control,
)


ORDER = list(ORDERS["trace"]["order1"])
MODELS = (("ouro", 4, METHODS + ("without-fisher", "final-fisher", "fisher24")), ("inkling", 3, METHODS))
PROMPTS = {"coda-prompt", "hide-prompt"}
CHOICE_TASKS = ("C-STANCE", "FOMC")
OPTIONS = {"A", "B", "C"}


def rescore_exact_match(path, task, examples, point):
    if task.casefold() not in TRACE_EXACT_MATCH_TASKS:
        raise ValueError(f"Expected a TRACE exact-match task, got {task}.")
    records = json.loads(require_digest(path, point["predictions_sha256"]).read_bytes())
    if [record["id"] for record in records] != [example["id"] for example in examples]:
        raise ValueError(f"Prediction and test IDs differ in {path}.")
    predictions = [record["prediction"] for record in records]
    strict = measured_score(task, examples, predictions)
    if any(point[field] != value for field, value in strict.items()):
        raise ValueError(f"Recomputed strict score differs in {path}.")
    normalized = [example | {"target": example["target"].strip()} for example in examples]
    score = measured_score(task, normalized, [text.strip() for text in predictions])["score"]
    counts = {"strict_correct": round(strict["score"] * len(examples)),
              "trimmed_correct": round(score * len(examples)),
              "leading_space": sum(text.startswith(" ") for text in predictions),
              "trailing_linefeed": sum(text.endswith("\n") for text in predictions)}
    if task in CHOICE_TASKS:
        if any(example["target"] not in OPTIONS for example in normalized):
            raise ValueError(f"Unexpected three-choice label in {task}.")
        counts["choices"] = {"count": len(predictions),
                             "strict": sum(text in OPTIONS for text in predictions),
                             "trimmed": sum(text.strip() in OPTIONS for text in predictions),
                             "at_limit": sum(row["finish_reason"] == "length" for row in records)}
    return point | {"score": score}, counts


def rescore_row(directory, stage, depth, row, examples, *, prompt=False):
    prediction_dir = f"stage-{stage}" if prompt else f"stage-{stage}-depth-{depth}"
    adjusted, counts = row.copy(), {}
    for task in row:
        if task.casefold() in TRACE_EXACT_MATCH_TASKS:
            path = directory / "predictions" / prediction_dir / f"{task}.json"
            adjusted[task], counts[task] = rescore_exact_match(path, task, examples[task], row[task])
    return adjusted, counts


def audited_runs(root, arms, depth, source, frozen):
    summary = root / "report" / "summary.json"
    if summary.is_file():
        document = _read_json(summary)
        benchmark = document["benchmarks"]["trace"]
        if (document["source_sha256"] != source or document["depth"] != depth
                or benchmark["order"] != ORDER or benchmark["frozen_reference"]["scores"] != frozen):
            raise ValueError(f"Incompatible complete audit in {summary}.")
        runs = all_runs(benchmark)
        if set(runs) != set(arms):
            raise ValueError(f"Unexpected audited arms in {summary}.")
        return runs, {str(summary): dataset_hash(summary)}

    runs, receipts = {}, {}
    for arm in arms:
        path = root / "verified-trajectories" / f"{arm}.json"
        if path.is_file():
            document = _read_json(path)
            if (document["source_sha256"] != source or document["depth"] != depth
                    or document["order"] != ORDER or document["frozen_scores"] != frozen):
                raise ValueError(f"Incompatible trajectory audit in {path}.")
            runs[arm] = document["run"]
            receipts[str(path)] = dataset_hash(path)
    return runs, receipts


def rescore_model(root, arms, depth, require_complete, *, inkling_controls=None):
    preparation = _read_json(root / "preparation.json")
    reference = root / "trace" / "frozen-reference.json"
    frozen = _read_json(reference)["scores"]["0"][str(depth)]
    runs, receipts = audited_runs(root, arms, depth, preparation["source_sha256"], frozen)
    if require_complete and set(runs) != set(arms):
        raise ValueError(f"Missing audited trajectories in {root}: {sorted(set(arms) - set(runs))}.")
    if not runs:
        return {"depth": depth, "runs": {}}

    directories = {arm: reference.parent / arm for arm in runs}
    if depth == 3:
        for arm in INKLING_CONTROLS:
            data = inkling_control("trace", arm, required=require_complete)
            if data is None:
                continue
            if data["frozen_scores"] != frozen or data["source_sha256"] != preparation["source_sha256"]:
                raise ValueError(f"Incompatible Inkling readout reference for {arm}.")
            runs[arm] = data["run"]
            path = INKLING_READOUTS / "trace" / f"{arm}.json"
            receipts[str(path.relative_to(BUNDLE.parents[1]))] = dataset_hash(path)
            directories[arm] = (inkling_controls / "trace" / arm if inkling_controls is not None
                                else Path(data["run"]["config"]["run_dir"]))

    manifest_digest = preparation["manifest_sha256"]
    if isinstance(manifest_digest, dict):
        manifest_digest = manifest_digest["trace"]
    configs = [run["config"].get("training", run["config"]) for run in runs.values()]
    manifest = require_digest(Path(configs[0]["manifest"]), manifest_digest)
    for config in configs:
        if (Path(config["manifest"]) != manifest or config["train_depth"] != depth or config["seed"] != 11
                or config.get("auxiliary_depth_weight", 0.) or config.get("initial_stage_checkpoint")):
            raise ValueError(f"Expected the fresh native-final TRACE recipe in {root}.")
    manifest_data = _read_json(manifest)
    examples = {}
    for task in ORDER:
        verify_split_hash(manifest, manifest_data, task, "test")
        examples[task] = load_rows(manifest, task, "test")
    identities = {task: _sample_identity(rows) for task, rows in examples.items()}
    ARCHIVE_REPORT.validate_row(frozen, identities, reference)
    frozen_adjusted, frozen_counts = rescore_row(reference.parent, 0, depth, frozen, examples)
    result = {}
    for arm, run in runs.items():
        directory = directories[arm]
        matrix = run["matrix"]
        ARCHIVE_REPORT.validate_grid(matrix, identities, directory)
        strict_scores = {stage: {str(depth): row} for stage, row in ({"0": frozen} | matrix).items()}
        strict = summarize_depth(strict_scores, ORDER, depth)
        if any(run["metrics"].get(key) != value for key, value in strict.items()):
            raise ValueError(f"Recomputed strict aggregates differ in {directory}.")
        scores, counts = {"0": {str(depth): frozen_adjusted}}, {}
        for stage, row in matrix.items():
            adjusted, counts[stage] = rescore_row(directory, stage, depth, row, examples, prompt=arm in PROMPTS)
            scores[stage] = {str(depth): adjusted}
        result[arm] = {"strict": strict, "trimmed": summarize_depth(scores, ORDER, depth),
                       "counts": counts}
    return {"depth": depth, "manifest_sha256": manifest_digest,
            "audit_receipts_sha256": receipts, "frozen_reference_sha256": dataset_hash(reference),
            "frozen_counts": frozen_counts, "runs": result}


def render(models):
    rows, learning = [], []
    choice_rows = {task: [] for task in CHOICE_TASKS}
    labels = LABELS
    model_names = {"ouro": "Ouro-1.4B", "inkling": "Inkling 2 Mini Base"}
    for model, _, _ in MODELS:
        if model not in models:
            continue
        data = models[model]
        runs = data["runs"]
        order = (*TABLE_METHODS, "without-fisher", "fisher24" if model == "ouro" else "fisher2")
        if set(runs) - set(order):
            raise ValueError(f"Unexpected {model} TRACE diagnostic outputs.")
        for arm in order:
            if arm not in runs:
                continue
            values = runs[arm]
            strict, trimmed = values["strict"], values["trimmed"]
            rows.append([model_names[model], labels[arm],
                         *(ARCHIVE_REPORT.percent(item[k], signed=k == "bwt")
                           for k in ("average", "bwt") for item in (strict, trimmed))])
            learning.append([model_names[model], labels[arm],
                             *(ARCHIVE_REPORT.percent(item[k], signed=k != "immediate")
                               for k in ("immediate", "acquisition", "forward_transfer")
                               for item in (strict, trimmed))])
            for task in CHOICE_TASKS:
                stages = [data["frozen_counts"], *(values["counts"][str(i)] for i in range(1, len(ORDER) + 1))]
                counts = [s[task]["choices"] for s in stages]
                coverage = [ARCHIVE_REPORT.percent(s["trimmed"] / s["count"]) for s in counts]
                choice_rows[task].append([model_names[model], labels[arm], *coverage])
    detail = ["## 各阶段的合法选项输出率", "",
              "去掉首尾空白后，整段输出恰好为大写 A、B 或 C 的样本占该任务全部测试样本的百分比。"
              "答错但符合格式的样本也计入。含解释、其他标点、额外选项或小写字母的回答不计入。"
              "此诊断不参与 OP 或 BWT 计算。", "",
              "第 0 列为冻结底座，第 1 至 8 列为完成对应任务后的检查点。"
              f"任务顺序为 {' → '.join(ORDER)}。", ""]
    for task, table in choice_rows.items():
        detail.extend([f"### {task}", "",
                       *_table(["底座", "方法", *map(str, range(len(ORDER) + 1))], table), ""])
    total = sum(len(arms) for _, _, arms in MODELS) + len(INKLING_CONTROLS)
    upstream = f"https://github.com/BeyonderXX/TRACE/blob/{TRACE_EVALUATION_REVISION}"
    return "\n".join(["# TRACE 的输出空白敏感性", "",
                      "仅在 C-STANCE、FOMC、NumGLUE-cm 和 NumGLUE-ds 上去掉预测与参考的首尾空白，"
                      "再使用同一个整串匹配器。每个已核验方法的阶段 0 与全部训练阶段使用同一规则。"
                      "主结果使用固定版本的严格计分。"
                      f" [TRACE 解码]({upstream}/inference/infer_single.py#L182-L195)"
                      f" · [整串匹配]({upstream}/metrics.py#L74-L86)", "",
                      f"已核验并复算 {len(rows)} / {total} 条轨迹。OP 为百分制分数，BWT 以百分点计。"
                      " [各阶段计数](trace-whitespace.json) · [Inkling 读出对照](../../inkling-fisher-ablation-seed11/report/trace-whitespace.json)", "",
                      *_table(["底座", "方法", "严格 OP", "去空白 OP", "严格 BWT", "去空白 BWT"], rows), "",
                      "## 学习前的输出格式影响净习得和前向迁移", "",
                      "净习得用即时分数减去学习前的分数。FWT 用学习前的分数减去冻结底座的分数，并排除第一项任务。"
                      "因此，即使即时与最终分数完全不变，学习前的格式差异也可能改变这两项指标。"
                      "逐阶段记录中的 `leading_space` 和 `trailing_linefeed` 分别计数以普通空格开头和以换行结尾的预测。", "",
                      *_table(["底座", "方法", "严格即时", "去空白即时", "严格净习得", "去空白净习得",
                               "严格 FWT", "去空白 FWT"], learning), "", *detail])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for model, _, _ in MODELS:
        parser.add_argument(f"--{model}", type=Path, default=BASE / BUNDLE.name / model)
    parser.add_argument("--inkling-controls", type=Path, help="Optional alternate root of the Inkling readout runs.")
    parser.add_argument("--output", type=Path, default=BUNDLE / "report")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    models = {model: rescore_model(getattr(args, model).resolve(), arms, depth, args.require_complete,
                                   inkling_controls=args.inkling_controls)
              for model, depth, arms in MODELS}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "trace-whitespace.json", {"order": ORDER, "trace_revision": TRACE_EVALUATION_REVISION,
                                                      "exact_match_tasks": sorted(TRACE_EXACT_MATCH_TASKS),
                                                      "models": models})
    (args.output / "trace-whitespace.md").write_text(render(models), encoding="utf-8")


if __name__ == "__main__":
    main()
