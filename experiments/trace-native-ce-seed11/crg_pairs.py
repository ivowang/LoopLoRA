"""Count paired changes in correctness on the fixed CRG test examples."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

from looplora.crg_scoring import score_crg_example
from looplora.deferred import _read_json, _sample_identity
from looplora.report import _table
from looplora.reproduce import require_digest
from looplora.run import load_rows, measured_score, write_json
from . import trajectory
from .comparison import (
    INKLING, INKLING_CONTROLS, METHODS, TABLE_METHODS, all_runs, display_score, inkling_control, json_digest,
)


def counts(first, second):
    keys = ("neither", "second_only", "first_only", "both")
    total = Counter(keys[2 * x + y] for x, y in zip(first, second, strict=True))
    return {key: total[key] for key in keys}


def change(pair):
    return (pair["second_only"] - pair["first_only"]) / sum(pair.values())


def rescore(path, rows, point):
    records = json.loads(require_digest(path, point["predictions_sha256"]).read_bytes())
    if ([r["id"] for r in records] != [r["id"] for r in rows]
            or len({r["id"] for r in records}) != len(rows)):
        raise ValueError(f"Missing, duplicated or reordered examples in {path}.")
    predictions = [r["prediction"] for r in records]
    outcomes = [score_crg_example(path.stem, p, r) for p, r in zip(predictions, rows, strict=True)]
    if any(r["correct"] is not right or r["format_valid"] is not valid
           for (valid, right), r in zip(outcomes, records, strict=True)):
        raise ValueError(f"Archived outcomes differ from the verifier at {path}.")
    result = measured_score(path.stem, rows, predictions, outcomes=outcomes)
    if any(point[k] != v for k, v in result.items()):
        raise ValueError(f"Counts or identities disagree with the matrix at {path}.")
    return [right for _, right in outcomes]


def totals(by_task):
    return {key: sum(pair[key] for pair in by_task.values()) for key in next(iter(by_task.values()))}


def study(model, runs, reference):
    order = reference["order"]
    if len(order) != 10 or len(set(order)) != 10:
        raise ValueError("Expected the ten CRG tasks.")
    manifest = INKLING.BASE.MANIFESTS["crg"]
    require_digest(manifest, reference["frozen_reference"]["evaluation"]["manifest_sha256"])
    tests = {}
    for task in order:
        sample = reference["samples"][task]
        require_digest(manifest.parent / task / "test.jsonl", sample["test_sha256"])
        tests[task] = load_rows(manifest, task, "test")
        if _sample_identity(tests[task]) != (400, sample["ids_sha256"]):
            raise ValueError(f"Unmatched CRG test set for {task}.")
    results, final = {}, {}
    for arm, run in runs.items():
        cfg = run["config"]
        train = cfg.get("training", cfg)
        suffix = "" if "training" in cfg else f"-depth-{train['train_depth']}"
        root = Path(train["run_dir"]) / "predictions"
        if Path(train["manifest"]) != manifest or train["train_depth"] != {"ouro": 4, "inkling": 3}[model]:
            raise ValueError(f"Unexpected native CRG configuration for {arm}.")

        def outcome(i, task):
            path = root / f"stage-{i}{suffix}" / f"{task}.json"
            return rescore(path, tests[task], run["matrix"][str(i)][task])

        final[arm] = {t: outcome(10, t) for t in order}
        old = {t: counts(outcome(i, t), final[arm][t]) for i, t in enumerate(order[:-1], 1)}
        if not isclose(change(totals(old)), run["metrics"]["bwt"], abs_tol=1e-12):
            raise ValueError(f"Paired changes disagree with BWT for {arm}.")
        results[arm] = {"matrix_sha256": json_digest(run["matrix"]), "old_tasks": old}
    for arm in runs:
        compared = {t: counts(final["inflora"][t], final[arm][t]) for t in order}
        delta = runs[arm]["metrics"]["average"] - runs["inflora"]["metrics"]["average"]
        if not isclose(change(totals(compared)), delta, abs_tol=1e-12):
            raise ValueError(f"Paired changes disagree with the final score for {arm}.")
        results[arm]["vs_inflora"] = compared
    return results


def render(models):
    rows, comparisons = [], []
    for model in ("ouro", "inkling"):
        data = models[model]
        for arm in (*TABLE_METHODS, "without-fisher", "fisher24", "fisher2"):
            if arm not in data:
                continue
            name = ["Ouro" if model == "ouro" else "Inkling", trajectory.LABELS[arm]]
            for key, output in (("old_tasks", rows), ("vs_inflora", comparisons)):
                if key == "vs_inflora" and arm == "inflora":
                    continue
                pair = totals(data[arm][key])
                output.append([*name, *[str(pair[k]) for k in ("both", "first_only", "second_only", "neither")],
                               display_score(change(pair), "crg", signed=True)])
    return "\n".join([
        "# CRG 逐题比较", "",
        "只纳入完成全量核验的轨迹。对每个模型、方法和任务按测试 ID 配对，从生成文本复算格式与正确性。"
        "下表统计固定测试集上的答题变化，使用种子 11。"
        " [逐任务计数](crg-pairs.json) · [复算代码](../crg_pairs.py) · [完整矩阵](../../../docs/README.md)", "",
        "## 最后阶段与 InfLoRA 的对照", "",
        "每行比较同一底座下的 4,000 道题。仅该方法答对的题数减去仅 InfLoRA 答对的题数，再除以 40，"
        "得到最终 pass@1 的差值，单位为百分点。", "",
        *_table(["底座", "方法", "均对", "仅 InfLoRA 对", "仅该方法对", "均错", "最终分差"], comparisons), "",
        "## 旧任务从即时到最后阶段的变化", "",
        "前九个任务各有 400 道题。对同一方法比较学完每个任务时和第十阶段的答题情况。"
        "BWT 等于错转对与对转错的题数之差除以 36，单位为百分点。两个时点都正确的题在中间阶段也可能答错。", "",
        *_table(["底座", "方法", "均对", "对转错", "错转对", "均错", "BWT"], rows), ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    ref = INKLING.BASE.archive()["crg"]
    ouro = all_runs(ref)
    inkling = {}
    for arm in METHODS:
        path = trajectory.REPORT / "inkling-crg" / f"{arm}.json"
        if path.is_file():
            data = _read_json(path)
            trajectory.verify("inkling-crg", arm, data)
            inkling[arm] = data["run"]
    if args.require_complete and set(inkling) != set(METHODS):
        raise ValueError("Missing verified Inkling CRG matrices.")
    for arm in INKLING_CONTROLS:
        extra = inkling_control("crg", arm, required=args.require_complete)
        if extra is not None:
            inkling[arm] = extra["run"]
    models = {"ouro": study("ouro", ouro, ref), "inkling": study("inkling", inkling, ref)}
    write_json(trajectory.REPORT / "crg-pairs.json", models)
    (trajectory.REPORT / "crg-pairs.md").write_text(render(models), encoding="utf-8")


if __name__ == "__main__":
    main()
