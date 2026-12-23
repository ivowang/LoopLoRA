"""Rescore a complete trajectory from the formal journals and prepare its manuscript table."""

import argparse
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import re
from unittest.mock import patch

from experiments.working_memory import archive as working_memory
from looplora.deferred import _read_json
from looplora.report import _table
from looplora.reproduce import write_if_unset
from looplora.run import dataset_hash
from . import comparison as compare


REPORT = compare.BUNDLE / "report"
DOCS = compare.BUNDLE.parents[1] / "docs/README.md"
PAPER = DOCS.parent.parent / "paper.md"
INK = compare.INKLING
OURO = compare.OURO
STUDIES = {"ouro-trace": ("trace", 4, OURO.OUTPUT), "inkling-trace": ("trace", 3, INK.OUTPUT),
           "inkling-crg": ("crg", 3, INK.BASE.OUTPUT)}
MODELS = {4: "Ouro-1.4B", 3: "thinkingmachines/Inkling-2-Mini-Base"}
ABLATIONS = {"ours-rank8": "Multi-depth Fisher（2,3,4）", "without-fisher": "无 Fisher",
             "final-fisher": "Final Fisher（4）", "fisher24": "Fisher(2,4)"}
LABELS = ABLATIONS | compare.LABELS
percent = compare.ARCHIVE_REPORT.percent
JOINT_LABEL = "LoRA + mixed training（离线）"


def require_ready(jobs, directory, length):
    jobs = [j for j in jobs if j.log.parent == directory]
    if (len(jobs) != length + 1 or any(INK.BASE.locked_gpus(j.lease) or not j.complete() for j in jobs)):
        raise ValueError(f"An active or incomplete trajectory cannot be reported at {directory}.")
    return next(j for j in jobs if j.name.endswith(" training"))


def verify_runtime(root, job):
    sidecar = job.config.with_name("frozen-storage.json")
    legacy = root / "two-card-trajectories.json"
    if not sidecar.exists():
        if '"inkling_storage_verified"' in job.log.read_text(encoding="utf-8"):
            raise ValueError(f"Missing the single-card training receipt for {job.name}.")
        if legacy.exists():
            saved = _read_json(legacy).get(job.name)
            if saved != {p.name: dataset_hash(p) for p in (job.config, *job.outputs)}:
                raise ValueError(f"Missing storage record or changed native trajectory for {job.name}.")
        return None
    from . import packed_queue, relative_runtime
    record = _read_json(sidecar)
    packed_queue.verify_complete(job, relative_runtime.proof_digest(record))
    return record


def verify_published_storage(name, method, record, artifacts):
    files = artifacts["files"]
    expected = {"training.json": files[f"{name}/{method}/training.json"]}
    expected.update({f"stage-{i}.pt": item["sha256"] for i, item in artifacts["checkpoints"].items()})
    config = files[f"{name}/{method}/config.json"]
    if "local_replay" in record:
        # Fresh hardware replays use their own numerical controls and training environment.
        from . import packed_queue, relative_runtime
        packed_queue.verify_metadata(record, relative_runtime.proof_digest(record), config, set(expected))
    else:
        verify_archived_worker(record, config)
    if record.get("outputs") != expected:
        raise ValueError("Training evidence does not match the scored checkpoints.")


def verify_archived_worker(record, config):
    """Match the archived receipts and source bytes without importing the GPU kernels."""
    root = compare.BUNDLE
    reference = root / "preflight/inkling-single-receipt.json"
    proof = reference
    if "relative_bias" in record:
        proof = root / "preflight/inkling-relative-receipt.json"
        bias = record["relative_bias"]
        calls = bias.get("calls", {})
        modules = {"bias_sha256": "inkling_relative_bias.py", "probe_sha256": "relative_probe.py",
                   "runtime_sha256": "relative_runtime.py"}
        if (calls.get("optimized", 0) < 48 or calls.get("fallback") != 0
                or any(bias.get(k) != dataset_hash(root / path) for k, path in modules.items())
                or _read_json(proof)["reference_sha256"] != dataset_hash(reference)):
            raise ValueError("Changed relative-bias activation record.")
    receipt = _read_json(proof)
    files = receipt["provenance"]["files"]
    if (record.get("status") != "complete" or record.get("gpu") not in INK.BASE.PHYSICAL_GPUS
            or record.get("worker_sha256") != dataset_hash(root / "packed_training.py")
            or record.get("preflight_sha256") != dataset_hash(proof) or record.get("config_sha256") != config
            or receipt.get("status") != "passed"
            or any(files.get(name) != dataset_hash(root / name)
                   for name in ("inkling_storage.py", "packed_experts.py", "storage_preflight.py"))
            or any(record.get("weights", {}).get(k) != receipt["weights"][k]
                   for k in ("state_sha256", "checked", "expanded"))):
        raise ValueError("Invalid archived single-card training receipt.")


def two_card_inventory(name):
    path = compare.BUNDLE / f"preflight/inkling-{name}-two-card.json"
    inventory = _read_json(path)
    original = {"trace": ("lora", "ours-rank8"), "crg": ("inflora", "ours-rank8", "ours-rank32")}
    if set(inventory) != {f"{name} {arm} training" for arm in original[name]}:
        raise ValueError(f"Unexpected two-card inventory for Inkling {name}.")
    return inventory


def verify_losses(steps):
    if not steps or any(not isfinite(step["loss"]) or step.get("auxiliary_loss", 0.) != 0.
                        for step in steps.values()):
        raise ValueError("Expected finite task losses and no intermediate supervision.")


def audit(study, method):
    name, depth, root = STUDIES[study]
    native = OURO if depth == 4 else INK if name == "trace" else INK.BASE
    if method not in native.ARMS:
        raise ValueError(f"Unexpected arm {method} in {study}.")
    if depth == 3:
        os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(INK.BASE.MODEL_SNAPSHOT)
    evidence = native.prepared(root)
    native.check_preflight(root, evidence)
    path = root / name / method / "config.json"
    jobs = native.planned_jobs(root)
    size = len(INK.BASE.TASKS[name])
    training = require_ready(jobs, path.parent, size)
    verify_losses(_read_json(path.with_name("training.json"))["steps"])
    extra = {}
    if depth == 4:
        inputs = OURO.reference_inputs(root, evidence)
        run = OURO.audit_run(root, method, inputs, evidence)
    else:
        if record := verify_runtime(root, training):
            extra["frozen_storage"] = record
        extra["model_revision"] = INK.BASE.MODEL_REVISION
        tokens = _read_json(root / "token-audit.json")[name]
        if name == "trace":
            INK.verify_training(root, method, evidence)
            setting = INK.recipe(root, method)
            inputs = INK.frozen_inputs(root, evidence, tokens)
        else:
            extra["preflight_sha256"] = dataset_hash(root / "preflight/receipt.json")
            extra["preparation_sha256"] = dataset_hash(root / "preparation.json")
            setting = INK.BASE.recipe(root, name, method)
            inputs = INK.REPORT.benchmark_inputs(root, name, evidence, tokens)
        if method in INK.BASE.PROMPT_ARMS:
            INK.finalize_prompt(INK.load_prompt_config(path), path)
        else:
            INK.finalize(setting)
        report_study = INK.REPORT_STUDY if name == "trace" else INK.BASE
        with patch.object(INK.REPORT, "STUDY", report_study):
            run = INK.REPORT.audit_run(root, name, method, inputs, evidence)
    require_ready(jobs, path.parent, size)
    data = {"model": MODELS[depth], "benchmark": name, "depth": depth, "seed": 11,
            "auxiliary_depth_weight": 0., "source_sha256": evidence["source_sha256"],
            "order": inputs["order"], "samples": inputs["samples"],
            "frozen_scores": inputs["frozen_reference"]["scores"], "run": run, **extra}
    # Round-trip tuple-valued dataclass fields before the portable audit.
    data = json.loads(json.dumps(data, allow_nan=False))
    verify(study, method, data)
    return data


def verify(study, method, data):
    name, depth, _ = STUDIES[study]
    reference = INK.BASE.archive()[name]
    if (method not in (OURO.ARMS if depth == 4 else INK.ARMS) or data["model"] != MODELS[depth]
            or data.get("source_sha256") != compare.evaluation_inputs(name, depth)["evaluator"]["source_sha256"]
            or (depth == 3 and data.get("model_revision") != INK.BASE.MODEL_REVISION)
            or (data["benchmark"], data["depth"], data["seed"], data["auxiliary_depth_weight"]) != (name, depth, 11, 0.)
            or data["order"] != reference["order"] or data["samples"] != reference["samples"]):
        raise ValueError(f"Study identity or samples changed for {study}/{method}.")
    if depth == 3:
        inventory = two_card_inventory(name)
        artifacts = data["run"]["artifacts"]
        native = inventory.get(f"{name} {method} training")
        if "frozen_storage" in data:
            if native is not None:
                raise ValueError("Single-card receipt inconsistent with the archived execution plan.")
            verify_published_storage(name, method, data["frozen_storage"], artifacts)
        else:
            files = {p: artifacts["files"].get(f"{name}/{method}/{p}") for p in ("training.json", "config.json")}
            files.update({f"stage-{i}.pt": h["sha256"] for i, h in artifacts["checkpoints"].items()})
            if native != files:
                raise ValueError(f"Missing one-GPU evidence or changed two-GPU files for {study}/{method}.")
    elif "frozen_storage" in data:
        raise ValueError("Unexpected Inkling training receipt for another backbone.")
    return compare.audit_trajectory(name, depth, method, data["run"], data["frozen_scores"], f"{study}/{method}")


def prompt_routes(order, matrix):
    rows = []
    for stage in range(1, len(order) + 1):
        correct, total, macro = 0, 0, 0.
        for index, task in enumerate(order):
            cell = matrix[str(stage)][task]
            counts = cell.get("route_counts", [])
            if (len(counts) != stage or any(type(v) is not int or v < 0 for v in counts)
                    or sum(counts) != cell["count"] or not cell["count"]):
                raise ValueError(f"Invalid prompt assignments for {task} at stage {stage}.")
            if index < stage:
                correct += counts[index]
                total += cell["count"]
                macro += counts[index] / cell["count"]
        rows.append([str(stage), f"{correct:,} / {total:,}", percent(correct / total), percent(macro / stage)])
    return rows


def render(study, method, data):
    metrics = verify(study, method, data)
    name, depth = data["benchmark"], data["depth"]
    order, run, label = data["order"], data["run"], LABELS[method]
    backbone = "Ouro" if depth == 4 else "Inkling"
    task = "TRACE 官方顺序 1" if name == "trace" else "CRG Algorithmic"
    title = "最终 OP" if name == "trace" else "最终 pass@1"
    version = "0.18.0" if depth == 4 else "0.35.0"
    updates = sum(step["updates"] for step in run["training"].values())
    tokens = sum(step["tokens"] for step in run["training"].values())
    samples = sum(data["samples"][t]["count"] for t in order)
    scores = [compare.display_score(metrics[k], name, signed=i > 1)
              for i, k in enumerate(("average", "immediate", "acquisition", "bwt", "forward_transfer"))]
    matrix = {"0": data["frozen_scores"]} | run["matrix"]
    rows = [[f"{i} · {task_name}", *[percent(matrix[str(i)][t]["score"]) for t in order]]
            for i, task_name in enumerate(["Frozen", *order])]
    change = []
    for i, t in enumerate(order, 1):
        frozen = matrix["0"][t]["score"]
        prior, immediate, final = (matrix[str(s)][t]["score"] for s in (i-1, i, len(order)))
        change.append([t, percent(frozen), percent(prior), percent(immediate), percent(final),
                       percent(immediate - prior, signed=True), percent(final - immediate, signed=True)])
    extra = []
    update_label, calibration = "更新", ""
    if method == "hide-prompt":
        update_label = "主监督更新"
        calibration = "[路由器和词表残差的校准更新另计](../../README.md#hide-prompt-校准更新)。"
        extra = ["## 已学任务的提示选择", "",
                 "先用冻结底座的查询特征预测任务，生成时使用预测任务对应的提示。这里事后核对路由选择与真实任务是否一致。"
                 "尚未学习的任务没有对应提示，因此只计入上方完整评测矩阵。两列百分数分别按样本和任务等权计算。", "",
                 *_table(["阶段", "选中对应提示的样本", "样本准确率", "任务宏平均准确率"],
                         prompt_routes(order, run["matrix"])), ""]
    return "\n".join([
        f"# {backbone} {name.upper()} 的 {label}", "",
        f"{task}，种子 11。任务交叉熵仅取原生第 {depth} 轮，共 {updates:,} 次{update_label}和 {tokens:,} 个监督 token。{calibration}"
        f"vLLM {version} 在每个阶段对全部 {samples:,} 条测试输入解码，共复核 {len(order)*samples:,} 条阶段预测。"
        f" [配方与预检](../../README.md) · [精确分数和产物摘要]({method}.json)", "",
        *_table(["方法", title, "即时分数", "净习得", "BWT", "FWT"], [[label, *scores]]), "",
        "## 逐阶段矩阵", "", *_table(["阶段 · 当前任务", *order], rows), "",
        "## 各任务习得与保留", "",
        "习得量为训练该任务前后的分数之差。后续变化为最终分数减去即时分数。两列均用百分点表示。"
        "最后一个任务没有后续训练，计算 BWT 时将其排除。", "",
        *_table(["任务", "冻结", "学习前", "即时", "最终", "习得量", "后续变化"], change), "", *extra])


def publish(study, method, data, output=REPORT):
    text = render(study, method, data)
    path = output / study / f"{method}.json"
    page = path.with_suffix(".md")
    if page.exists() and not path.exists():
        raise ValueError(f"Unpaired manuscript page {page}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(path, data)
    if not page.exists():
        page.write_text(text, encoding="utf-8")


def published(key, arm):
    if arm in working_memory.LABELS:
        return working_memory.published(key, arm)
    study = key.replace("_", "-")
    if arm == "lora-mixed":
        offline = import_module("experiments.mixed-lora-seed11.report")
        model, bench = study.split("-")
        files = (offline.REPORT / f"{study}.json", offline.REPORT / f"{study}.md", offline.LOGS / f"{study}.csv")
        if not any(p.is_file() for p in files):
            return None, None
        return offline.published(model, bench), f"../experiments/mixed-lora-seed11/report/{study}.md"
    if study.startswith("inkling-") and arm in compare.INKLING_CONTROLS:
        name = study.split("-")[1]
        page = compare.INKLING_READOUTS / name / f"{arm}.md"
        if page.is_file() != page.with_suffix(".json").is_file():
            raise ValueError(f"Missing manuscript page or data for {study}/{arm}.")
        if not page.is_file():
            return None, None
        data = compare.inkling_control(name, arm)
        return data["run"]["metrics"], f"../{page.relative_to(compare.BUNDLE.parents[1])}"
    if study == "ouro-crg":
        reference = INK.BASE.archive()["crg"]
        main = arm in reference["methods"]
        file = "crg-matrices" if main else "crg-ablations"
        section = {"ours-rank8": "multi-depth-fisher-rank-8", "ours-rank32": "multi-depth-fisher-rank-32", "without-fisher": "no-fisher",
                   "final-fisher": "final-fisher", "fisher24": "fisher-24"}.get(arm, arm)
        address = f"../experiments/trace-crg-shared-fisher-seed11/report/{file}.md#{section}"
        run = compare.all_runs(reference)[arm]
        metrics = compare.audit_trajectory("crg", 4, arm, run, reference["frozen_reference"]["scores"], address)
    else:
        path = REPORT / study / f"{arm}.json"
        if path.exists() != path.with_suffix(".md").exists():
            raise ValueError(f"Missing manuscript page or data for {study}/{arm}.")
        if not path.exists():
            return None, None
        metrics = verify(study, arm, _read_json(path))
        address = f"../experiments/{compare.BUNDLE.name}/report/{study}/{arm}.md"
    return metrics, address


def link(key, name, arm):
    metrics, address = published(key, arm)
    return f"[{compare.display_score(metrics['average'], name)}]({address})" if metrics else "—"


def main_labels():
    archive = {arm: LABELS[arm].replace("（", "，").replace("）", "") for arm in compare.TABLE_METHODS}
    return archive | working_memory.LABELS


def paper_text(text):
    """Refresh only the marked tables. Missing trajectories have no provisional scores."""
    def replace_table(key, headings, rows):
        nonlocal text
        marker = f"<!-- results {key} -->"
        before, found, after = text.partition(marker)
        if not found or marker in after:
            raise ValueError(f"Missing or duplicate results marker for {key}.")
        # A deleted row may leave a blank line. Only bridge that gap for
        # known result labels, so a separate Markdown table stays untouched.
        labels = "|".join(re.escape(row[0]) for row in rows)
        block = re.match(rf"\n\n((?:\| [^\n]* \|\n(?:\n(?=\| (?:{labels}) \|))?)+)(?=\n|\Z)", after)
        if not block or block[1].splitlines()[0] != "| " + " | ".join(headings) + " |":
            raise ValueError(f"Expected a results table directly below {marker}.")
        lines = [headings, ["---", *(["---:"] * (len(headings) - 1))], *rows]
        table = "".join("| " + " | ".join(row) + " |\n" for row in lines)
        text = before + marker + "\n\n" + table + after[block.end():]

    def values(column, arm, fields):
        key, name, _, _ = column
        metrics, _ = published(key, arm)
        if metrics is None:
            return ["—"] * len(fields)
        return [compare.display_score(metrics[k], name, signed=k not in ("average", "immediate"))
                for k in fields]

    overview = [[label, *(values(column, arm, ("average",))[0] for column in compare.COLUMNS)]
                for arm, label in main_labels().items()]
    mixed = {column[0]: values(column, "lora-mixed", ("average",))[0] for column in compare.COLUMNS}
    overview.append([JOINT_LABEL, *mixed.values()])
    replace_table("overview", ["方法", *(title.rsplit(" ", 1)[0] for _, _, _, title in compare.COLUMNS)], overview)
    for column in compare.COLUMNS:
        key, name, _, _ = column
        score = "最终 OP" if name == "trace" else "最终 pass@1"
        fields = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
        rows = [[label, *values(column, arm, fields)] for arm, label in main_labels().items()]
        if mixed[key] != "—":
            rows.append([JOINT_LABEL, mixed[key], "—", "—", "—", "—"])
        replace_table(key.replace("_", "-"), ["方法", score, "即时", "净习得", "BWT", "FWT"], rows)
    rows = [[label, *(s for column in compare.COLUMNS[:2] for s in values(column, arm, ("average", "bwt")))]
            for arm, label in ABLATIONS.items()]
    replace_table("ouro-ablations", ["秩 8 的标定读出", "TRACE 最终 OP", "TRACE BWT", "CRG 最终 pass@1", "CRG BWT"], rows)
    return text


def index_text(text):
    """Refresh the CL, joint and ablation tables while keeping their denominators separate."""
    def replace_rows(section, labels, columns):
        nonlocal text
        heading, start, _ = text.partition(f"## {section}\n")
        if not start:
            raise ValueError(f"Missing index section {section}.")
        offset = len(heading) + len(start)
        table = re.search(r"^\| 方法 \|.*\n\| ---.*\n((?:\| .*\n)+)", text[offset:], re.M)
        if not table:
            raise ValueError(f"Missing table for {section}.")
        rows = ["| " + " | ".join([label] + [link(k, n, arm) for k, n, _, _ in columns]) + " |\n"
                for arm, label in labels.items()]
        text = text[:offset+table.start(1)] + "".join(rows) + text[offset+table.end(1):]
        return sum(row.count("](") for row in rows)

    count = replace_rows("主结果与阶段矩阵", main_labels(), compare.COLUMNS)
    replace_rows("离线混合训练", {"lora-mixed": JOINT_LABEL}, compare.COLUMNS)
    replace_rows("Ouro 秩 8 消融", ABLATIONS, compare.COLUMNS[:2])
    expected = len(main_labels()) * len(compare.COLUMNS)
    text, changed = re.subn("已核验 [0-9]+ / [0-9]+ 张主结果矩阵",
                            f"已核验 {count} / {expected} 张主结果矩阵", text)
    if changed != 1:
        raise ValueError("Missing or duplicated manuscript matrix count.")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("method", choices=OURO.ARMS)
    parser.add_argument("--publish", action="store_true", help="Publish the matrix and refresh docs and paper tables.")
    args = parser.parse_args()
    data = audit(args.study, args.method)
    name, depth, root = STUDIES[args.study]
    prefix = "crg-" if name == "crg" else ""
    receipt = root / "verified-trajectories" / f"{prefix}{args.method}.json"
    receipt.parent.mkdir(exist_ok=True)
    write_if_unset(receipt, data)
    if args.publish:
        publish(args.study, args.method, data)
        index = index_text(DOCS.read_text(encoding="utf-8"))
        paper = paper_text(PAPER.read_text(encoding="utf-8"))
        DOCS.write_text(index, encoding="utf-8")
        PAPER.write_text(paper, encoding="utf-8")
    print(render(args.study, args.method, data))


if __name__ == "__main__":
    main()
