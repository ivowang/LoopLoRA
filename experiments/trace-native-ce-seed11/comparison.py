"""Consolidate the four audited native-final comparisons for the manuscript."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.metrics import summarize_depth
from looplora.report import _table
from looplora.reproduce import require_digest, saved_settings
from looplora.run import Config, dataset_hash, signature_for_evaluation, write_json


ARCHIVE_REPORT = import_module("experiments.trace-crg-seven-methods-seed11.report")
INKLING = import_module(f"{__package__}.inkling")
OURO = import_module(f"{__package__}.ouro")
BASE = Path("/data0/ziyi/looplora")
BUNDLE = Path(__file__).resolve().parent
# Preserve the arm keys and original run partitions in the signed-off source files.
STANDARD = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt")
MULTI_DEPTH = ("ours-rank8", "ours-rank32")
METHODS = (*STANDARD, *MULTI_DEPTH)
TABLE_METHODS = (*STANDARD, "final-fisher", *MULTI_DEPTH)
INKLING_READOUTS = BUNDLE.parent / "inkling-fisher-ablation-seed11/report"
INKLING_CONTROLS = ("without-fisher", "final-fisher", "fisher2")
LABELS = {arm: ARCHIVE_REPORT.LABELS[arm] for arm in STANDARD} | {
    "without-fisher": "无 Fisher", "fisher24": "Fisher(2,4)", "fisher2": "Fisher(2)",
    "final-fisher": "Final Fisher（秩 8）",
    "ours-rank8": "Multi-depth Fisher（秩 8）",
    "ours-rank32": "Multi-depth Fisher（秩 32）",
}
COLUMNS = (
    ("ouro_trace", "trace", 4, "Ouro TRACE OP"),
    ("ouro_crg", "crg", 4, "Ouro CRG pass@1"),
    ("inkling_trace", "trace", 3, "Inkling TRACE OP"),
    ("inkling_crg", "crg", 3, "Inkling CRG pass@1"),
)


def all_runs(benchmark):
    main = benchmark["methods"]
    controls = benchmark.get("ablations", {})
    if any(main[k] != controls[k] for k in main.keys() & controls.keys()):
        raise ValueError("A method differs between the main and ablation tables.")
    return main | controls


def expected_recipe(name, depth, method, root):
    if depth == OURO.DEPTH:
        if name == "crg":
            return all_runs(INKLING.BASE.archive()[name])[method]["config"]
        return OURO.payload(OURO.recipe(root, method))
    if depth != INKLING.BASE.DEPTH:
        raise ValueError(f"Unknown backbone depth {depth}.")
    if method in INKLING_CONTROLS:
        # Controls retained the native rank-8 frozen reference in its original directory.
        original = INKLING.OUTPUT if name == "trace" else INKLING.BASE.OUTPUT
        config = expected_recipe(name, depth, "ours-rank8", original)
        config["run_dir"] = str(root / name / method)
        if method == "without-fisher":
            config["strength"] = 0.0
        else:
            config["shared_fisher_readouts"] = [depth if method == "final-fisher" else 2] * 6
        return config
    setting = INKLING.recipe(root, method) if name == "trace" else INKLING.BASE.recipe(root, name, method)
    return json.loads(json.dumps(INKLING.BASE.settings_payload(setting)))


def portable_recipe(recipe):
    # A second checkout can have a different home directory. Split hashes and
    # the evaluation manifest digest are checked against the pinned inputs.
    if "training" in recipe:
        return recipe | {"training": portable_recipe(recipe["training"])}
    return recipe | {"manifest": Path(*Path(recipe["manifest"]).parts[-2:]).as_posix()}


def json_digest(payload):
    """Match the exact on-disk encoding of looplora.run.write_json."""
    content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return sha256(content.encode()).hexdigest()


def evaluation_inputs(name, depth):
    model = "ouro" if depth == OURO.DEPTH else "inkling"
    return _read_json(BUNDLE / "preflight/evaluation-inputs.json")[f"{model}-{name}"]


def check_journals(name, depth, method, run, frozen, location):
    inputs = evaluation_inputs(name, depth)
    evaluator = inputs["evaluator"]
    manifest = INKLING.BASE.archive()[name]["frozen_reference"]["evaluation"]["manifest_sha256"]
    config = run["config"]
    train = Config(**config.get("training", config))
    signature = signature_for_evaluation(train, manifest)
    # Every arm uses the same initial scores. The frozen generator's
    # request batching is defined by the unadapted LoRA evaluation recipe.
    baseline = Config(**expected_recipe(name, depth, "lora", Path(train.run_dir).parent.parent))
    frozen_meta = {"evaluation": signature_for_evaluation(baseline, manifest), "evaluator": evaluator}
    payload = {"meta": frozen_meta, "scores": {"0": {str(depth): frozen}}}
    if json_digest(payload) != inputs["frozen_sha256"]:
        raise ValueError(f"The native frozen reference changed in {location}.")
    files = run["artifacts"]["files"]
    prefix = f"{name}/{method}/"
    required = {prefix + key for key in ("config.json", "training.json", "results.json", "train.log")}
    if depth == OURO.DEPTH:
        required.add(prefix + "started.json")
    for stage, row in run["matrix"].items():
        checkpoint = run["artifacts"]["checkpoints"][stage]["sha256"]
        header = {"stage": int(stage), "depth": depth, "checkpoint_sha256": checkpoint}
        if "training" in config:
            file = f"{prefix}evaluation/stage-{stage}.json"
            engine = evaluator | {"input_mode": "soft_prompt_embeddings",
                                  "max_model_len": train.max_length + config["length"]}
            journal = header | {"query_cache_sha256": inputs["queries_sha256"], "config_sha256": json_digest(config),
                                "source_sha256": evaluator["source_sha256"], "manifest_sha256": manifest,
                                "evaluator": engine, "scores": row}
        else:
            file = f"{prefix}evaluation-{stage}-depth-{depth}.json"
            meta = header | {"config": saved_settings(train), "evaluation": signature, "evaluator": evaluator}
            journal = {"_meta": meta, str(depth): row}
        if files.get(file) != json_digest(journal):
            raise ValueError(f"Stage {stage} differs from its recorded evaluation journal in {location}.")
        required.add(file)
    if set(files) != required or not all(map(ARCHIVE_REPORT.is_digest, files.values())):
        raise ValueError(f"Missing or unexpected evidence files in {location}.")


def check_artifacts(name, depth, method, run, frozen, location):
    if name == "crg" and depth == OURO.DEPTH:
        # The archived CRG methods use several earlier artifact layouts.
        if run != all_runs(INKLING.BASE.archive()[name])[method]:
            raise ValueError(f"Expected the verified Ouro CRG archive in {location}.")
        return
    artifacts = run.get("artifacts", {})
    if artifacts.get("files", {}).get(f"{name}/{method}/config.json") != json_digest(run["config"]):
        raise ValueError(f"Missing or inconsistent training config digest in {location}.")
    checkpoints = artifacts.get("checkpoints", {})
    if (checkpoints.keys() != run["matrix"].keys()
            or any(not ARCHIVE_REPORT.is_digest(item.get("sha256")) for item in checkpoints.values())):
        raise ValueError(f"Missing checkpoint digests in {location}.")
    prefix = f"{name}/{method}/" if depth == INKLING.BASE.DEPTH else ""
    suffix = "" if method in ARCHIVE_REPORT.PROMPT_METHODS else f"-depth-{depth}"
    expected = {f"{prefix}predictions/stage-{stage}{suffix}/{task}.json": point.get("predictions_sha256")
                for stage, row in run["matrix"].items() for task, point in row.items()}
    if (not all(map(ARCHIVE_REPORT.is_digest, expected.values()))
            or artifacts.get("rescored_predictions") != expected):
        raise ValueError(f"Missing or inconsistent prediction digests in {location}.")
    check_journals(name, depth, method, run, frozen, location)


def audit_trajectory(name, depth, method, run, frozen, location):
    reference = INKLING.BASE.archive()[name]
    order = reference["order"]
    config = run["config"].get("training", run["config"])
    root = Path(config["run_dir"]).parent.parent
    if (config.get("auxiliary_depth_weight", 0.) != 0 or config["train_depth"] != depth
            or config["seed"] != 11 or config.get("initial_stage_checkpoint")
            or portable_recipe(run["config"]) != portable_recipe(expected_recipe(name, depth, method, root))):
        raise ValueError(f"{method} in {location} is incompatible with the native-final supervision recipe.")
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in reference["samples"].items()}
    ARCHIVE_REPORT.validate_row(frozen, identities, location)
    matrix = run["matrix"]
    ARCHIVE_REPORT.validate_grid(matrix, identities, location)
    if run["training"].keys() != matrix.keys():
        raise ValueError(f"Missing training stages in {location}.")
    if depth == INKLING.BASE.DEPTH:
        directory = INKLING.BASE.BUNDLE / "report"
        digest = _read_json(directory / "preparation.json")["token_audit_sha256"]
        tokens = _read_json(require_digest(directory / "token-audit.json", digest))[name]
    train = Config(**config)
    epochs = train.epochs
    for index, task in enumerate(order, 1):
        stage = str(index)
        step = run["training"][stage]
        prior = reference["methods"]["ours-rank8"]["training"][stage]
        fields = ("train_examples", "example_exposures", "updates")
        per_epoch = (prior["tokens"] // epochs if depth == OURO.DEPTH
                     else tokens[task]["train"]["target_tokens"])
        if (step["task"] != task or step.get("auxiliary_loss", 0.) != 0
                or any(step[field] != prior[field] for field in fields)
                or type(step["tokens"]) is not int or step["tokens"] != per_epoch * epochs
                or step.get("target_tokens_by_epoch", [per_epoch] * epochs) != [per_epoch] * epochs):
            raise ValueError(f"Incorrect training exposure for {task} in {location}.")
        if train.method == "shared_fisher_lora":
            expected = (prior["calibration"]["tokens"] if depth == OURO.DEPTH
                        else tokens[task]["calibration"]["target_tokens"])
            if train.strength and "calibration" not in step:
                raise ValueError(f"Missing Fisher calibration for {task} in {location}.")
            OURO.SHARED.check_calibration(step, train, location, expected_tokens=expected)
            penalty = step.get("mean_weighted_regularizer", float("nan"))
            if not isfinite(penalty) or (penalty <= 0 if index > 1 and train.strength else penalty != 0):
                raise ValueError(f"Invalid shared Fisher penalty for {task} in {location}.")
    cube = {stage: {str(depth): row} for stage, row in ({"0": frozen} | matrix).items()}
    calculated = summarize_depth(cube, order, depth)
    if any(run["metrics"].get(key) != value for key, value in calculated.items()):
        raise ValueError(f"Stored metrics disagree with the matrix and frozen reference in {location}.")
    check_artifacts(name, depth, method, run, frozen, location)
    return calculated


def display_score(value, name, *, signed=False):
    if name == "trace":
        return ARCHIVE_REPORT.percent(value, signed=signed)
    # Each additional correct CRG answer changes the percentage by 0.025.
    rounded = Decimal(f"{100 * value:.12f}").quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
    return f"{rounded:+.3f}" if signed else f"{rounded:.3f}"


def check_matched_runs(benchmark):
    ARCHIVE_REPORT.assert_matched_budgets(all_runs(benchmark))
    if controls := benchmark.get("ablations"):
        # Compare the LoRA tensors, since separately decoded predictions can differ.
        digests = {run["artifacts"].get("stage1_factors_sha256") for run in controls.values()}
        if len(digests) != 1 or not ARCHIVE_REPORT.is_digest(next(iter(digests))):
            raise ValueError("Rank-8 ablations must start with the same first-stage LoRA factors.")


def audited_benchmark(path, name, depth):
    document = _read_json(path)
    benchmark = document["benchmarks"][name]
    reference = INKLING.BASE.archive()[name]
    controls = set(OURO.FISHER_REPORT.ABLATIONS) if depth == OURO.DEPTH else set()
    if (benchmark["order"] != reference["order"] or benchmark["samples"] != reference["samples"]
            or set(benchmark["methods"]) != set(METHODS)
            or set(benchmark.get("ablations", {})) != controls):
        raise ValueError(f"Incomplete or mismatched comparison in {path}.")
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in benchmark["samples"].items()}
    frozen = benchmark["frozen_reference"]
    runs = all_runs(benchmark)
    for method, run in runs.items():
        audit_trajectory(name, depth, method, run, frozen["scores"], f"{path} {method}")
    manifest = reference["frozen_reference"]["evaluation"]["manifest_sha256"]
    lora = Config(**benchmark["methods"]["lora"]["config"])
    if (frozen["evaluation"] != signature_for_evaluation(lora, manifest)
            or benchmark.get("manifest_sha256", manifest) != manifest):
        raise ValueError(f"Unexpected frozen protocol in {path}.")
    if name == "crg" and depth == OURO.DEPTH:
        if frozen != reference["frozen_reference"] or dataset_hash(path) != OURO.ARCHIVE_SHA256:
            raise ValueError(f"Unexpected archived frozen reference in {path}.")
    else:
        inputs = evaluation_inputs(name, depth)
        meta = {key: frozen[key] for key in ("evaluation", "evaluator")}
        payload = {"meta": meta, "scores": {"0": {str(depth): frozen["scores"]}}}
        if (json_digest(payload) != frozen["sha256"] or frozen["sha256"] != inputs["frozen_sha256"]
                or benchmark.get("query_cache", {}).get("sha256") != inputs["queries_sha256"]
                or frozen["evaluator"]["source_sha256"] != document["source_sha256"]
                or frozen["evaluator"]["backend"] != "vllm"):
            raise ValueError(f"Frozen reference or evaluator mismatch in {path}.")
    check_matched_runs(benchmark)
    return benchmark, identities


def training_resources(run):
    """Summarize stage counters. The saved adapter bank already includes its Fisher state."""
    records = run["training"]
    if not records or set(records) != {str(i) for i in range(1, len(records) + 1)}:
        raise ValueError("Training resource records must cover consecutive stages.")
    fields = ("trainable_parameters", "adapter_state_tensor_bytes", "updates", "tokens")
    for stage, row in records.items():
        for field in fields:
            if type(row.get(field)) is not int or row[field] <= 0:
                raise ValueError(f"Invalid training resource {field} at stage {stage}.")
    return {
        "peak_trainable_parameters": max(row["trainable_parameters"] for row in records.values()),
        "final_state_bytes": records[str(len(records))]["adapter_state_tensor_bytes"],
        "updates": sum(row["updates"] for row in records.values()),
        "supervised_tokens": sum(row["tokens"] for row in records.values()),
    }


def coverage(runs):
    """Count scored checkpoints only, excluding the shared frozen reference."""
    matrices = [run["matrix"] for run in runs]
    rows = [row for matrix in matrices for row in matrix.values()]
    return {"matrices": len(matrices), "stages": len(rows), "cells": sum(map(len, rows)),
            "predictions": sum(cell["count"] for row in rows for cell in row.values())}


def inkling_control(name, arm, *, required=True):
    """Audit the separately published rank-8 runs without loading GPU training modules."""
    if name not in ("trace", "crg") or arm not in INKLING_CONTROLS:
        raise ValueError(f"Unknown Inkling readout control {name}/{arm}.")
    proof = _read_json(BUNDLE / "preflight/inkling-readouts.json")
    relative = f"{name}/{arm}.json"
    path = INKLING_READOUTS / relative
    if not path.exists() and not required:
        return None
    require_digest(path, proof[relative])
    data = _read_json(path)
    original = _read_json(BUNDLE / f"report/inkling-{name}/ours-rank8.json")
    for field in ("benchmark", "depth", "order", "samples", "frozen_scores", "model", "model_revision",
                  "seed", "auxiliary_depth_weight", "source_sha256"):
        if data[field] != original[field]:
            raise ValueError(f"Changed Inkling {field} in {relative}.")
    audit_trajectory(name, INKLING.BASE.DEPTH, arm, data["run"], data["frozen_scores"], path)
    return data


def publication_runs(benchmark, name, depth):
    """Match the two source layouts before assigning each run to one coverage count."""
    runs = all_runs(benchmark)
    if depth == INKLING.BASE.DEPTH:
        original = _read_json(BUNDLE / f"report/inkling-{name}/ours-rank8.json")
        if runs["ours-rank8"] != original["run"]:
            raise ValueError(f"The published Inkling {name} controls require their paired reference.")
        runs.update({arm: inkling_control(name, arm)["run"] for arm in INKLING_CONTROLS})
    ARCHIVE_REPORT.assert_matched_budgets(runs)
    return runs


def ablation_differences(runs):
    """Rank-8 Multi-depth Fisher minus each matched readout control."""
    reference = runs["ours-rank8"]["metrics"]
    n = len(runs["ours-rank8"]["matrix"])
    rows = {}
    for arm in ("without-fisher", "final-fisher", "fisher24" if "fisher24" in runs else "fisher2"):
        control = runs[arm]["metrics"]
        rows[arm] = {"average": reference["average"] - control["average"],
                     "immediate": reference["immediate"] - control["immediate"],
                     "retention": (reference["bwt"] - control["bwt"]) * (n - 1) / n}
    return rows


def consolidate(reports, output):
    benchmarks, identities, provenance = {}, {}, {}
    for key, name, depth, _ in COLUMNS:
        path = reports[key].resolve()
        benchmarks[key], samples = audited_benchmark(path, name, depth)
        previous = identities.setdefault(name, (benchmarks[key]["order"], samples))
        if previous != (benchmarks[key]["order"], samples):
            raise ValueError(f"Task order or test IDs differ between backbones for {name}.")
        provenance[key] = {"file": str(path), "sha256": dataset_hash(path), "depth": depth, "benchmark": name}

    data, markdown = comparison_tables(benchmarks)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", data | {"reports": provenance})
    (output / "comparison.md").write_text(markdown, encoding="utf-8")


def comparison_tables(benchmarks):
    """Build the same tables from the formal reports or the individual published trajectories."""
    panels = {key: publication_runs(benchmarks[key], name, depth) for key, name, depth, _ in COLUMNS}
    metrics = {method: {key: {field: runs[method]["metrics"][field] for field in
                               ("average", "immediate", "acquisition", "bwt", "forward_transfer")}
                        for key, runs in panels.items()} for method in TABLE_METHODS}
    resources = {method: {key: training_resources(runs[method]) for key, runs in panels.items()}
                 for method in TABLE_METHODS}
    counts = coverage(runs[arm] for runs in panels.values() for arm in TABLE_METHODS)
    controls = coverage(run for runs in panels.values() for arm, run in runs.items() if arm not in TABLE_METHODS)
    differences = {key: ablation_differences(runs) for key, runs in panels.items()}
    hashes = {key: {arm: json_digest(run) for arm, run in runs.items()} for key, runs in panels.items()}
    data = {"seed": 11, "auxiliary_depth_weight": 0., "coverage": counts, "run_sha256": hashes,
            "ablation_coverage": controls, "ablation_differences": differences,
            "metrics": metrics, "resources": resources}
    lines = ["# TRACE and CRG with native-final supervision", "",
             "TRACE reports OP and CRG reports macro pass@1. Changes are in percentage points.", "",
             "Final Fisher uses only the native final readout. Multi-depth Fisher uses readouts 2–4 on Ouro "
             "and 2–3 on Inkling. Both differentiate through all calls up to each readout. Rank 32 is an "
             "additional capacity comparison. [Stage matrices](../../../docs/README.md#主结果与阶段矩阵)", ""]
    header = ["Method", *(title for _, _, _, title in COLUMNS)]
    for field, title in (("average", "Final score"), ("immediate", "Immediate score"),
                         ("acquisition", "Acquisition"), ("bwt", "Backward transfer"),
                         ("forward_transfer", "Forward transfer")):
        rows = []
        for method in TABLE_METHODS:
            scores = [display_score(metrics[method][key][field], name, signed=field not in {"average", "immediate"})
                      for key, name, _, _ in COLUMNS]
            rows.append([LABELS[method], *scores])
        lines.extend([f"## {title}", "", *_table(header, rows), ""])
    if differences:
        rows = []
        names = {"without-fisher": "No Fisher", "final-fisher": "Final Fisher",
                 "fisher24": "Fisher 2/4", "fisher2": "Fisher 2"}
        for key, _, _, title in COLUMNS:
            for arm, delta in differences.get(key, {}).items():
                rows.append([title.rsplit(" ", 1)[0], names[arm],
                             *(f"{100 * delta[field]:+.3f}" for field in ("average", "immediate", "retention"))])
        lines.extend(["## Effect of the Fisher readouts at rank 8", "",
                      "Each row subtracts the named configuration from Multi-depth Fisher at rank 8. "
                      "The final gap equals the immediate gap plus (K − 1)/K times the BWT gap, "
                      "where K is the number of tasks. Columns are rounded independently.", "",
                      *_table(["Benchmark", "Control", "Final gap", "Immediate gap", "Later changes"], rows), ""])
    header = ["Method", *(title.rsplit(" ", 1)[0] for _, _, _, title in COLUMNS)]
    parameters, state = [], []
    for method, costs in resources.items():
        parameters.append([LABELS[method], *(f"{c['peak_trainable_parameters']:,}" for c in costs.values())])
        state.append([LABELS[method], *(f"{c['final_state_bytes'] / 2**20:.2f}" for c in costs.values())])
    lines.extend(["## Peak trainable parameters", "",
                  "Maximum parameter count in the supervised optimizer across stages.", "",
                  *_table(header, parameters), "", "## Final adapter state in MiB", "",
                  "Tensor bytes for continued training after the last task, including retained history. "
                  "The count excludes the backbone and file metadata. Each MiB is 2²⁰ bytes.", "",
                  *_table(header, state), ""])
    return data, "\n".join(lines)


def check_published(output):
    """Check the repository copy without access to the training machine or raw predictions."""
    from . import trajectory

    benchmarks = {}
    for key, name, depth, _ in COLUMNS:
        if key == "ouro_crg":
            archive = BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json"
            benchmarks[key], _ = audited_benchmark(archive, name, depth)
            continue
        study = key.replace("_", "-")
        runs = {}
        for arm in OURO.ARMS if depth == OURO.DEPTH else METHODS:
            item = _read_json(trajectory.REPORT / study / f"{arm}.json")
            trajectory.verify(study, arm, item)
            runs[arm] = item["run"]
        benchmarks[key] = {"order": INKLING.BASE.archive()[name]["order"],
                           "methods": {arm: runs[arm] for arm in METHODS}}
        if depth == OURO.DEPTH:
            benchmarks[key]["ablations"] = {arm: runs[arm] for arm in OURO.FISHER_REPORT.ABLATIONS}
        check_matched_runs(benchmarks[key])

    expected, table = comparison_tables(benchmarks)
    stored = _read_json(output / "comparison.json")
    # Report locations belong to the original machine. The per-run digests bind
    # the individual matrices, training counters and journals to those reports.
    sources = stored.pop("reports", {})
    for key, name, depth, _ in COLUMNS:
        source = sources.get(key, {})
        if (source.get("benchmark") != name or source.get("depth") != depth
                or (key == "ouro_crg" and source.get("sha256") != OURO.ARCHIVE_SHA256)
                or not ARCHIVE_REPORT.is_digest(source.get("sha256")) or not source.get("file")):
            raise ValueError(f"Invalid comparison source for {key}.")
    if (set(sources) != set(benchmarks) or stored != expected
            or (output / "comparison.md").read_text(encoding="utf-8") != table):
        raise ValueError("Published comparison does not match the archived trajectories.")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = BASE / "trace-native-ce-seed11"
    parser.add_argument("--ouro-trace", type=Path, default=root / "ouro/report/summary.json")
    parser.add_argument("--ouro-crg", type=Path, default=BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")
    parser.add_argument("--inkling-trace", type=Path, default=root / "inkling/report/summary.json")
    parser.add_argument("--inkling-crg", type=Path,
                        default=BASE / "inkling-mini-trace-crg-seed11/report-crg/summary.json")
    parser.add_argument("--output", type=Path, default=BUNDLE / "report")
    parser.add_argument("--check-published", action="store_true",
                        help="Check the tables against the committed matrices on CPU, without writing files.")
    args = parser.parse_args()
    if args.check_published:
        data = check_published(args.output)
        print(json.dumps({key: data[key] for key in ("coverage", "ablation_coverage")}))
        return
    consolidate({key: getattr(args, key) for key, _, _, _ in COLUMNS}, args.output.resolve())


if __name__ == "__main__":
    main()
