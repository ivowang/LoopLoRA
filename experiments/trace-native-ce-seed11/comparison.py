"""Consolidate the four audited native-final comparisons for the manuscript."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from looplora.deferred import _read_json
from looplora.metrics import summarize_depth
from looplora.report import _table
from looplora.reproduce import require_digest
from looplora.run import Config, dataset_hash, signature_for_evaluation, write_json


ARCHIVE_REPORT = import_module("experiments.trace-crg-seven-methods-seed11.report")
INKLING = import_module(f"{__package__}.inkling")
OURO = import_module(f"{__package__}.ouro")
BASE = Path("/data0/ziyi/looplora")
BUNDLE = Path(__file__).resolve().parent
METHODS = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt", "ours-rank8", "ours-rank32")
LABELS = ARCHIVE_REPORT.LABELS | {"ours-rank8": "Ours（秩 8）", "ours-rank32": "Ours（秩 32）"}
COLUMNS = (
    ("ouro_trace", "trace", 4, "Ouro TRACE OP"),
    ("ouro_crg", "crg", 4, "Ouro CRG pass@1"),
    ("inkling_trace", "trace", 3, "Inkling TRACE OP"),
    ("inkling_crg", "crg", 3, "Inkling CRG pass@1"),
)


def expected_recipe(name, depth, method, root):
    if depth == OURO.DEPTH:
        if name == "crg":
            return INKLING.BASE.archive()[name]["methods"][method]["config"]
        return OURO.payload(OURO.recipe(root, method))
    if depth != INKLING.BASE.DEPTH:
        raise ValueError(f"Unknown backbone depth {depth}.")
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


def check_artifacts(name, depth, method, run, location):
    if name == "crg" and depth == OURO.DEPTH:
        # The archived CRG methods use several earlier artifact layouts.
        if run != INKLING.BASE.archive()[name]["methods"][method]:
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
    epochs = config["epochs"]
    for index, task in enumerate(order, 1):
        stage = str(index)
        step = run["training"][stage]
        prior = reference["methods"]["ours-rank8"]["training"][stage]
        fields = ("train_examples", "example_exposures", "updates")
        per_epoch = (prior["tokens"] // epochs if depth == OURO.DEPTH
                     else tokens[task]["train"]["target_tokens"])
        if (step["task"] != task or any(step[field] != prior[field] for field in fields)
                or type(step["tokens"]) is not int or step["tokens"] != per_epoch * epochs
                or step.get("target_tokens_by_epoch", [per_epoch] * epochs) != [per_epoch] * epochs):
            raise ValueError(f"Incorrect training exposure for {task} in {location}.")
    cube = {stage: {str(depth): row} for stage, row in ({"0": frozen} | matrix).items()}
    calculated = summarize_depth(cube, order, depth)
    if any(run["metrics"].get(key) != value for key, value in calculated.items()):
        raise ValueError(f"Stored metrics disagree with the matrix and frozen reference in {location}.")
    check_artifacts(name, depth, method, run, location)
    return calculated


def display_score(value, name, *, signed=False):
    if name == "trace":
        return ARCHIVE_REPORT.percent(value, signed=signed)
    # Each additional correct CRG answer changes the percentage by 0.025.
    rounded = Decimal(f"{100 * value:.12f}").quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
    return f"{rounded:+.3f}" if signed else f"{rounded:.3f}"


def audited_benchmark(path, name, depth):
    document = _read_json(path)
    benchmark = document["benchmarks"][name]
    reference = INKLING.BASE.archive()[name]
    if (benchmark["order"] != reference["order"] or benchmark["samples"] != reference["samples"]
            or set(benchmark["methods"]) != set(METHODS)):
        raise ValueError(f"Incomplete or mismatched comparison in {path}.")
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in benchmark["samples"].items()}
    frozen = benchmark["frozen_reference"]
    for method, run in benchmark["methods"].items():
        audit_trajectory(name, depth, method, run, frozen["scores"], f"{path} {method}")
    manifest = reference["frozen_reference"]["evaluation"]["manifest_sha256"]
    lora = Config(**benchmark["methods"]["lora"]["config"])
    if (frozen["evaluation"] != signature_for_evaluation(lora, manifest)
            or benchmark.get("manifest_sha256", manifest) != manifest):
        raise ValueError(f"Unexpected frozen protocol in {path}.")
    if name == "crg" and depth == OURO.DEPTH:
        if frozen != reference["frozen_reference"]:
            raise ValueError(f"Unexpected archived frozen reference in {path}.")
    else:
        meta = {key: frozen[key] for key in ("evaluation", "evaluator")}
        payload = {"meta": meta, "scores": {"0": {str(depth): frozen["scores"]}}}
        if (json_digest(payload) != frozen["sha256"]
                or frozen["evaluator"]["source_sha256"] != document["source_sha256"]
                or frozen["evaluator"]["backend"] != "vllm"):
            raise ValueError(f"Frozen reference or evaluator mismatch in {path}.")
    ARCHIVE_REPORT.assert_matched_budgets(benchmark["methods"])
    return benchmark, identities


def consolidate(reports, output):
    benchmarks, identities, provenance = {}, {}, {}
    for key, name, depth, _ in COLUMNS:
        path = reports[key].resolve()
        benchmarks[key], samples = audited_benchmark(path, name, depth)
        previous = identities.setdefault(name, (benchmarks[key]["order"], samples))
        if previous != (benchmarks[key]["order"], samples):
            raise ValueError(f"Task order or test IDs differ between backbones for {name}.")
        provenance[key] = {"file": str(path), "sha256": dataset_hash(path), "depth": depth, "benchmark": name}

    metrics = {method: {key: {field: benchmark["methods"][method]["metrics"][field] for field in
                               ("average", "immediate", "acquisition", "bwt", "forward_transfer")}
                        for key, benchmark in benchmarks.items()} for method in METHODS}
    counts = {"matrices": len(METHODS) * len(benchmarks),
              "stages": len(METHODS) * sum(len(benchmark["order"]) for benchmark in benchmarks.values()),
              "cells": len(METHODS) * sum(len(benchmark["order"]) ** 2 for benchmark in benchmarks.values())}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", {"seed": 11, "auxiliary_depth_weight": 0., "coverage": counts,
                                             "reports": provenance, "metrics": metrics})
    lines = ["# TRACE and CRG with native-final supervision", "",
             "TRACE reports OP and CRG reports macro pass@1. Changes are in percentage points.", ""]
    header = ["Method", *(title for _, _, _, title in COLUMNS)]
    for field, title in (("average", "Final score"), ("immediate", "Immediate score"),
                         ("acquisition", "Acquisition"), ("bwt", "Backward transfer"),
                         ("forward_transfer", "Forward transfer")):
        rows = []
        for method in METHODS:
            scores = [display_score(metrics[method][key][field], name, signed=field not in {"average", "immediate"})
                      for key, name, _, _ in COLUMNS]
            rows.append([LABELS[method], *scores])
        lines.extend([f"## {title}", "", *_table(header, rows), ""])
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = BASE / "trace-native-ce-seed11"
    parser.add_argument("--ouro-trace", type=Path, default=root / "ouro/report/summary.json")
    parser.add_argument("--ouro-crg", type=Path, default=BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")
    parser.add_argument("--inkling-trace", type=Path, default=root / "inkling/report/summary.json")
    parser.add_argument("--inkling-crg", type=Path,
                        default=BASE / "inkling-mini-trace-crg-seed11/report-crg/summary.json")
    parser.add_argument("--output", type=Path, default=BUNDLE / "report")
    args = parser.parse_args()
    consolidate({key: getattr(args, key) for key, _, _, _ in COLUMNS}, args.output.resolve())


if __name__ == "__main__":
    main()
