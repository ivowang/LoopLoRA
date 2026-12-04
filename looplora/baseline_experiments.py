"""Lock baseline recipes on the same TRACE development protocol."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

from looplora.deferred import _read_json
from looplora.metrics import summarize_run
from looplora.reproduce import (
    BUNDLE, CHECKPOINT_ROOT, read_bundle, saved_settings, verify_data, verify_model, write_if_unset,
)
from looplora.run import Config, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, write_queue


CANDIDATES = {"o_lora": (.0003, .001), "inflora": (.0005, .001), "lora": (.0003, .001)}
DEVELOPMENT_REFERENCE = "development/sd-lora-5e-lr1e-3"
SFT_COUNTS = ("task", "updates", "tokens", "padded_tokens")


def baseline_configs(group, bundle, runs, manifest, cache, rates):
    development = group == "dev"
    template = f"{DEVELOPMENT_REFERENCE}/config.json" if development else "configs/sd-lora.json"
    original = Config(**_read_json(bundle / template))
    reference = "development/dev-reference.json" if development else "frozen-reference.json"
    base = replace(original, manifest=str(manifest), cache_dir=str(cache),
                   frozen_reference=str(bundle / reference), sd_amplitude_lr=0.)
    configs = []
    for method, candidates in rates.items():
        for rate in candidates:
            name = f"trace-{method}-lr-{rate:g}" if development else f"trace-order1-seed11-{method}"
            configs.append(replace(base, method=method, run_dir=str(runs / name),
                                   learning_rate=rate, strength=.5 if method == "o_lora" else 0.))
    return configs


def audit_comparison(result, reference):
    """Check paired sample identities and actual training budgets against the locked run."""
    for field in ("order", "evaluation"):
        if result["meta"][field] != reference["meta"][field]:
            raise ValueError(f"The paired runs disagree on {field}.")
    if result["scores"]["0"] != reference["scores"]["0"]:
        raise ValueError("The paired runs use different frozen scores.")
    if result["steps"].keys() != reference["steps"].keys() or result["scores"].keys() != reference["scores"].keys():
        raise ValueError("The paired runs cover different stages.")
    for stage, step in reference["steps"].items():
        if any(result["steps"][stage][key] != step[key] for key in SFT_COUNTS):
            raise ValueError(f"The paired supervised training budgets differ at stage {stage}.")
    for stage, depths in reference["scores"].items():
        if result["scores"][stage].keys() != depths.keys():
            raise ValueError(f"The paired runs use different depths at stage {stage}.")
        for depth, tasks in depths.items():
            actual = result["scores"][stage][depth]
            if actual.keys() != tasks.keys():
                raise ValueError(f"The paired runs cover different tasks at stage {stage}, depth {depth}.")
            for task, expected in tasks.items():
                current = actual[task]
                location = f"stage {stage}, depth {depth}, task {task}"
                if any(current[key] != expected[key] for key in ("count", "ids_sha256")):
                    raise ValueError(f"Sample identity differs at {location}.")
                if ("panel" in current) != ("panel" in expected):
                    raise ValueError(f"Panel coverage differs at {location}.")
                if "panel" in expected and any(current["panel"][key] != expected["panel"][key]
                                               for key in ("count", "ids_sha256")):
                    raise ValueError(f"Panel sample identity differs at {location}.")


def select_development(bundle, configs):
    reference = _read_json(bundle / DEVELOPMENT_REFERENCE / "results.json")
    candidates = {config.method: [] for config in configs}
    fingerprint = source_hash()
    for config in configs:
        path = Path(config.run_dir) / "results.json"
        result = _read_json(path)
        meta = result["meta"]
        if meta["config"] != saved_settings(config) or meta.get("source_sha256") != fingerprint:
            raise ValueError(f"Unexpected development configuration or source identity in {path}.")
        if meta.get("initial_source_sha256", fingerprint) != fingerprint:
            raise ValueError(f"Development run contains mixed source revisions: {path}.")
        audit_comparison(result, reference)
        summary = summarize_run(result["scores"], meta["order"], config.depths, config.train_depth)["4"]
        score = (summary["immediate"] + summary["average"]) / 2
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite selection score in {path}.")
        candidates[config.method].append({
            "learning_rate": config.learning_rate, "immediate": summary["immediate"], "average": summary["average"],
            "bwt": summary["bwt"], "balanced": score, "results": str(path), "sha256": dataset_hash(path),
        })
    chosen = {method: max(rows, key=lambda row: (row["balanced"], -row["learning_rate"]))
              for method, rows in candidates.items()}
    return {"epochs": 5, "selection_metric": "Mean of depth-4 immediate and final dev averages",
            "source_sha256": fingerprint, "candidates": candidates, "chosen": chosen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("dev", "formal"))
    parser.add_argument("--methods", nargs="+", choices=CANDIDATES, default=("o_lora", "inflora"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(Config.__dataclass_fields__["cache_dir"].default))
    parser.add_argument("--formal-root", type=Path, default=CHECKPOINT_ROOT)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Choose distinct baseline methods.")
    workspace = args.workspace.resolve()
    manifest = args.manifest.resolve()
    cache = args.cache_dir.resolve()
    index, archived = read_bundle(BUNDLE)
    verify_data(manifest, index)
    verify_model(cache, index, archived)
    rates = {method: CANDIDATES[method] for method in args.methods}
    development = baseline_configs("dev", BUNDLE, workspace / "dev", manifest, cache, rates)
    selection = None
    if args.group == "dev":
        configs = development
    else:
        selection_path = workspace / "development-selection.json"
        selected = select_development(BUNDLE, development)
        write_if_unset(selection_path, selected)
        selection = {"path": str(selection_path), "sha256": dataset_hash(selection_path)}
        rates = {method: (row["learning_rate"],) for method, row in selected["chosen"].items()}
        configs = baseline_configs("formal", BUNDLE, args.formal_root.resolve(), manifest, cache, rates)
    digest = index["data_manifest_sha256"]
    protocol = signature_for_evaluation(configs[0], digest)
    reference = _read_json(Path(configs[0].frozen_reference))
    if reference["meta"]["evaluation"] != protocol:
        raise ValueError("The frozen reference does not match the baseline evaluation protocol.")
    queue = workspace / "configs" / args.group
    write_queue(queue, configs, {"group": args.group, "manifest_sha256": digest,
                                 "evaluation": protocol, "selection": selection})
    print(queue)


if __name__ == "__main__":
    main()
