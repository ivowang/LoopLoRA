"""Check rank-8 Ouro training and three depth-specific vLLM readouts."""

import argparse
import gc
from importlib import import_module
from math import isfinite
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from looplora.data import ORDERS
from looplora.deferred import _read_json
from looplora.reproduce import write_if_unset
from looplora.run import (
    Config, configuration_recipe, dataset_hash, event, run, signature_for_evaluation, source_hash,
)
from looplora.vllm_backend import loop_correction_rank


RANK32 = import_module("experiments.trace-spectral-rank32-seed11.preflight")
READOUTS = RANK32.READOUTS
DEPTHS = (2, 3, 4)
STAGES = (1, 2, 3)
RANK = 8
BAND_WIDTH = 2
LATE_BANDS = (3, 4)


def matching_calibration_tokens(calibration):
    counts = {str(depth): count for depth, count in calibration["tokens_by_depth"].items()}
    total = calibration["tokens"]
    if (counts.keys() != {str(depth) for depth in DEPTHS} or type(total) is not int or total <= 0
            or any(type(count) is not int or count != total for count in counts.values())):
        raise ValueError("Expected matching positive calibration targets at depths 2, 3 and 4.")
    return counts


def audit_canary(config, training, identity):
    steps = training["steps"]
    if (training["done"] != STAGES[-1] or steps.keys() != {str(stage) for stage in STAGES}
            or training["meta"]["source_sha256"] != identity["source_sha256"]):
        raise ValueError("The canary requires three completed training stages from this source.")

    schedule = {"warmup_updates": 1, "ramp_updates": 1, "hard_updates": 2}
    tasks = ORDERS["trace"][config.order]
    calibration_counts = {}
    for stage in STAGES:
        step = steps[str(stage)]
        calibration = step["calibration"]
        calibration_counts[str(stage)] = matching_calibration_tokens(calibration)
        trace = calibration["trace_sum"]
        regularizer = step["mean_weighted_regularizer"]
        if (step["task"] != tasks[stage - 1] or step["updates"] != 4
                or step["trainable_parameters"] != 1_573_248 or not isfinite(trace) or trace <= 0
                or any(not isfinite(step[loss]) or step[loss] <= 0 for loss in ("loss", "auxiliary_loss"))
                or any(step["spectral"].get(key) != value for key, value in schedule.items())
                or (stage > 1 and (not isfinite(regularizer) or regularizer <= 0))):
            raise ValueError(f"Expected rank-8 hard spectral training and Fisher at stage {stage}.")

    expected = {f"core.{i}.{target}" for i in range(24) for target in ("q_proj", "v_proj")}
    final = RANK32.read_checkpoint(config, STAGES[-1])
    nonzero = []
    for stage in reversed(STAGES):
        bank = final if stage == STAGES[-1] else RANK32.read_checkpoint(config, stage)
        if bank.keys() != expected:
            raise ValueError(f"Expected all 48 Ouro Q/V projections at stage {stage}.")
        for name, layer in bank.items():
            part, terminal = layer["all"], final[name]["all"]
            if (part["active"] or part["order"] != "descending" or part["depth"] != 4
                    or part.get("routing", "fixed") != "fixed" or len(part["branches"]) != stage
                    or len(part["history"]) != stage):
                raise ValueError(f"Unexpected committed hard bands at stage {stage} in {name}.")
            for index, branch in enumerate(part["branches"]):
                factors = branch["factors"]
                sigma = factors["sigma"]
                if (not branch["spectral"] or branch["gamma"] != 1. or sigma.shape != (RANK,)
                        or branch.get("rank_budget", RANK) != RANK
                        or factors["a"].shape != (RANK, 2048) or factors["b"].shape != (2048, RANK)
                        or any(not torch.isfinite(value).all() for value in factors.values())
                        or sigma.min() < 0 or torch.any(sigma[:-1] < sigma[1:])):
                    raise ValueError(f"Invalid rank-8 factors at stage {stage} in {name}.")
                if stage < STAGES[-1]:
                    last_factors = terminal["branches"][index]["factors"]
                    history, last_history = part["history"][index], terminal["history"][index]
                    if (any(not torch.equal(value, last_factors[key]) for key, value in factors.items())
                            or history["trace"] != last_history["trace"]
                            or any(not torch.equal(history[key], last_history[key]) for key in ("basis", "values"))):
                        raise ValueError(f"Historical spectral factors or Fisher changed in {name}.")
                if index == stage - 1:
                    nonzero.append(sigma.reshape(4, BAND_WIDTH).count_nonzero(dim=1).tolist())
    return calibration_counts, [min(counts) for counts in zip(*nonzero, strict=True)]


def train_canary(formal, config_path, proof, identity):
    config = RANK32.canary_config(formal, proof)
    config.validate()
    root = Path(config.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    full_path = Path(formal.frozen_reference)
    full = _read_json(full_path)
    manifest = identity["manifest_sha256"]
    order = ORDERS["trace"][config.order]
    frozen_scores = full["scores"]["0"]
    if (full["meta"]["evaluation"] != signature_for_evaluation(formal, manifest)
            or full["meta"]["evaluator"]["source_sha256"] != identity["source_sha256"]
            or full["meta"]["evaluator"]["backend"] != "vllm"
            or frozen_scores.keys() != {str(depth) for depth in DEPTHS}
            or any(points.keys() != set(order) for points in frozen_scores.values())):
        raise ValueError("The canary requires the formal frozen vLLM reference for all depths and tasks.")
    tasks = order[:config.stage_limit]
    longest = RANK32.longest_canary_example(config, tasks[-1])
    if longest != formal.max_length:
        raise ValueError(f"Expected a maximum-length example in the {tasks[-1]} canary.")
    frozen = {depth: {task: points[task] for task in tasks} for depth, points in frozen_scores.items()}
    meta = full["meta"] | {"evaluation": signature_for_evaluation(config, manifest),
                          "source_reference_sha256": dataset_hash(full_path)}
    write_if_unset(Path(config.frozen_reference), {"meta": meta, "scores": {"0": frozen}})
    write_if_unset(root / "config.json", configuration_recipe(config))
    counts, nonzero = audit_canary(config, run(config), identity)
    return identity | {
        "status": "passed", "rank": config.rank, "formal_config_sha256": dataset_hash(config_path),
        "max_encoded_training_length": longest, "calibration_tokens_by_stage": counts,
        "min_nonzero_components_by_loop": nonzero,
        "stage_checkpoint_sha256": {str(stage): dataset_hash(root / f"stage-{stage}.pt") for stage in STAGES},
    }


def without_band(bank, band):
    """Ablate one loop's hard spectral update in every committed branch."""
    start = (band - 1) * BAND_WIDTH
    modified = {}
    for name, layer in bank.items():
        part = layer["all"]
        branches = []
        for branch in part["branches"]:
            factors = branch["factors"]
            sigma = factors["sigma"].clone()
            sigma[start:start + BAND_WIDTH].zero_()
            branches.append(branch | {"factors": factors | {"sigma": sigma}})
        modified[name] = layer | {"all": part | {"branches": branches}}
    return modified


def evaluate_canary(formal, config_path, proof, depth, identity):
    config_digest = dataset_hash(config_path)
    receipt = _read_json(proof)
    if (receipt.get("status") != "passed" or receipt.get("rank") != RANK
            or receipt.get("formal_config_sha256") != config_digest
            or any(receipt.get(key) != value for key, value in identity.items())):
        raise ValueError("Use the passed three-depth rank-8 training canary.")
    config = RANK32.canary_config(formal, proof)
    hashes = receipt["stage_checkpoint_sha256"]
    if hashes.keys() != {str(stage) for stage in STAGES}:
        raise ValueError("The training proof must cover all three canary checkpoints.")
    states = {name: RANK32.read_checkpoint(config, stage, hashes[str(stage)])
              for name, stage in (("first", STAGES[0]), ("last", STAGES[-1]))}
    ablations = {band: f"without_band_{band}" for band in LATE_BANDS}
    states.update({name: without_band(states["last"], band) for band, name in ablations.items()})

    tasks = len(ORDERS["trace"][config.order])
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = READOUTS.transformer_readouts(formal, depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = READOUTS.vllm_readouts(formal, depth, states, prompts, tasks)
    errors = {name: READOUTS.max_error(actual[name], values) for name, values in expected.items()}
    errors["reloaded"] = READOUTS.max_error(actual["reloaded"], expected["last"])
    stage_change = READOUTS.max_error(actual["last"], actual["first"])
    reload_error = READOUTS.max_error(actual["last"], actual["reloaded"])
    band_changes, hf_band_changes = (
        {band: READOUTS.max_error(readouts["last"], readouts[name]) for band, name in ablations.items()}
        for readouts in (actual, expected)
    )
    bands_ok = all(change >= .005 if band <= depth else change <= 1e-5
                   for changes in (band_changes, hf_band_changes) for band, change in changes.items())
    rank = loop_correction_rank(formal, tasks)
    if max(errors.values()) > .5 or stage_change < .005 or reload_error > .05 or not bands_ok or rank != 16:
        raise ValueError(f"Unexpected rank-8 readout at depth {depth}: {errors=}, {stage_change=}, "
                         f"{reload_error=}, {band_changes=}, {hf_band_changes=}, {rank=}.")
    return identity | {
        "status": "passed", "depth": depth, "rank": formal.rank, "formal_config_sha256": config_digest,
        "rank_capacity_per_projection": rank, "transformers_reference_sdpa_kernel": "MATH",
        "training_proof_sha256": dataset_hash(proof),
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": errors, "reload_max_logprob_error": reload_error,
        "different_stage_max_logprob_change": stage_change,
        "band_ablation_max_logprob_changes": band_changes,
        "hf_band_ablation_max_logprob_changes": hf_band_changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    evaluate = commands.add_parser("evaluate")
    for command in (train, evaluate):
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--proof", required=True, type=Path)
    evaluate.add_argument("--depth", required=True, type=int, choices=DEPTHS)
    args = parser.parse_args()
    formal = Config(**_read_json(args.config))
    formal.validate()
    if (formal.method != "looplora_spectral" or formal.rank != RANK or formal.spectral_gamma != 1.
            or formal.order != "order1" or formal.seed != 11 or formal.stage_limit or formal.max_length != 2048
            or formal.auxiliary_depth_weight != .2
            or formal.eval_backend != "vllm" or formal.eval_split != "test" or formal.eval_cap
            or not formal.full_task_grid or tuple(formal.depths) != DEPTHS
            or tuple(formal.primary_depths) != DEPTHS or tuple(formal.spectral_fisher_depths) != DEPTHS):
        raise ValueError("Use the prepared order-1 rank-8 hard Fisher recipe for depths 2, 3 and 4.")
    identity = {"source_sha256": source_hash(), "manifest_sha256": dataset_hash(Path(formal.manifest))}
    if args.command == "train":
        result = train_canary(formal, args.config, args.output, identity)
    else:
        result = evaluate_canary(formal, args.config, args.proof, args.depth, identity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(args.output, result)
    event("spectral_fisher_depths_preflight", **result)


if __name__ == "__main__":
    main()
