"""Verify real Ouro rank-32 training and depth-specific vLLM restore."""

import argparse
from dataclasses import replace
import gc
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from looplora.backends import ouro_snapshot
from looplora.data import ORDERS
from looplora.deferred import _read_json
from looplora.reproduce import write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, encode_split, event, run, signature_for_evaluation, source_hash
from looplora.vllm_backend import loop_correction_rank


READOUTS = import_module("experiments.trace-spectral-vllm-seed11.preflight")
read_checkpoint = import_module("experiments.trace-spectral-fisher-routing-seed11.preflight").read_checkpoint


def canary_config(formal, proof):
    root = proof.parent / "run"
    return replace(formal, run_dir=str(root), frozen_reference=str(root / "frozen-reference.json"),
                   stage_limit=3, train_cap=32, calibration_cap=8, epochs=2)


def longest_canary_example(config, task):
    snapshot = ouro_snapshot(config.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=True, local_files_only=True)
    examples = encode_split(SimpleNamespace(tokenizer=tokenizer), Path(config.manifest), task, "train",
                            config.train_cap, config.max_length)
    return max(len(example.ids) for example in examples)


def audit_canary(config, training, identity):
    steps = training["steps"]
    schedule = {"warmup_updates": 1, "ramp_updates": 1, "hard_updates": 2}
    if (training["done"] != config.stage_limit or training["meta"]["source_sha256"] != identity["source_sha256"]
            or any(step["updates"] != 4 or step["trainable_parameters"] != 6_292_992
                   or step["calibration"]["trace_sum"] <= 0
                   or any(step["spectral"].get(key) != value for key, value in schedule.items())
                   for step in steps.values())
            or any(steps[str(stage)]["mean_weighted_regularizer"] <= 0 for stage in (2, 3))):
        raise ValueError("The canary must train the rank-32 schedule and use historical Fisher.")

    final = read_checkpoint(config, config.stage_limit)
    expected = {f"core.{i}.{target}" for i in range(24) for target in ("q_proj", "v_proj")}
    if final.keys() != expected:
        raise ValueError("The canary must adapt the 48 Ouro Q/V projections.")
    nonzero = []
    for stage in range(1, config.stage_limit + 1):
        bank = read_checkpoint(config, stage)
        if bank.keys() != expected:
            raise ValueError(f"Unexpected projection inventory at stage {stage}.")
        for name, layer in bank.items():
            part, terminal = layer["all"], final[name]["all"]
            if (part["active"] or part["order"] != "descending" or part["depth"] != 4
                    or part.get("routing", "fixed") != "fixed" or len(part["branches"]) != stage
                    or len(part["history"]) != stage):
                raise ValueError(f"Unexpected committed hard bands at stage {stage} in {name}.")
            for index, branch in enumerate(part["branches"]):
                factors = branch["factors"]
                sigma = factors["sigma"]
                if (not branch["spectral"] or branch["gamma"] != 1. or sigma.shape != (32,)
                        or factors["a"].shape[0] != 32 or factors["b"].shape[1] != 32
                        or not all(torch.isfinite(value).all() for value in factors.values())
                        or sigma.min() < 0 or torch.any(sigma[:-1] < sigma[1:])):
                    raise ValueError(f"Invalid rank-32 spectral factors at stage {stage} in {name}.")
                last_factors = terminal["branches"][index]["factors"]
                history, last_history = part["history"][index], terminal["history"][index]
                if (any(not torch.equal(value, last_factors[key]) for key, value in factors.items())
                        or history["trace"] != last_history["trace"]
                        or any(not torch.equal(history[key], last_history[key]) for key in ("basis", "values"))):
                    raise ValueError(f"A historical branch or Fisher summary changed in {name}.")
                if index == stage - 1:
                    nonzero.append(sigma.reshape(4, 8).count_nonzero(dim=1).tolist())
    return [min(counts) for counts in zip(*nonzero, strict=True)]


def train_canary(formal, config_path, proof, identity):
    config = canary_config(formal, proof)
    config.validate()
    root = Path(config.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    full_path = Path(formal.frozen_reference)
    full = _read_json(full_path)
    manifest = identity["manifest_sha256"]
    if (full["meta"]["evaluation"] != signature_for_evaluation(formal, manifest)
            or full["meta"]["evaluator"]["source_sha256"] != identity["source_sha256"]
            or full["meta"]["evaluator"]["backend"] != "vllm"):
        raise ValueError("The canary requires the formal frozen vLLM reference.")
    tasks = ORDERS["trace"][config.order][:config.stage_limit]
    longest = longest_canary_example(config, tasks[-1])
    if longest != formal.max_length:
        raise ValueError(f"Expected a maximum-length example in the {tasks[-1]} canary.")
    frozen = {depth: {task: points[task] for task in tasks} for depth, points in full["scores"]["0"].items()}
    meta = full["meta"] | {"evaluation": signature_for_evaluation(config, manifest),
                          "source_reference_sha256": dataset_hash(full_path)}
    write_if_unset(Path(config.frozen_reference), {"meta": meta, "scores": {"0": frozen}})
    write_if_unset(root / "config.json", configuration_recipe(config))
    training = run(config)
    return identity | {
        "status": "passed", "rank": config.rank, "formal_config_sha256": dataset_hash(config_path),
        "max_encoded_training_length": longest,
        "min_nonzero_components_by_loop": audit_canary(config, training, identity),
        "stage_checkpoint_sha256": {str(stage): dataset_hash(root / f"stage-{stage}.pt")
                                    for stage in range(1, config.stage_limit + 1)},
    }


def evaluate_canary(formal, config_path, proof, depth, identity):
    receipt = _read_json(proof)
    if (receipt.get("status") != "passed" or receipt.get("rank") != formal.rank
            or receipt.get("formal_config_sha256") != dataset_hash(config_path)
            or any(receipt.get(key) != value for key, value in identity.items())):
        raise ValueError("Use the passed rank-32 training canary.")
    config = canary_config(formal, proof)
    hashes = receipt["stage_checkpoint_sha256"]
    states = {name: read_checkpoint(config, stage, hashes[str(stage)])
              for name, stage in (("first", 1), ("last", config.stage_limit))}
    states["early_bands"] = READOUTS.without_late_bands(states["last"])
    tasks = len(ORDERS["trace"][config.order])
    # A fused HF SDPA kernel can accumulate BF16 rounding differently from
    # the math reference across repeated Ouro passes.
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = READOUTS.transformer_readouts(formal, depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = READOUTS.vllm_readouts(formal, depth, states, prompts, tasks)
    errors = {name: READOUTS.max_error(actual[name], values) for name, values in expected.items()}
    stage_change = READOUTS.max_error(actual["last"], actual["first"])
    reload_error = READOUTS.max_error(actual["last"], actual["reloaded"])
    late_change = READOUTS.max_error(actual["last"], actual["early_bands"])
    rank = loop_correction_rank(formal, tasks)
    prefix_ok = late_change <= .05 if depth == 2 else late_change >= .005
    if max(errors.values()) > .5 or stage_change < .005 or reload_error > .05 or not prefix_ok or rank != 64:
        raise ValueError(f"Unexpected rank-32 readout at depth {depth}: {errors=}, {stage_change=}, "
                         f"{reload_error=}, {late_change=}, {rank=}.")
    return identity | {
        "status": "passed", "depth": depth, "rank_capacity_per_projection": rank,
        "transformers_reference_sdpa_kernel": "MATH",
        "training_proof_sha256": dataset_hash(proof),
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": errors, "reload_max_logprob_error": reload_error,
        "different_stage_max_logprob_change": stage_change,
        "late_bands_only_max_logprob_change": late_change,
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
    evaluate.add_argument("--depth", required=True, type=int, choices=(2, 4))
    args = parser.parse_args()
    formal = Config(**_read_json(args.config))
    formal.validate()
    if (formal.method != "looplora_spectral" or formal.rank != 32 or formal.spectral_gamma != 1.
            or formal.order != "order1" or formal.stage_limit or formal.eval_backend != "vllm"):
        raise ValueError("Use the prepared order-1 rank-32 hard Fisher recipe.")
    identity = {"source_sha256": source_hash(), "manifest_sha256": dataset_hash(Path(formal.manifest))}
    if args.command == "train":
        result = train_canary(formal, args.config, args.output, identity)
    else:
        result = evaluate_canary(formal, args.config, args.proof, args.depth, identity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(args.output, result)
    event("rank32_spectral_preflight", **result)


if __name__ == "__main__":
    main()
