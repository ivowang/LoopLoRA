"""Check real Ouro training, historical Fisher, and both vLLM readouts."""

import argparse
from dataclasses import replace
import gc
from importlib import import_module
from pathlib import Path

import torch

from looplora.data import ORDERS
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, event, run, signature_for_evaluation, source_hash
from looplora.training import METHODS
from looplora.vllm_backend import loop_correction_rank


READOUTS = import_module("experiments.trace-spectral-vllm-seed11.preflight")


def canary_config(formal, proof):
    root = proof.parent / "run"
    return replace(formal, run_dir=str(root), frozen_reference=str(root / "frozen-reference.json"),
                   stage_limit=2, train_cap=32, calibration_cap=8, epochs=2)


def read_checkpoint(config, stage, digest=None):
    path = Path(config.run_dir) / f"stage-{stage}.pt"
    if digest is not None:
        require_digest(path, digest)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    signature = signature_for_evaluation(config, dataset_hash(Path(config.manifest)))
    if (checkpoint["done"] != stage or checkpoint["config"] != saved_settings(config)
            or checkpoint["evaluation"] != signature):
        raise ValueError(f"Unexpected canary checkpoint at {path}.")
    return checkpoint["bank"]


def audit_training(config, profile, training):
    steps = training["steps"]
    width = config.rank if profile == "learned" else 1
    if (training["done"] != 2 or training["meta"]["source_sha256"] != source_hash()
            or any(step["updates"] != 4 or step["calibration"]["trace_sum"] <= 0
                   or step["spectral"]["routing"] != profile or step["spectral"]["profile_updates"] != 3
                   for step in steps.values()) or steps["2"]["mean_weighted_regularizer"] <= 0):
        raise ValueError("The canary must train both tasks with the routed recipe and a positive historical penalty.")
    first, last = (read_checkpoint(config, stage) for stage in (1, 2))
    if first.keys() != last.keys() or len(first) != 48:
        raise ValueError("The canary must update the 48 Ouro projections.")
    changed = {"1": 0, "2": 0}
    for name, old_layer in first.items():
        old, new = old_layer["all"], last[name]["all"]
        if any(part["active"] or part["routing"] != profile or "subspace" in part
               or len(part["branches"]) != stage or len(part["history"]) != stage
               for stage, part in enumerate((old, new), 1)):
            raise ValueError(f"Missing committed routed factors or Fisher memory in {name}.")
        old_factors, restored = (part["branches"][0]["factors"] for part in (old, new))
        if old_factors.keys() != restored.keys() or any(
            not torch.equal(old_factors[key], restored[key]) for key in old_factors
        ):
            raise ValueError(f"The previously trained routed branch changed in {name}.")
        old_history, restored_history = (part["history"][0] for part in (old, new))
        if (old_history["trace"] != restored_history["trace"]
                or any(not torch.equal(old_history[key], restored_history[key]) for key in ("basis", "values"))):
            raise ValueError(f"The previously committed Fisher summary changed in {name}.")
        for stage, part in enumerate((old, new), 1):
            factors = part["branches"][-1]["factors"]
            logits = factors["route_logits"]
            if logits.shape != (4, width) or any(not torch.isfinite(value).all() for value in factors.values()):
                raise ValueError(f"Invalid trained factors or route shape at stage {stage} in {name}.")
            shares = logits.softmax(dim=0)
            changed[str(stage)] += int((shares - .25).abs().max().item() > 1e-6)
    if min(changed.values()) < 1:
        raise ValueError("The canary must learn a nonuniform depth distribution at each stage.")
    return changed


def train_canary(formal, config_path, proof, identity):
    config = canary_config(formal, proof)
    root = Path(config.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    config.validate()
    full_path = Path(formal.frozen_reference)
    full = _read_json(full_path)
    manifest = identity["manifest_sha256"]
    if (full["meta"]["evaluation"] != signature_for_evaluation(formal, manifest)
            or full["meta"]["evaluator"]["source_sha256"] != identity["source_sha256"]
            or full["meta"]["evaluator"]["backend"] != "vllm"):
        raise ValueError("The canary requires the matched frozen vLLM reference.")
    tasks = ORDERS["trace"][config.order][:config.stage_limit]
    frozen = {depth: {task: points[task] for task in tasks} for depth, points in full["scores"]["0"].items()}
    meta = full["meta"] | {"evaluation": signature_for_evaluation(config, manifest),
                          "source_reference_sha256": dataset_hash(full_path)}
    write_if_unset(Path(config.frozen_reference), {"meta": meta, "scores": {"0": frozen}})
    write_if_unset(root / "config.json", configuration_recipe(config))
    training = run(config)
    profile = METHODS[config.method].spectral_routing
    nonuniform = audit_training(config, profile, training)
    return identity | {
        "status": "passed", "profile": profile, "formal_config_sha256": dataset_hash(config_path),
        "trained_nonuniform_projection_counts": nonuniform,
        "historical_penalty": training["steps"]["2"]["mean_weighted_regularizer"],
        "stage_checkpoint_sha256": {str(stage): dataset_hash(root / f"stage-{stage}.pt") for stage in (1, 2)},
    }


def redistribute_late_loops(bank):
    modified = {}
    for name, layer in bank.items():
        part = layer["all"]
        branches = []
        for branch in part["branches"]:
            factors = branch["factors"]
            shares = factors["route_logits"].log_softmax(dim=0)
            late_mass = shares[2:].logsumexp(dim=0, keepdim=True)
            late_split = shares.new_tensor([[.99], [.01]]).log()
            routing = torch.cat((shares[:2], late_mass + late_split))
            branches.append(branch | {"factors": factors | {"route_logits": routing}})
        modified[name] = layer | {"all": part | {"branches": branches}}
    return modified


def evaluate_canary(formal, config_path, proof, depth, identity):
    receipt = _read_json(proof)
    if (receipt.get("status") != "passed" or receipt.get("profile") != "learned"
            or formal.method != "looplora_spectral_learned"
            or receipt.get("formal_config_sha256") != dataset_hash(config_path)
            or any(receipt.get(key) != value for key, value in identity.items())):
        raise ValueError("Use the passed training canary for the learned Fisher route.")
    config = canary_config(formal, proof)
    hashes = receipt["stage_checkpoint_sha256"]
    states = {name: read_checkpoint(config, stage, hashes[str(stage)])
              for name, stage in (("first", 1), ("last", 2))}
    states["late_redistributed"] = redistribute_late_loops(states["last"])
    task_count = len(ORDERS["trace"][config.order])
    prompts, expected = READOUTS.transformer_readouts(formal, depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = READOUTS.vllm_readouts(formal, depth, states, prompts, task_count)
    errors = {name: READOUTS.max_error(actual[name], values) for name, values in expected.items()}
    stage_change = READOUTS.max_error(actual["first"], actual["last"])
    reload_error = READOUTS.max_error(actual["last"], actual["reloaded"])
    late_change = READOUTS.max_error(actual["last"], actual["late_redistributed"])
    rank = loop_correction_rank(formal, task_count)
    prefix_ok = late_change <= .05 if depth == 2 else late_change >= .005
    if max(errors.values()) > .5 or reload_error > .05 or stage_change < .005 or not prefix_ok or rank != 64:
        raise ValueError(f"Unexpected vLLM routing at depth {depth}: {errors=}, {stage_change=}, "
                         f"{reload_error=}, {late_change=}, {rank=}.")
    return identity | {
        "status": "passed", "depth": depth, "rank_capacity_per_projection": rank,
        "training_proof_sha256": dataset_hash(proof),
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": errors, "reload_max_logprob_error": reload_error,
        "different_stage_max_logprob_change": stage_change,
        "redistributed_late_loops_max_logprob_change": late_change,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    evaluate = subparsers.add_parser("evaluate")
    for command in (train, evaluate):
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--proof", required=True, type=Path)
    evaluate.add_argument("--depth", required=True, type=int, choices=(2, 4))
    args = parser.parse_args()
    formal = Config(**_read_json(args.config))
    formal.validate()
    if (formal.order != "order1" or formal.stage_limit or formal.method not in {
        "looplora_spectral_learned", "looplora_spectral_gain",
    } or formal.eval_backend != "vllm"):
        raise ValueError("Start from the full official order-1 Fisher routing recipe.")
    identity = {"source_sha256": source_hash(), "manifest_sha256": dataset_hash(Path(formal.manifest))}
    if args.command == "train":
        result = train_canary(formal, args.config, args.output, identity)
    else:
        result = evaluate_canary(formal, args.config, args.proof, args.depth, identity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(args.output, result)
    event("fisher_routing_preflight", **result)


if __name__ == "__main__":
    main()
