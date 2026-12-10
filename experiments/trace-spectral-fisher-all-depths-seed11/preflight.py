"""Check rank-8 Ouro Fisher training and hard and static vLLM readouts."""

import argparse
from functools import partial
import gc
from importlib import import_module
from math import isfinite
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from looplora.data import ORDERS
from looplora.deferred import _Run, _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, event, run, signature_for_evaluation, source_hash
from looplora.vllm_backend import VLLMBackend, loop_correction_rank


RANK32 = import_module("experiments.trace-spectral-rank32-seed11.preflight")
READOUTS = RANK32.READOUTS
without_band = import_module("experiments.trace-spectral-fisher-depths-seed11.preflight").without_band

DEPTHS = (1, 2, 3, 4)
STAGES = (1, 2, 3)
STATIC_STAGES = (1, 8)
RANK = 8
BAND_WIDTH = 2
OURO_LAYERS = 24
PROJECTION_WIDTH = 2048
PROJECTIONS = {f"core.{index}.{target}" for index in range(OURO_LAYERS) for target in ("q_proj", "v_proj")}
HARD_CAPACITY = 16
STATIC_CAPACITY = 0


def matching_calibration_tokens(calibration):
    counts = {str(depth): count for depth, count in calibration["tokens_by_depth"].items()}
    total = calibration["tokens"]
    if (counts.keys() != {str(depth) for depth in DEPTHS} or type(total) is not int or total <= 0
            or any(type(count) is not int or count != total for count in counts.values())):
        raise ValueError("Expected matching positive calibration targets at all four depths.")
    return counts


def audit_training(config, training, identity):
    steps = training["steps"]
    if (training["done"] != STAGES[-1] or steps.keys() != {str(stage) for stage in STAGES}
            or training["meta"]["source_sha256"] != identity["source_sha256"]):
        raise ValueError("The canary requires three completed training stages from this source.")
    schedule = {"warmup_updates": 1, "ramp_updates": 1, "hard_updates": 2}
    tasks = ORDERS["trace"][config.order]
    counts = {}
    for stage in STAGES:
        step = steps[str(stage)]
        calibration = step["calibration"]
        counts[str(stage)] = matching_calibration_tokens(calibration)
        trace = calibration["trace_sum"]
        regularizer = step["mean_weighted_regularizer"]
        if (step["task"] != tasks[stage - 1] or step["updates"] != 4
                or step["trainable_parameters"] != 1_573_248 or not isfinite(trace) or trace <= 0
                or any(not isfinite(step[key]) or step[key] <= 0 for key in ("loss", "auxiliary_loss"))
                or any(step["spectral"].get(key) != value for key, value in schedule.items())
                or (stage > 1 and (not isfinite(regularizer) or regularizer <= 0))):
            raise ValueError(f"Expected rank-8 hard spectral training and Fisher at stage {stage}.")
    return counts


def frozen_finite(tensors):
    return all(value.is_floating_point() and not value.requires_grad and torch.isfinite(value).all()
               for value in tensors)


def audit_hard_checkpoints(config, digests):
    final = RANK32.read_checkpoint(config, STAGES[-1], digests[str(STAGES[-1])])
    nonzero = []
    for stage in reversed(STAGES):
        bank = final if stage == STAGES[-1] else RANK32.read_checkpoint(config, stage, digests[str(stage)])
        if bank.keys() != PROJECTIONS:
            raise ValueError(f"Expected all 48 Ouro Q/V projections at stage {stage}.")
        for name, layer in bank.items():
            part, terminal = layer["all"], final[name]["all"]
            if (part["active"] or part["order"] != "descending" or part["depth"] != len(DEPTHS)
                    or part.get("routing", "fixed") != "fixed" or len(part["branches"]) != stage
                    or len(part["history"]) != stage):
                raise ValueError(f"Unexpected committed hard bands at stage {stage} in {name}.")
            for index, (branch, history) in enumerate(zip(part["branches"], part["history"], strict=True)):
                factors = branch["factors"]
                sigma = factors["sigma"]
                if (not branch["spectral"] or branch["gamma"] != 1. or branch.get("rank_budget", RANK) != RANK
                        or "input_basis" in branch or factors.keys() != {"a", "b", "sigma"}
                        or sigma.shape != (RANK,) or factors["a"].shape != (RANK, PROJECTION_WIDTH)
                        or factors["b"].shape != (PROJECTION_WIDTH, RANK) or not frozen_finite(factors.values())
                        or sigma.min() < 0 or torch.any(sigma[:-1] < sigma[1:])):
                    raise ValueError(f"Expected two nominal hard components per band at stage {stage} in {name}.")
                values, basis, trace = history["values"], history["basis"], history["trace"]
                if (values.ndim != 1 or not 0 < values.numel() <= config.spectral_history_rank
                        or basis.shape != (len(DEPTHS) * PROJECTION_WIDTH, values.numel())
                        or not frozen_finite((basis, values)) or values.min() < 0
                        or not isfinite(trace) or trace < 0):
                    raise ValueError(f"Invalid frozen joint Fisher at stage {stage} in {name}.")
                if stage < STAGES[-1]:
                    last_factors = terminal["branches"][index]["factors"]
                    last_history = terminal["history"][index]
                    if (any(not torch.equal(value, last_factors[key]) for key, value in factors.items())
                            or trace != last_history["trace"]
                            or any(not torch.equal(history[key], last_history[key]) for key in ("basis", "values"))):
                        raise ValueError(f"Historical spectral factors or Fisher changed in {name}.")
                if index == stage - 1:
                    nonzero.append(sigma.reshape(len(DEPTHS), BAND_WIDTH).count_nonzero(dim=1).tolist())
    return [min(counts) for counts in zip(*nonzero, strict=True)]


def train_canary(formal, proof, identity):
    config = RANK32.canary_config(formal, proof)
    config.validate()
    root = Path(config.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    full_path = Path(formal.frozen_reference)
    frozen_digest = dataset_hash(full_path)
    full = _read_json(full_path)
    manifest = identity["manifest_sha256"]
    order = ORDERS["trace"][config.order]
    frozen_scores = full["scores"]["0"]
    if (full["meta"]["evaluation"] != signature_for_evaluation(formal, manifest)
            or full["meta"]["evaluator"]["source_sha256"] != identity["source_sha256"]
            or full["meta"]["evaluator"]["backend"] != "vllm"
            or frozen_scores.keys() != {str(depth) for depth in DEPTHS}
            or any(points.keys() != set(order) for points in frozen_scores.values())):
        raise ValueError("The canary requires the formal frozen vLLM reference for every depth and task.")
    tasks = order[:config.stage_limit]
    longest = RANK32.longest_canary_example(config, tasks[-1])
    if longest != formal.max_length:
        raise ValueError(f"Expected a maximum-length example in the {tasks[-1]} canary.")
    frozen = {depth: {task: points[task] for task in tasks} for depth, points in frozen_scores.items()}
    meta = full["meta"] | {"evaluation": signature_for_evaluation(config, manifest),
                          "source_reference_sha256": frozen_digest}
    write_if_unset(Path(config.frozen_reference), {"meta": meta, "scores": {"0": frozen}})
    write_if_unset(root / "config.json", configuration_recipe(config))
    counts = audit_training(config, run(config), identity)
    digests = {str(stage): dataset_hash(root / f"stage-{stage}.pt") for stage in STAGES}
    nonzero = audit_hard_checkpoints(config, digests)
    return identity | {
        "status": "passed", "max_encoded_training_length": longest, "calibration_tokens_by_stage": counts,
        "nominal_components_by_loop": [BAND_WIDTH] * len(DEPTHS), "min_nonzero_components_by_loop": nonzero,
        "frozen_reference_sha256": frozen_digest, "stage_checkpoint_sha256": digests,
    }


def audit_worker(model, *, depth, capacity):
    layers = model.model.layers
    if model.model.total_ut_steps != depth or len(layers) != OURO_LAYERS:
        raise ValueError(f"Expected Ouro with {OURO_LAYERS} layers at depth {depth}.")
    shapes = {"q_down": (depth, capacity, PROJECTION_WIDTH), "q_up": (depth, PROJECTION_WIDTH, capacity),
              "v_down": (depth, capacity, PROJECTION_WIDTH), "v_up": (depth, PROJECTION_WIDTH, capacity)}
    expected = shapes if capacity else {}
    for index, layer in enumerate(layers):
        observed = {name: tuple(buffer.shape) for name, buffer in layer.self_attn.named_buffers(recurse=False)
                    if name in shapes}
        if observed != expected:
            raise ValueError(f"Unexpected vLLM Q/V correction buffers in Ouro layer {index} at depth {depth}.")


def vllm_readouts(config, depth, states, prompts, tasks, capacity):
    backend = VLLMBackend(config, depth, tasks)
    backend.engine.apply_model(partial(audit_worker, depth=depth, capacity=capacity))
    sampling = backend.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    requests = [{"prompt_token_ids": sequence} for sequence, _ in prompts]
    readouts = {}
    for name, weights in [*states.items(), ("reloaded", states["last"])]:
        backend.restore(weights)
        outputs = backend.engine.generate(requests, sampling, use_tqdm=False)
        probabilities = []
        for output, (sequence, targets) in zip(outputs, prompts, strict=True):
            if output.prompt_token_ids != sequence:
                raise ValueError("vLLM changed the preflight prompt token IDs.")
            positions = output.prompt_logprobs[-len(targets):]
            probabilities.extend(entry[token].logprob for entry, token in zip(positions, targets, strict=True))
        readouts[name] = probabilities
    return readouts


def readout_metrics(depth, prompts, expected, actual):
    errors = {name: READOUTS.max_error(actual[name], values) for name, values in expected.items()}
    errors["reloaded"] = READOUTS.max_error(actual["reloaded"], expected["last"])
    stage_change = READOUTS.max_error(actual["last"], actual["first"])
    reload_error = READOUTS.max_error(actual["last"], actual["reloaded"])
    if max(errors.values()) > .5 or stage_change < .005 or reload_error > .05:
        raise ValueError(f"Unexpected log-probability readout at depth {depth}. "
                         f"{errors=}, {stage_change=}, {reload_error=}.")
    return {
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": errors, "reload_max_logprob_error": reload_error,
        "different_stage_max_logprob_change": stage_change,
    }


def ablation_names(depth):
    return {band: f"without_band_{band}" for band in DEPTHS if band in (depth, depth + 1)}


def band_metrics(depth, ablations, expected, actual):
    observed, reference = (
        {str(band): READOUTS.max_error(readouts["last"], readouts[name]) for band, name in ablations.items()}
        for readouts in (actual, expected)
    )
    if not all(change >= .005 if int(band) == depth else change <= 1e-5
               for changes in (observed, reference) for band, change in changes.items()):
        raise ValueError(f"Unexpected hard-band ablation at depth {depth}. {observed=}, {reference=}.")
    return {"band_ablation_max_logprob_changes": observed, "hf_band_ablation_max_logprob_changes": reference}


def compare_readouts(config, depth, states, tasks, capacity, ablations=None):
    if loop_correction_rank(config, tasks) != capacity:
        raise ValueError(f"Expected rank {capacity} per-projection correction capacity for {config.method}.")
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = READOUTS.transformer_readouts(config, depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = vllm_readouts(config, depth, states, prompts, tasks, capacity)
    metrics = readout_metrics(depth, prompts, expected, actual)
    if ablations:
        metrics.update(band_metrics(depth, ablations, expected, actual))
    return metrics | {"status": "passed", "depth": depth, "rank_capacity_per_projection": capacity,
                      "transformers_reference_sdpa_kernel": "MATH"}


def evaluate_canary(formal, proof, depth, identity):
    proof_digest = dataset_hash(proof)
    receipt = _read_json(proof)
    frozen_digest = dataset_hash(Path(formal.frozen_reference))
    if (receipt.get("status") != "passed" or receipt.get("frozen_reference_sha256") != frozen_digest
            or any(receipt.get(key) != value for key, value in identity.items())):
        raise ValueError("Use the passed four-depth rank-8 training canary.")
    config = RANK32.canary_config(formal, proof)
    digests = receipt["stage_checkpoint_sha256"]
    if digests.keys() != {str(stage) for stage in STAGES}:
        raise ValueError("The training proof must cover all three canary checkpoints.")
    require_digest(Path(config.run_dir) / "stage-2.pt", digests["2"])
    states = {name: RANK32.read_checkpoint(config, stage, digests[str(stage)])
              for name, stage in (("first", STAGES[0]), ("last", STAGES[-1]))}
    ablations = ablation_names(depth)
    states.update({name: without_band(states["last"], band) for band, name in ablations.items()})
    metrics = compare_readouts(formal, depth, states, len(ORDERS["trace"][formal.order]), HARD_CAPACITY, ablations)
    return identity | metrics | {"training_proof_sha256": proof_digest, "stage_checkpoint_sha256": digests,
                                 "frozen_reference_sha256": frozen_digest}


def audit_static_checkpoints(states):
    for name, stage in (("last", STATIC_STAGES[-1]), ("first", STATIC_STAGES[0])):
        bank = states[name]
        if bank.keys() != PROJECTIONS:
            raise ValueError(f"Expected all 48 Ouro Q/V projections at static stage {stage}.")
        for projection, layer in bank.items():
            if layer.keys() != {"updates", "subspace"} or len(layer["updates"]) != stage:
                raise ValueError(f"Expected committed static InfLoRA updates at stage {stage} in {projection}.")
            for a, b in layer["updates"]:
                if (a.shape != (RANK, PROJECTION_WIDTH) or b.shape != (PROJECTION_WIDTH, RANK)
                        or not frozen_finite((a, b))):
                    raise ValueError(f"Expected eight frozen InfLoRA input directions at stage {stage} in {projection}.")
            if name == "first":
                terminal = states["last"][projection]["updates"][0]
                if any(not torch.equal(old, final) for old, final in zip(layer["updates"][0], terminal, strict=True)):
                    raise ValueError(f"Historical static InfLoRA factors changed in {projection}.")


def read_static_checkpoints(config):
    replay_path = Path(config.run_dir) / "replay.json"
    replay_digest = dataset_hash(replay_path)
    deferred = _Run(config)
    require_digest(replay_path, replay_digest)
    if deferred.replay is None or list(deferred.order) != list(ORDERS["trace"][config.order]):
        raise ValueError("Use the archived original eight-task static InfLoRA replay.")
    states, digests = {}, {}
    for name, stage in zip(("first", "last"), STATIC_STAGES, strict=True):
        path = deferred.checkpoint(stage)
        digests[str(stage)] = deferred.checkpoint_hash(stage)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        deferred.check_protocol(checkpoint, path, checkpoint=True)
        if checkpoint.get("done") != stage:
            raise ValueError(f"Expected the completed static stage {stage} at {path}.")
        states[name] = checkpoint["bank"]
    audit_static_checkpoints(states)
    return states, digests, replay_digest


def evaluate_static(config, depth, identity):
    states, digests, replay_digest = read_static_checkpoints(config)
    metrics = compare_readouts(config, depth, states, len(ORDERS["trace"][config.order]), STATIC_CAPACITY)
    return identity | metrics | {"replay_sha256": replay_digest, "stage_checkpoint_sha256": digests,
                                 "static_update_rank": RANK}


def validate_recipe(config, command):
    config.validate()
    method = "inflora" if command == "inflora" else "looplora_spectral"
    if (config.method != method or config.model != "ouro" or config.rank != RANK or config.order != "order1"
            or config.seed != 11 or config.stage_limit or config.max_length != 2048 or config.train_depth != 4
            or config.auxiliary_depth_weight != .2 or config.eval_backend != "vllm" or config.eval_split != "test"
            or config.eval_cap or not config.full_task_grid or tuple(config.depths) != DEPTHS
            or tuple(config.primary_depths) != DEPTHS):
        raise ValueError(f"Use the prepared order-1 rank-8 {method} recipe for all four readout depths.")
    if method == "looplora_spectral" and (config.spectral_gamma != 1. or tuple(config.spectral_fisher_depths) != DEPTHS):
        raise ValueError("Use hard routing and calibrate Fisher at all four depths.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train, evaluate, inflora = (commands.add_parser(command) for command in ("train", "evaluate", "inflora"))
    for command in (train, evaluate, inflora):
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    for command in (evaluate, inflora):
        command.add_argument("--depth", required=True, type=int, choices=DEPTHS)
    evaluate.add_argument("--proof", required=True, type=Path)
    args = parser.parse_args()
    formal = Config(**_read_json(args.config))
    validate_recipe(formal, args.command)
    identity = {"source_sha256": source_hash(), "manifest_sha256": dataset_hash(Path(formal.manifest)),
                "formal_config_sha256": dataset_hash(args.config), "rank": formal.rank}
    if args.command == "train":
        result = train_canary(formal, args.output, identity)
    elif args.command == "evaluate":
        result = evaluate_canary(formal, args.proof, args.depth, identity)
    else:
        result = evaluate_static(formal, args.depth, identity)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(args.output, result)
    event("spectral_fisher_all_depths_preflight", **result)


if __name__ == "__main__":
    main()
