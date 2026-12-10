"""Check Ouro checkpoint restoration and log probabilities at one inference depth."""

import argparse
from functools import partial
import gc
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "fisher234": ("trace-spectral-fisher-depths-seed11",
                  "54b15efcce0c10f2edd73237008280dda94c3b383eb8d890a67a024b4744a3ee"),
    "inflora": ("trace-order1-seed11",
                "ea25bef54fc4aca3efb12163b61f736560f7e1c1eb645fa8d9ed23558b1cb513"),
}
METHODS = {"fisher234": "looplora_spectral", "inflora": "inflora"}
MODEL_WEIGHTS_SHA256 = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
MODEL_IMPLEMENTATION_SHA256 = "9f1556bdab691d6d4779717054607ddddb79e4e7c1928c011f1b356fd09b78ef"
DEPTHS = tuple(range(1, 9))
TRAIN_DEPTH = 4
RANK = 8
FISHER_DEPTHS = (2, 3, 4)
STAGES = {"first": "1", "last": "8"}
RELOADED = "reloaded"
ABLATED = "without_trained_bands"
LAYERS = 24
WIDTH = 2048
TARGETS = ("q_proj", "v_proj")
PROJECTIONS = {f"core.{index}.{target}" for index in range(LAYERS) for target in TARGETS}
CAPACITY = {"fisher234": RANK // TRAIN_DEPTH * int(STAGES["last"]), "inflora": 0}

# Preserve the four-depth preflight limits. BF16 kernel differences accumulate
# across Ouro loops, while repeated vLLM restores should agree more closely.
HF_ERROR_LIMIT = .5
RELOAD_ERROR_LIMIT = .05
MIN_READOUT_CHANGE = .005


def locked_json(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}.")
    return json.loads(data)


def archived_source(method, manifest_digest):
    name, archive_digest = ARCHIVES[method]
    root = EXPERIMENTS / name
    archive = locked_json(root / "artifacts.json", archive_digest)
    if method == "fisher234":
        recipe_path = "reference/train/order1/fisher234/config.json"
        recipe_digest = archive["files"][recipe_path]
        checkpoints = archive["checkpoints"]["order1"]["fisher234"]
        source_manifest = archive["manifest_sha256"]
    else:
        recipe_path = "configs/inflora.json"
        entry = archive["methods"]["inflora"]
        recipe_digest, checkpoints = entry["config_sha256"], entry["stages"]
        source_manifest = archive["data_manifest_sha256"]
    if manifest_digest != source_manifest:
        raise ValueError("The preflight requires the archived TRACE seed-11 manifest.")
    recipe = locked_json(root / recipe_path, recipe_digest)
    paths = {stage: str(Path(recipe["run_dir"]) / f"stage-{stage}.pt") for stage in STAGES.values()}
    for stage, path in paths.items():
        entry = checkpoints[stage]
        if entry.get("path", str(Path(recipe["run_dir"]) / entry.get("file", ""))) != path:
            raise ValueError(f"Unexpected source checkpoint path for stage {stage}.")
    return recipe, {
        "source_checkpoint_archive_sha256": archive_digest,
        "source_checkpoint_config_sha256": recipe_digest,
        "source_checkpoint_paths": paths,
        "stage_checkpoint_sha256": {stage: checkpoints[stage]["sha256"] for stage in paths},
        "model_implementation_sha256": MODEL_IMPLEMENTATION_SHA256,
        "model_weights_sha256": MODEL_WEIGHTS_SHA256,
    }


def in_range(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def validate_proof(proof, method, depth, identity):
    """Verify a receipt using the authenticated source metadata, without Torch."""
    if type(depth) is not int or depth not in DEPTHS or method not in METHODS:
        raise ValueError("Invalid preflight method or inference depth.")
    _, provenance = archived_source(method, identity["manifest_sha256"])
    expected = identity | provenance | {
        "method": method, "depth": depth, "rank": RANK, "status": "passed",
        "rank_capacity_per_projection": CAPACITY[method], "vllm_loop_count": depth,
        "transformers_reference_sdpa_kernel": "MATH", "prompt_count": 4, "target_count": 12,
    }
    if any(type(proof.get(key)) is not type(value) or proof[key] != value for key, value in expected.items()):
        raise ValueError(f"Invalid {method} preflight identity or coverage at depth {depth}.")
    states = {*STAGES, RELOADED} | ({ABLATED} if method == "fisher234" else set())
    errors = proof.get("hf_max_logprob_errors")
    if (not isinstance(errors, dict) or errors.keys() != states
            or any(not in_range(value, 0., HF_ERROR_LIMIT) for value in errors.values())
            or not in_range(proof.get("reload_max_logprob_error"), 0., RELOAD_ERROR_LIMIT)
            or not in_range(proof.get("different_stage_max_logprob_change"), MIN_READOUT_CHANGE, float("inf"))):
        raise ValueError(f"Unexpected {method} log-probability readout at depth {depth}.")
    if method == "fisher234":
        zero_loops = proof.get("zero_correction_loops")
        if (zero_loops != list(range(TRAIN_DEPTH + 1, depth + 1)) or any(type(step) is not int for step in zero_loops)
                or any(not in_range(proof.get(key), MIN_READOUT_CHANGE, float("inf")) for key in
                       ("band_ablation_max_logprob_change", "hf_band_ablation_max_logprob_change"))):
            raise ValueError(f"Unexpected spectral continuation or ablation at depth {depth}.")
    else:
        counts = proof.get("shared_projection_change_counts")
        if (not isinstance(counts, dict) or counts.keys() != states
                or any(type(value) is not int or value != len(PROJECTIONS) for value in counts.values())):
            raise ValueError(f"Expected shared static updates in all Q/V projections at depth {depth}.")


def validate_recipe(config, source, method):
    from looplora.deferred import matching_settings
    from looplora.reproduce import saved_settings

    config.validate()
    if (config.method != METHODS[method] or config.model != "ouro" or config.rank != RANK
            or config.order != "order1" or config.seed != 11 or config.stage_limit or config.train_depth != TRAIN_DEPTH
            or config.auxiliary_depth_weight != .2 or config.dtype != "bfloat16" or config.max_length != 2048
            or config.eval_backend != "vllm" or config.eval_split != "test" or config.eval_cap
            or not config.full_task_grid or tuple(config.depths) != DEPTHS or tuple(config.primary_depths) != DEPTHS
            or not matching_settings(saved_settings(config), saved_settings(source), different_depths=True)):
        raise ValueError(f"Use the prepared eight-depth rank-{RANK} {method} recipe for order1.")
    if method == "fisher234" and (config.spectral_gamma != 1. or tuple(config.spectral_fisher_depths) != FISHER_DEPTHS):
        raise ValueError("Expected hard rank-8 spectral training and Fisher at depths 2, 3 and 4.")


def load_stages(source, provenance, manifest_digest):
    import torch

    from looplora.reproduce import require_digest, saved_settings
    from looplora.run import signature_for_evaluation

    config = saved_settings(source)
    evaluation = signature_for_evaluation(source, manifest_digest)
    states = {}
    for name, stage in STAGES.items():
        path = require_digest(Path(provenance["source_checkpoint_paths"][stage]),
                              provenance["stage_checkpoint_sha256"][stage])
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint["done"] != int(stage) or checkpoint["config"] != config
                or checkpoint["evaluation"] != evaluation or checkpoint["bank"].keys() != PROJECTIONS):
            raise ValueError(f"Unexpected completed stage or projection inventory at {path}.")
        states[name] = checkpoint["bank"]
    return states


def audit_bank(states, method):
    for name, stage in STAGES.items():
        for projection, state in states[name].items():
            if method == "inflora":
                updates = state["updates"]
                valid = state.keys() == {"updates", "subspace"} and len(updates) == int(stage)
            else:
                part = state["all"]
                branches = part["branches"]
                valid = (state.keys() == {"all"} and not part["active"] and part["depth"] == TRAIN_DEPTH
                         and part["order"] == "descending" and part.get("routing", "fixed") == "fixed"
                         and len(branches) == len(part["history"]) == int(stage)
                         and all(branch["spectral"] is True and branch["gamma"] == 1.
                                 and branch.get("rank_budget", RANK) == RANK and "input_basis" not in branch
                                 and branch["factors"]["sigma"].shape == (RANK,) for branch in branches))
                updates = [(branch["factors"]["a"], branch["factors"]["b"]) for branch in branches]
            if not valid or any(a.shape != (RANK, WIDTH) or b.shape != (WIDTH, RANK) for a, b in updates):
                raise ValueError(f"Unexpected committed rank-{RANK} {method} factors at stage {stage} in {projection}.")


def without_trained_bands(bank):
    return {name: {"all": layer["all"] | {"branches": [], "history": []}} for name, layer in bank.items()}


def shared_projection_changes(layers, weights):
    import torch
    from safetensors import safe_open

    count = 0
    with safe_open(weights, framework="pt", device="cpu") as original, torch.inference_mode():
        for index, layer in enumerate(layers):
            attention = layer.self_attn
            q, _, v = attention.qkv_proj.weight.split((attention.q_size, attention.kv_size, attention.kv_size))
            for target, restored in zip(TARGETS, (q, v), strict=True):
                base = original.get_tensor(f"model.layers.{index}.self_attn.{target}.weight").to(restored)
                count += int(not torch.equal(base, restored))
    return count


def audit_worker(model, *, depth, method, ablated, weights):
    import torch

    loop_count, layers = model.model.total_ut_steps, model.model.layers
    if loop_count != depth or len(layers) != LAYERS:
        raise ValueError(f"Expected Ouro with {LAYERS} layers and {depth} recurrence loops.")
    capacity = CAPACITY[method]
    shape = {"q_down": (depth, capacity, WIDTH), "q_up": (depth, WIDTH, capacity),
             "v_down": (depth, capacity, WIDTH), "v_up": (depth, WIDTH, capacity)}
    expected = shape if capacity else {}
    nonzero = []
    for index, layer in enumerate(layers):
        attention = layer.self_attn
        cache_names = [entry.layer_name for entry in attention.attn]
        expected_names = [f"model.layers.{step * LAYERS + index}.self_attn.attn" for step in range(depth)]
        if cache_names != expected_names:
            raise ValueError(f"Unexpected vLLM attention loop inventory in Ouro layer {index}.")
        buffers = {name: value for name, value in attention.named_buffers(recurse=False) if name in shape}
        if {name: tuple(value.shape) for name, value in buffers.items()} != expected:
            raise ValueError(f"Unexpected vLLM Q/V correction buffers in Ouro layer {index} at depth {depth}.")
        nonzero.extend(torch.count_nonzero(value, dim=(1, 2)) for value in buffers.values())

    if not capacity:
        changes = shared_projection_changes(layers, weights)
        if changes != len(PROJECTIONS):
            raise ValueError(f"Expected all shared InfLoRA Q/V projections to change at depth {depth}, got {changes}.")
        return {"vllm_loop_count": loop_count, "shared_projection_change_count": changes}
    counts = torch.stack(nonzero).sum(dim=0).tolist()
    zero_loops = [step for step, count in enumerate(counts, start=1) if count == 0]
    expected_zeros = list(range(1 if ablated else TRAIN_DEPTH + 1, depth + 1))
    if zero_loops != expected_zeros:
        raise ValueError(f"Unexpected nonzero spectral correction buffers at depth {depth}. {zero_loops=}.")
    return {"vllm_loop_count": loop_count, "zero_correction_loops": zero_loops}


def worker_readouts(config, method, depth, states, prompts):
    from looplora.data import ORDERS
    from looplora.vllm_backend import VLLMBackend, loop_correction_rank

    tasks = len(ORDERS["trace"][config.order])
    if loop_correction_rank(config, tasks) != CAPACITY[method]:
        raise ValueError(f"Expected rank {CAPACITY[method]} per-projection correction capacity for {method}.")
    backend = VLLMBackend(config, depth, tasks)
    sampling = backend.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    requests = [{"prompt_token_ids": sequence} for sequence, _ in prompts]
    # Reload stage 8 from a different restored state.
    names = ["last", "first"] + ([ABLATED] if method == "fisher234" else []) + [RELOADED]
    readouts, audits = {}, {}
    for name in names:
        backend.restore(states["last" if name == RELOADED else name])
        audits[name], = backend.engine.apply_model(partial(
            audit_worker, depth=depth, method=method, ablated=name == ABLATED, weights=backend.weights,
        ))
        outputs = backend.engine.generate(requests, sampling, use_tqdm=False)
        probabilities = []
        for output, (sequence, targets) in zip(outputs, prompts, strict=True):
            if output.prompt_token_ids != sequence:
                raise ValueError("vLLM changed the preflight prompt token IDs.")
            positions = output.prompt_logprobs[-len(targets):]
            probabilities.extend(entry[token].logprob for entry, token in zip(positions, targets, strict=True))
        readouts[name] = probabilities
    return readouts, audits


def compare_readouts(config, method, depth, states):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    reference = import_module("experiments.trace-spectral-vllm-seed11.preflight")
    if method == "fisher234":
        states = states | {ABLATED: without_trained_bands(states["last"])}
    # Math SDPA avoids differences from Transformers' fused attention kernel.
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = reference.transformer_readouts(config, depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual, audits = worker_readouts(config, method, depth, states, prompts)
    max_error = reference.max_error
    metrics = {
        "transformers_reference_sdpa_kernel": "MATH", "rank_capacity_per_projection": CAPACITY[method],
        "vllm_loop_count": audits["last"]["vllm_loop_count"],
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": {name: max_error(values, expected["last" if name == RELOADED else name])
                                  for name, values in actual.items()},
        "reload_max_logprob_error": max_error(actual["last"], actual[RELOADED]),
        "different_stage_max_logprob_change": max_error(actual["last"], actual["first"]),
    }
    if method == "fisher234":
        return metrics | {
            "zero_correction_loops": audits["last"]["zero_correction_loops"],
            "band_ablation_max_logprob_change": max_error(actual["last"], actual[ABLATED]),
            "hf_band_ablation_max_logprob_change": max_error(expected["last"], expected[ABLATED]),
        }
    return metrics | {"shared_projection_change_counts": {
        name: audit["shared_projection_change_count"] for name, audit in audits.items()
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--depth", required=True, type=int, choices=DEPTHS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from looplora.backends import ouro_snapshot
    from looplora.deferred import _snapshot_implementation
    from looplora.reproduce import require_digest, write_if_unset
    from looplora.run import Config, dataset_hash, event, source_hash

    data = args.config.read_bytes()
    config = Config(**json.loads(data))
    identity = {"formal_config_sha256": sha256(data).hexdigest(), "source_sha256": source_hash(),
                "manifest_sha256": dataset_hash(Path(config.manifest))}
    recipe, provenance = archived_source(args.method, identity["manifest_sha256"])
    source = Config(**recipe)
    validate_recipe(config, source, args.method)
    require_digest(ouro_snapshot(config.cache_dir) / "model.safetensors", MODEL_WEIGHTS_SHA256)
    if _snapshot_implementation(config) != MODEL_IMPLEMENTATION_SHA256:
        raise ValueError("Ouro snapshot implementation differs from the archived implementation.")
    states = load_stages(source, provenance, identity["manifest_sha256"])
    audit_bank(states, args.method)
    metrics = compare_readouts(config, args.method, args.depth, states)
    result = identity | provenance | metrics | {
        "method": args.method, "depth": args.depth, "rank": config.rank, "status": "passed",
    }
    try:
        validate_proof(result, args.method, args.depth, identity)
    except ValueError as error:
        raise ValueError(f"{error} Observed metrics {metrics}.") from error
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(args.output, result)
    event("trace_eight_depths_preflight", **result)


if __name__ == "__main__":
    main()
