"""Check the tied LoRA update on real Ouro and native vLLM before the full runs."""

import argparse
from dataclasses import replace
from functools import partial
import gc
from importlib import import_module
from math import isfinite
from pathlib import Path
import subprocess
import sys

from safetensors import safe_open
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from looplora.deferred import _Run, _read_json
from looplora.reproduce import write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, event, run, source_hash, write_json
from looplora.vllm_backend import VLLMBackend, loop_correction_rank


STUDY = import_module(f"experiments.{Path(__file__).resolve().parent.name}.runner")
TRACE = import_module("experiments.trace-spectral-vllm-seed11.preflight")
CRG = import_module("experiments.crg-algorithmic-seed11.preflight")


def verify_stage(run_state, stage, config):
    trained = TRACE.checkpoint_bank(run_state, stage)
    for name, layer in trained.items():
        part = layer["all"]
        if (len(part["branches"]) != stage or len(part["history"]) != stage
                or any(branch["a"].shape[0] != config.rank for branch in part["branches"])
                or any(columns.shape[1] != config.shared_fisher_rank for columns in part["history"])):
            raise ValueError(f"Unexpected shared LoRA checkpoint at stage {stage}, projection {name}.")
    return trained


@torch.inference_mode()
def verify_worker(model, *, bank, weights):
    names = set()
    if model.model.total_ut_steps != 4:
        raise ValueError("The native worker is expected to run at four loops.")
    with safe_open(weights, framework="pt", device="cpu") as base:
        for index, layer in enumerate(model.model.layers):
            attention = layer.self_attn
            if hasattr(attention, "q_down") or hasattr(attention, "v_down"):
                raise ValueError("The native worker has an unexpected per-loop adapter.")
            q, _, v = attention.qkv_proj.weight.split((attention.q_size, attention.kv_size, attention.kv_size), dim=0)
            for target, actual in (("q_proj", q), ("v_proj", v)):
                name = f"core.{index}.{target}"
                branches = bank[name]["all"]["branches"]
                a = torch.cat([branch["a"] for branch in branches]).to(actual.device)
                b = torch.cat([branch["b"] for branch in branches], dim=1).to(actual.device)
                original = base.get_tensor(f"model.layers.{index}.self_attn.{target}.weight").to(actual)
                expected = (original.float() + b @ a).to(actual)
                if not torch.equal(expected, actual):
                    raise ValueError(f"The native worker restored a different Q/V weight at {name}.")
                names.add(name)
    if names != bank.keys():
        raise ValueError("The native worker did not restore every adapted projection.")
    return len(names)


def native_readouts(config, states, prompts):
    engine = VLLMBackend(config, 4, tasks=2)
    sampling = engine.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    requests = [{"prompt_token_ids": ids} for ids, _ in prompts]
    values, checked = {}, {}
    for name, weights in [*states.items(), ("reloaded", states["last"])]:
        engine.restore(weights)
        checked[name] = engine.engine.apply_model(partial(verify_worker, bank=weights, weights=engine.weights))
        predictions = engine.engine.generate(requests, sampling, use_tqdm=False)
        logprobs = []
        for output, (sequence, tokens) in zip(predictions, prompts, strict=True):
            if output.prompt_token_ids != sequence:
                raise ValueError("vLLM changed the preflight prompt token IDs.")
            logprobs.extend(row[token].logprob for row, token in
                            zip(output.prompt_logprobs[-len(tokens):], tokens, strict=True))
        values[name] = logprobs
    return values, checked


def check(config_path, output):
    formal = Config(**_read_json(config_path))
    workspace = output.with_suffix("")
    workspace.mkdir(parents=True, exist_ok=True)
    reference = workspace / "frozen-reference.json"
    config = replace(formal, run_dir=str(workspace), stage_limit=2, epochs=1, train_cap=32,
                     calibration_cap=8, micro_batch=8, effective_batch=8, eval_split="dev",
                     eval_cap=8, panel_cap=0, frozen_reference=str(reference))
    probe_config = workspace / "config.json"
    write_if_unset(probe_config, configuration_recipe(config))
    if not reference.is_file():
        subprocess.run([sys.executable, "-m", "looplora.deferred", "frozen", "--config", str(probe_config),
                        "--depth", "4", "--output", str(reference)], check=True)
    progress = run(config)
    if progress["done"] != 2 or loop_correction_rank(config, 2) != 0:
        raise ValueError("Expected two committed stages and a static vLLM merge.")
    for stage, step in progress["steps"].items():
        STUDY.check_calibration(step, config, f"{workspace} stage {stage}")
    first_penalty = progress["steps"]["1"]["mean_weighted_regularizer"]
    second_penalty = progress["steps"]["2"]["mean_weighted_regularizer"]
    if first_penalty != 0 or not isfinite(second_penalty) or second_penalty <= 0:
        raise ValueError(f"The shared Fisher penalty was not exercised: {first_penalty=}, {second_penalty=}.")
    trained = _Run(config)
    states = {key: verify_stage(trained, stage, config) for key, stage in (("first", 1), ("last", 2))}
    gc.collect()
    torch.cuda.empty_cache()
    with sdpa_kernel(SDPBackend.MATH):
        if formal.order == "order1":
            prompts, expected = TRACE.transformer_readouts(config, 4, states)
        else:
            prompts, expected = CRG.transformer_readouts(config, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual, checked = native_readouts(config, states, prompts)
    error = max(TRACE.max_error(actual[name], values) for name, values in expected.items())
    roundtrip = TRACE.max_error(actual["last"], actual["reloaded"])
    change = TRACE.max_error(actual["last"], actual["first"])
    if error > .5 or roundtrip > .05 or change < .005:
        raise ValueError(f"Ouro vLLM parity failed for rank {config.rank}: {error=}, {roundtrip=}, {change=}.")
    return {"status": "passed", "method": config.method, "depth": 4, "rank": config.rank,
            "source_sha256": source_hash(), "config_sha256": dataset_hash(config_path),
            "loop_correction_rank": 0, "gpu": torch.cuda.get_device_name(),
            "transformers_reference_sdpa_kernel": "MATH", "checked_worker_projections": checked,
            "training_updates": sum(step["updates"] for step in progress["steps"].values()),
            "stage_2_weighted_penalty": second_penalty, "calibration": {
                stage: row["calibration"] for stage, row in progress["steps"].items()
            }, "backend_max_logprob_error": error, "roundtrip_max_logprob_error": roundtrip,
            "stage_max_logprob_change": change, "prompt_count": len(prompts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof = check(args.config, args.output)
    write_json(args.output, proof)
    event("shared_fisher_preflight", **proof)


if __name__ == "__main__":
    main()
