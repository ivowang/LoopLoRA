"""Diagnose fixed spectral vLLM parity against two Transformers precisions."""

import argparse
from dataclasses import replace
from functools import partial
import gc
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from looplora.deferred import _Run
from looplora.run import Config, configuration_recipe, dataset_hash, source_hash, write_json
from looplora.vllm_backend import VLLMBackend


CRG = import_module("experiments.crg-algorithmic-seed11.preflight")
ABLATION = import_module("experiments.trace-crg-fisher234-rank8-ablation-seed11.runner")


def zero_correction(bank):
    return {name: {"all": part["all"] | {"branches": [
        branch | {"factors": branch["factors"] | {"sigma": torch.zeros_like(branch["factors"]["sigma"])}}
        for branch in part["all"]["branches"]
    ]}} for name, part in bank.items()}


@torch.inference_mode()
def check_worker_buffers(model, bank):
    comparisons = 0
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        for target, a, b in (("q_proj", attention.q_down, attention.q_up),
                             ("v_proj", attention.v_down, attention.v_up)):
            part = bank[f"core.{index}.{target}"]["all"]
            for depth in range(4):
                left, right = [], []
                for branch in part["branches"]:
                    factors = branch["factors"]
                    if branch["gamma"] == 0.:
                        left.append(factors["a"])
                        right.append(factors["b"] * (factors["sigma"] / 4))
                    else:
                        band = 3 - depth if part.get("reverse_bands") else depth
                        bounds = slice(2 * band, 2 * (band + 1))
                        left.append(factors["a"][bounds])
                        right.append(factors["b"][:, bounds] * factors["sigma"][bounds])
                expected_a = torch.cat(left).to(a)
                expected_b = torch.cat(right, dim=1).to(b)
                rank = expected_a.shape[0]
                if (not torch.equal(a[depth, :rank], expected_a) or not torch.equal(b[depth, :, :rank], expected_b)
                        or torch.count_nonzero(a[depth, rank:]) or torch.count_nonzero(b[depth, :, rank:])):
                    raise ValueError(f"Wrong fixed spectral factors in the live vLLM worker at {index}/{target}/{depth}.")
                comparisons += 1
    return comparisons


def logprobs(engine, prompts, single=False):
    requests = [{"prompt_token_ids": sequence} for sequence, _ in prompts]
    sampling = engine.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    batches = [[request] for request in requests] if single else [requests]
    outputs = [item for batch in batches for item in engine.engine.generate(batch, sampling, use_tqdm=False)]
    if any(output.prompt_token_ids != sequence for output, (sequence, _) in zip(outputs, prompts, strict=True)):
        raise ValueError("vLLM changed a diagnostic token sequence.")
    return [entry[token].logprob for output, (sequence, tokens) in zip(outputs, prompts, strict=True)
            for entry, token in zip(output.prompt_logprobs[-len(tokens):], tokens, strict=True)]


def errors(left, right):
    rows = [abs(a - b) for a, b in zip(left, right, strict=True)]
    return {"max": max(rows), "mean": mean(rows), "per_token": rows}


def seal_math_parity(canary, diagnostic, formal_path, proof):
    formal = Config(**ABLATION.read(formal_path))
    config = replace(formal, run_dir=str(canary), stage_limit=2, epochs=1, train_cap=32,
                     calibration_cap=8, micro_batch=8, effective_batch=8, eval_split="dev",
                     eval_cap=8, frozen_reference=str(canary / "frozen-reference.json"))
    if json.loads(json.dumps(configuration_recipe(config))) != ABLATION.read(canary / "config.json"):
        raise ValueError("The saved diagnostic was not trained with this recipe.")
    record = ABLATION.read(diagnostic)
    source = source_hash()
    if (record["source_sha256"] != source or any(dataset_hash(canary / f"stage-{stage}.pt") != expected
                                                for stage, expected in record["checkpoint_sha256"].items())
            or any(row["validated_projection_loops"] != [192] for row in record["states"].values())):
        raise ValueError("Parity lacks verified worker tensors and matching checkpoints.")
    training = ABLATION.read(canary / "training.json")
    updates = sum(row["updates"] for row in training["steps"].values())
    error = max(record["states"][stage]["hf_math_bf16_to_vllm"]["max"] for stage in ("first", "last"))
    roundtrip = record["roundtrip"]["max"]
    change = record["stage_change"]["max"]
    if not all(map(isfinite, (error, roundtrip, change))) or error > .5 or roundtrip > .05 or change < .005:
        raise ValueError(f"Math-SDPA parity did not clear the base thresholds: {error=}, {roundtrip=}, {change=}.")
    if updates != 8 or training["done"] != 2:
        raise ValueError("Unexpected training budget in the canary.")
    write_json(proof, {"status": "passed", "method": formal.method, "depth": 4, "source_sha256": source,
                       "config_sha256": dataset_hash(formal_path), "training_updates": updates,
                       "backend_max_logprob_error": error, "roundtrip_max_logprob_error": roundtrip,
                       "stage_max_logprob_change": change, "reference": "Transformers BF16 math SDPA",
                       "diagnostic_sha256": dataset_hash(diagnostic)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formal", type=Path)
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    if args.proof is not None:
        if args.formal is None:
            parser.error("--proof requires --formal")
        seal_math_parity(args.canary, args.output, args.formal, args.proof)
        return
    config = Config(**ABLATION.read(args.canary / "config.json"))
    if config.spectral_gamma not in (0., 1.) or config.rank != 8 or config.train_depth != 4:
        raise ValueError("Use the fixed rank-8 canary checkpoints.")
    run = _Run(config)
    last = CRG.replay.checkpoint_bank(run, 2)
    states = {"zero": zero_correction(last), "first": CRG.replay.checkpoint_bank(run, 1), "last": last}
    prompts, bf16 = CRG.transformer_readouts(config, states)
    gc.collect()
    torch.cuda.empty_cache()
    with sdpa_kernel(SDPBackend.MATH):
        math_prompts, math_bf16 = CRG.transformer_readouts(config, states)
    gc.collect()
    torch.cuda.empty_cache()
    precise_prompts, fp32 = CRG.transformer_readouts(replace(config, dtype="float32"), states)
    if precise_prompts != prompts or math_prompts != prompts:
        raise ValueError("The precision comparison changed tokenized prompts.")
    gc.collect()
    torch.cuda.empty_cache()
    engine = VLLMBackend(config, 4, tasks=10)
    results, vllm = {}, {}
    for label, bank in states.items():
        engine.restore(bank)
        checked = engine.engine.apply_model(partial(check_worker_buffers, bank=bank))
        batched = logprobs(engine, prompts)
        singleton = logprobs(engine, prompts, single=True)
        vllm[label] = batched
        results[label] = {"validated_projection_loops": checked, "hf_bf16_to_vllm": errors(bf16[label], batched),
                          "hf_math_bf16_to_vllm": errors(math_bf16[label], batched),
                          "hf_fp32_to_vllm": errors(fp32[label], batched),
                          "hf_bf16_to_hf_fp32": errors(bf16[label], fp32[label]),
                          "vllm_batch_to_single": errors(batched, singleton)}
    def changes(values, label):
        return [a - b for a, b in zip(values[label], values["zero"], strict=True)]

    for label in ("first", "last"):
        results[label]["hf_fp32_to_vllm_adapter_effect"] = errors(changes(fp32, label), changes(vllm, label))
    engine.restore(last)
    roundtrip = errors(vllm["last"], logprobs(engine, prompts))
    write_json(args.output, {"states": results, "source_sha256": source_hash(), "roundtrip": roundtrip,
                             "stage_change": errors(vllm["last"], vllm["first"]),
                             "probe_targets": [len(tokens) for _, tokens in prompts],
                             "checkpoint_sha256": {str(stage): dataset_hash(run.checkpoint(stage)) for stage in (1, 2)}})


if __name__ == "__main__":
    main()
