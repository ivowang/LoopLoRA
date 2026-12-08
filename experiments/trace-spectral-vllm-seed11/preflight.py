"""Verify that vLLM restores the original Ouro spectral checkpoints at the requested depth."""

import argparse
import gc
import json
from math import isfinite
from pathlib import Path

import torch

from looplora.backends import load_backend
from looplora.deferred import _Run
from looplora.run import Config, encode_split, event, source_hash, verify_split_hash, write_json
from looplora.training import AdapterBank, METHODS
from looplora.vllm_backend import VLLMBackend, loop_correction_rank


def checkpoint_bank(run, stage):
    path = run.checkpoint(stage)
    run.checkpoint_hash(stage)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    run.check_protocol(checkpoint, path, checkpoint=True)
    if checkpoint.get("done") != stage:
        raise ValueError(f"Expected a completed stage {stage} checkpoint at {path}.")
    return checkpoint["bank"]


def without_late_bands(bank):
    modified = {}
    for name, layer in bank.items():
        part = layer["all"]
        branches = []
        for branch in part["branches"]:
            factors = branch["factors"]
            sigma = factors["sigma"].clone()
            sigma[sigma.numel() // 2:].zero_()
            branches.append(branch | {"factors": factors | {"sigma": sigma}})
        modified[name] = layer | {"all": part | {"branches": branches}}
    return modified


@torch.inference_mode()
def transformer_readouts(config, depth, states):
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir)
    backend.model.eval()
    manifest = Path(config.manifest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    prompts = []
    for task in ("C-STANCE", "FOMC", "MeetingBank", "ScienceQA"):
        verify_split_hash(manifest, data, task, "calibration")
        example = encode_split(backend, manifest, task, "calibration", 1, config.max_length)[0]
        targets = example.target_ids[:4]
        sequence = example.ids[:-len(example.target_ids)] + targets
        prompts.append((sequence[-(config.max_length - 1):], targets))

    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life, config.continuation)
    readouts = {}
    for name, weights in states.items():
        bank.restore(weights)
        bank.set_folded(True)
        probabilities = []
        for sequence, targets in prompts:
            ids = torch.tensor([sequence], device=config.device)
            hidden = backend.hidden(ids, torch.ones_like(ids), depth)
            count = len(targets)
            logits = backend.project(hidden[0, -count - 1:-1]).float()
            probabilities.extend(logits.log_softmax(dim=-1).gather(1, ids[0, -count:, None]).flatten().tolist())
        readouts[name] = probabilities
    return prompts, readouts


def vllm_readouts(config, depth, states, prompts, task_count):
    engine = VLLMBackend(config, depth, tasks=task_count)
    sampling = engine.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    requests = [{"prompt_token_ids": sequence} for sequence, _ in prompts]
    readouts = {}
    for name, weights in [*states.items(), ("reloaded", states["last"])]:
        engine.restore(weights)
        outputs = engine.engine.generate(requests, sampling, use_tqdm=False)
        probabilities = []
        for output, (sequence, targets) in zip(outputs, prompts, strict=True):
            if output.prompt_token_ids != sequence:
                raise ValueError("vLLM changed the preflight prompt token IDs.")
            positions = output.prompt_logprobs[-len(targets):]
            probabilities.extend(entry[token].logprob for entry, token in zip(positions, targets, strict=True))
        readouts[name] = probabilities
    return readouts


def max_error(left, right):
    if any(not isfinite(value) for value in (*left, *right)):
        raise ValueError("Nonfinite log probabilities in the Ouro backend preflight.")
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=int, choices=(2, 4))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    recipe = args.root / "replay/order1/looplora/config.json"
    config = Config(**json.loads(recipe.read_text(encoding="utf-8")))
    run = _Run(config)
    if (config.method != "looplora_spectral" or config.spectral_gamma != 1. or config.eval_backend != "vllm"
            or run.replay is None or len(run.order) != 8):
        raise ValueError("Use the archived hard-spectral eight-task vLLM recipe for preflight.")
    states = {name: checkpoint_bank(run, stage) for name, stage in (("first", 1), ("last", len(run.order)))}
    states["early_bands"] = without_late_bands(states["last"])

    prompts, expected = transformer_readouts(config, args.depth, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = vllm_readouts(config, args.depth, states, prompts, len(run.order))
    reference_errors = {name: max_error(actual[name], values) for name, values in expected.items()}
    stage_change = max_error(actual["last"], actual["first"])
    reload_error = max_error(actual["last"], actual["reloaded"])
    late_change = max_error(actual["last"], actual["early_bands"])
    prefix_ok = late_change <= .05 if args.depth == 2 else late_change >= .005
    if max(reference_errors.values()) > .5 or reload_error > .05 or stage_change < .005 or not prefix_ok:
        raise ValueError(f"Unexpected spectral readout at depth {args.depth}: {reference_errors=}, "
                         f"{reload_error=}, {stage_change=}, {late_change=}.")
    result = {"status": "passed", "source_sha256": source_hash(), "depth": args.depth,
              "manifest_sha256": run.protocol["manifest_sha256"], "device": torch.cuda.get_device_name(),
              "rank_capacity_per_projection": loop_correction_rank(config, len(run.order)),
              "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
              "hf_max_logprob_errors": reference_errors, "reload_max_logprob_error": reload_error,
              "different_stage_max_logprob_change": stage_change, "late_bands_only_max_logprob_change": late_change}
    write_json(args.output, result)
    event("spectral_vllm_preflight", **result)


if __name__ == "__main__":
    main()
