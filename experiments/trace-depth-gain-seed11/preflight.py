"""Check the four-loop optimizer, checkpoint restore and vLLM readout on real Ouro."""

import argparse
import gc
from importlib import import_module
from pathlib import Path

import torch

from looplora.backends import load_backend
from looplora.deferred import _read_json
from looplora.run import Config, dataset_hash, encode_split, event, source_hash, verify_split_hash, write_json
from looplora.training import AdapterBank, METHODS, train_stage
from looplora.vllm_backend import loop_correction_rank


replay = import_module("experiments.trace-spectral-vllm-seed11.preflight")


def train_probe(config):
    torch.manual_seed(config.seed)
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                           cache_dir=config.cache_dir, checkpointing=config.activation_checkpointing)
    method = METHODS[config.method]
    bank = AdapterBank(backend, method, config.train_depth, config.half_life, config.continuation)
    initial = bank.export()
    manifest = Path(config.manifest)
    data = _read_json(manifest)
    for task in ("C-STANCE", "MeetingBank"):
        verify_split_hash(manifest, data, task, "train")
    short = encode_split(backend, manifest, "C-STANCE", "train", 2, config.max_length)
    long_count = min(config.micro_batch, config.microbatch_tokens // config.max_length)
    long = sorted(encode_split(backend, manifest, "MeetingBank", "train", 32, config.max_length),
                  key=lambda example: len(example.ids), reverse=True)[:long_count]
    details = []
    for stage, (examples, micro, effective) in enumerate(
            ((short, 1, 1), (long, config.micro_batch, config.effective_batch)), start=1):
        if method.uses_inflora:
            covariances, _ = bank.collect_inflora(examples, device=config.device, depth=config.train_depth,
                                                  micro_batch=1)
            bank.start_task(config.rank, covariances=covariances)
            del covariances
        else:
            bank.start_task(config.rank)
        details.append(train_stage(
            bank, examples, device=config.device, depth=config.train_depth, seed=config.seed + stage,
            micro_batch=micro, effective_batch=effective, microbatch_tokens=config.microbatch_tokens,
            epochs=1, learning_rate=config.learning_rate, strength=0., stage=stage,
            sd_amplitude_lr=config.sd_amplitude_lr, depth_gain_lr=config.depth_gain_lr))
        bank.finish_task()
        if stage == 1:
            first = bank.export()
            if method.uses_inflora:
                covariances, _ = bank.collect_inflora(examples, device=config.device, depth=config.train_depth,
                                                      micro_batch=1)
                bank.update_inflora_memory(covariances, threshold=.95)
                del covariances
    if method.depth_gain and max(abs(gain - 1.) for gain in details[0]["depth_gains"]) < .0001:
        raise ValueError("The terminal loss did not change the learned loop gains.")
    return {"last": bank.export(), "initial": initial, "first": first}, details, len(long[0].ids)


def preflight(config_path):
    config = Config(**_read_json(config_path))
    config.validate()
    if (config.eval_backend, config.train_depth, tuple(config.depths), config.auxiliary_depth_weight) != (
            "vllm", 4, (4,), 0.):
        raise ValueError("Use the prepared four-round vLLM configuration.")
    torch.cuda.reset_peak_memory_stats()
    states, details, long_length = train_probe(config)
    training_peak_bytes = torch.cuda.max_memory_allocated()
    gc.collect()
    torch.cuda.empty_cache()
    prompts, expected = replay.transformer_readouts(config, 4, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = replay.vllm_readouts(config, 4, states, prompts, task_count=8)
    error = max(replay.max_error(actual[name], reference) for name, reference in expected.items())
    roundtrip = replay.max_error(actual["last"], actual["reloaded"])
    effect = replay.max_error(actual["last"], actual["initial"])
    if error > .5 or roundtrip > .05 or effect < .005:
        raise ValueError(f"Ouro vLLM mismatch for {config.method}. {error=}, {roundtrip=}, {effect=}")
    return {
        "status": "passed", "method": config.method, "depth": 4,
        "source_sha256": source_hash(), "config_sha256": dataset_hash(config_path),
        "device": torch.cuda.get_device_name(), "training_updates": sum(step["updates"] for step in details),
        "training_target_tokens": sum(step["tokens"] for step in details),
        "trainable_parameters": [step["trainable_parameters"] for step in details],
        "long_training_example_tokens": long_length, "long_batch_padded_tokens": details[-1]["padded_tokens"],
        "training_peak_bytes": training_peak_bytes,
        "depth_gains": [step.get("depth_gains") for step in details],
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "backend_max_logprob_error": error, "roundtrip_max_logprob_error": roundtrip,
        "trained_max_logprob_change": effect, "rank_capacity_per_projection": loop_correction_rank(config, 8),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = preflight(args.config)
    write_json(args.output, result)
    event("four_round_preflight", **result)


if __name__ == "__main__":
    main()
