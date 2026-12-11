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
    long = max(encode_split(backend, manifest, "MeetingBank", "train", 32, config.max_length),
               key=lambda example: len(example.ids))
    examples = short + [long]
    if method.uses_inflora:
        covariances, _ = bank.collect_inflora(examples, device=config.device, depth=config.train_depth, micro_batch=1)
        bank.start_task(config.rank, covariances=covariances)
        del covariances
    else:
        bank.start_task(config.rank)
    details = train_stage(bank, examples, device=config.device, depth=config.train_depth, seed=config.seed,
                          micro_batch=1, effective_batch=1, epochs=1, learning_rate=config.learning_rate,
                          strength=0., stage=1, sd_amplitude_lr=config.sd_amplitude_lr,
                          depth_gain_lr=config.depth_gain_lr)
    bank.finish_task()
    if method.depth_gain and max(abs(gain - 1.) for gain in details["depth_gains"]) < .0001:
        raise ValueError("The terminal loss did not change the learned loop gains.")
    return {"last": bank.export(), "initial": initial}, details, len(long.ids)


def preflight(config_path):
    config = Config(**_read_json(config_path))
    config.validate()
    if (config.eval_backend, config.train_depth, tuple(config.depths), config.auxiliary_depth_weight) != (
            "vllm", 4, (4,), 0.):
        raise ValueError("Use the prepared four-round vLLM configuration.")
    states, details, long_length = train_probe(config)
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
        "device": torch.cuda.get_device_name(), "training_updates": details["updates"],
        "training_target_tokens": details["tokens"], "training_loss": details["loss"],
        "trainable_parameters": details["trainable_parameters"],
        "long_training_example_tokens": long_length, "depth_gains": details.get("depth_gains"),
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
