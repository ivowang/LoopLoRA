"""Exercise real Ouro training and vLLM stage loading before formal CRG runs."""

import argparse
from dataclasses import replace
import gc
from importlib import import_module
from pathlib import Path
import subprocess
import sys

import torch

from looplora.backends import load_backend
from looplora.deferred import _Run, _read_json
from looplora.reproduce import write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, encode_split, event, run, source_hash, write_json
from looplora.training import AdapterBank, METHODS


replay = import_module("experiments.trace-spectral-vllm-seed11.preflight")


@torch.inference_mode()
def transformer_readouts(config, states):
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir)
    path = Path(config.manifest)
    examples = [encode_split(backend, path, task, "dev", 1, config.max_length)[0]
                for task in ("base_conversion", "binary_alternation", "jugs", "rotate_matrix")]
    prompts = [(item.ids[:-len(item.target_ids)] + item.target_ids[:4], item.target_ids[:4]) for item in examples]
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life, config.continuation)
    backend.model.eval()
    scores = {}
    for name, state in states.items():
        bank.restore(state)
        bank.set_folded(True)
        values = []
        for sequence, targets in prompts:
            ids = torch.tensor([sequence], device=config.device)
            hidden = backend.hidden(ids, torch.ones_like(ids), config.train_depth)
            count = len(targets)
            logits = backend.project(hidden[0, -count - 1:-1]).float()
            values.extend(logits.log_softmax(-1).gather(1, ids[0, -count:, None]).flatten().tolist())
        scores[name] = values
    return prompts, scores


def preflight(config_path, output):
    formal = Config(**_read_json(config_path))
    workspace = output.with_suffix("")
    workspace.mkdir(parents=True, exist_ok=True)
    reference = workspace / "frozen-reference.json"
    config = replace(formal, run_dir=str(workspace), stage_limit=2, epochs=1,
                     train_cap=32, calibration_cap=8, micro_batch=8, effective_batch=8,
                     eval_split="dev", eval_cap=8, frozen_reference=str(reference))
    probe_config = workspace / "config.json"
    write_if_unset(probe_config, configuration_recipe(config))
    if not reference.is_file():
        subprocess.run([sys.executable, "-m", "looplora.deferred", "frozen", "--config", str(probe_config),
                        "--depth", "4", "--output", str(reference)], check=True)
    progress = run(config)
    if progress["done"] != 2:
        raise ValueError(f"Preflight did not reach both stages for {formal.method}.")
    trained = _Run(config)
    states = {key: replay.checkpoint_bank(trained, stage) for key, stage in (("first", 1), ("last", 2))}
    gc.collect()
    torch.cuda.empty_cache()
    prompts, expected = transformer_readouts(config, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual = replay.vllm_readouts(config, 4, states, prompts, task_count=10)
    error = max(replay.max_error(actual[name], ref) for name, ref in expected.items())
    roundtrip = replay.max_error(actual["last"], actual["reloaded"])
    change = replay.max_error(actual["last"], actual["first"])
    if error > .5 or roundtrip > .05 or change < .005:
        raise ValueError(f"Ouro vLLM parity failed for {formal.method}: {error=}, {roundtrip=}, {change=}.")
    return {"status": "passed", "method": formal.method, "depth": 4, "source_sha256": source_hash(),
            "config_sha256": dataset_hash(config_path), "gpu": torch.cuda.get_device_name(),
            "training_updates": sum(step["updates"] for step in progress["steps"].values()),
            "backend_max_logprob_error": error, "roundtrip_max_logprob_error": roundtrip,
            "stage_max_logprob_change": change, "prompt_count": len(prompts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    proof = preflight(args.config, args.output)
    write_json(args.output, proof)
    event("crg_preflight", **proof)


if __name__ == "__main__":
    main()
