"""Exercise real Ouro training, history, and checkpoint loading before formal jobs."""

import argparse
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import torch

from looplora.backends import load_backend
from looplora.data import ORDERS
from looplora.loop_response_calibration import calibrate_response, initialize_response_atoms
from looplora.run import Config, dataset_hash, encode_split, event, source_hash, verify_split_hash, write_json
from looplora.training import AdapterBank, METHODS, batch_groups, microbatches, train_stage
from looplora.vllm_backend import VLLMBackend


def stress_batches(backend, manifest, data, config, task):
    for split in ("train", "calibration"):
        verify_split_hash(manifest, data, task, split)
    train = encode_split(backend, manifest, task, "train", config.train_cap, config.max_length)
    calibration = encode_split(backend, manifest, task, "calibration", config.calibration_cap, config.max_length)
    groups = []
    for order in ORDERS["trace"].values():
        rng = random.Random(config.seed * 1009 + order.index(task) + 1)
        for _ in range(config.epochs):
            groups.extend(batch_groups(train, config.effective_batch, rng))

    # MeetingBank stresses the hidden states. ScienceQA stresses the vocabulary readout.
    def load(batch):
        if task == "ScienceQA":
            return sum(len(row.target_ids) for row in batch)
        return len(batch) * max(len(row.ids) for row in batch)

    largest_train = max((batch for group in groups
                         for batch in microbatches(group, config.micro_batch, config.microbatch_tokens)), key=load)
    largest_calibration = max(microbatches(calibration, config.calibration_batch, config.microbatch_tokens), key=load)
    return largest_train, largest_calibration


@torch.inference_mode()
def hf_logprobs(backend, prompts, depth):
    probabilities = []
    for sequence, targets in prompts:
        ids = torch.tensor([sequence], device="cuda")
        states = backend.hidden(ids, torch.ones_like(ids), depth)
        count = len(targets)
        logits = backend.project(states[0, -count - 1:-1]).float()
        target_ids = ids[0, -count:, None]
        probabilities.append(logits.log_softmax(dim=-1).gather(1, target_ids).flatten().tolist())
    return probabilities


def train_probe(config):
    manifest = Path(config.manifest)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    tasks = ("MeetingBank", "ScienceQA")
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                           cache_dir=config.cache_dir, checkpointing=config.activation_checkpointing)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    collection = {"width": config.response_sketch_width, "device": config.device,
                  "depth": config.train_depth, "micro_batch": config.calibration_batch,
                  "microbatch_tokens": config.microbatch_tokens}
    summaries, prompts = [], []
    first_state = None
    for stage, task in enumerate(tasks, 1):
        train, calibration = stress_batches(backend, manifest, data, config, task)
        seed = config.seed * 1009 + stage
        directions, initialization = initialize_response_atoms(
            bank, calibration, rank=config.rank, seed=seed + 1,
            auxiliary_depth_weight=config.auxiliary_depth_weight, **collection)
        bank.start_task(config.rank, directions=directions)
        trained = train_stage(bank, train, device=config.device, depth=config.train_depth, seed=seed,
                              micro_batch=len(train), effective_batch=len(train), epochs=1, learning_rate=config.learning_rate,
                              strength=config.strength, stage=stage, microbatch_tokens=config.microbatch_tokens,
                              auxiliary_depth_weight=config.auxiliary_depth_weight,
                              response_budget=config.response_budget, response_radius=config.response_radius,
                              response_coefficient_lr=config.response_coefficient_lr)
        bank.finish_task()
        memory, sketch = calibrate_response(bank, calibration, seed=seed + 7, **collection)
        for part, entry in zip(bank.parts(), memory, strict=True):
            part.history.append(entry)
        if stage == 1:
            first_state = bank.export()
        example = calibration[-1]
        targets = example.target_ids[:4]
        cutoff = len(example.ids) - len(example.target_ids)
        prompt = example.ids[:cutoff] + targets
        prompts.append((prompt[-(config.max_length - 1):], targets))
        report = {"task": task, "longest_example": max(len(row.ids) for row in train),
                  "training": trained, "initialization": initialization, "calibration": sketch}
        summaries.append(report)
        event("response_preflight_stage", **report)
    state = bank.export()
    # Amplify only the scratch second branch so the engine check detects dropped round dependence.
    for layer in state.values():
        coefficients = layer["all"]["branches"][-1]["coefficients"]
        coefficients.copy_(torch.linspace(-.5, .5, 4)[:, None].expand_as(coefficients))
    bank.restore(state)
    bank.set_folded(True)
    expected = {depth: hf_logprobs(backend, prompts, depth) for depth in (2, 4)}
    return first_state, state, prompts, expected, summaries


def vllm_check(config, depth, payload):
    state, prompts = payload["state"], payload["prompts"]
    engine = VLLMBackend(config, depth, tasks=8)
    samples = engine.sampling_params(temperature=0., max_tokens=1, detokenize=False, prompt_logprobs=1)
    requests = [{"prompt_token_ids": sequence} for sequence, _ in prompts]

    def readout(weights):
        engine.restore(weights)
        outputs = engine.engine.generate(requests, samples, use_tqdm=False)
        if any(output.prompt_token_ids != sequence
               for output, (sequence, _) in zip(outputs, prompts, strict=True)):
            raise ValueError("vLLM changed the preflight prompt token IDs.")
        scores = [[entry[token].logprob for entry, token in zip(
            output.prompt_logprobs[-len(targets):], targets, strict=True)]
            for output, (_, targets) in zip(outputs, prompts, strict=True)]
        if any(not math.isfinite(value) for row in scores for value in row):
            raise ValueError("Nonfinite vLLM readout log probabilities.")
        return scores

    observed = readout(state)
    previous = readout(payload["first"])
    coefficients = [layer["all"]["branches"][-1]["coefficients"] for layer in state.values()]
    saved = [item.clone() for item in coefficients]
    for item in coefficients:
        item[2:].add_(.4)
    late = readout(state)
    for item, original in zip(coefficients, saved, strict=True):
        item.copy_(original)
    replay = readout(state)
    expected = payload["expected"][depth]
    if any(not math.isfinite(value) for row in expected for value in row):
        raise ValueError("Nonfinite Transformers readout log probabilities.")

    def max_error(a, b):
        return max(abs(x - y) for row, reference in zip(a, b, strict=True)
                   for x, y in zip(row, reference, strict=True))

    reference_error, replay_error = max_error(observed, expected), max_error(replay, observed)
    stage_change, late_change = max_error(previous, observed), max_error(late, observed)
    prefix_ok = late_change <= .05 if depth == 2 else late_change >= .005
    if reference_error > .5 or replay_error > .05 or stage_change < .005 or not prefix_ok:
        raise RuntimeError(f"Unexpected vLLM depth {depth} readout: {reference_error=}, "
                           f"{replay_error=}, {stage_change=}, {late_change=}.")
    return {"hf_max_logprob_error": reference_error, "reload_max_logprob_error": replay_error,
            "changed_stage_max_logprob_difference": stage_change,
            "late_only_max_logprob_difference": late_change}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker-payload", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--depth", type=int, choices=(2, 4), help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    config.validate()
    if config.method != "loop_response" or config.model != "ouro" or config.eval_backend != "vllm":
        parser.error("Use the free, joint Ouro/vLLM recipe for preflight.")
    if args.worker_payload is not None:
        if args.depth is None:
            parser.error("The vLLM worker requires a readout depth.")
        payload = torch.load(args.worker_payload, map_location="cpu", weights_only=True)
        write_json(args.output, vllm_check(config, args.depth, payload))
        return
    torch.manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats()
    first, state, prompts, expected, stages = train_probe(config)
    peak_bytes = torch.cuda.max_memory_allocated()
    gc.collect()
    torch.cuda.empty_cache()
    checked = {}
    # vLLM keeps a fixed-depth cache pool. Let the child exit before allocating the other pool.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        temporary = Path(temporary)
        payload = temporary / "probe.pt"
        torch.save({"first": first, "state": state, "prompts": prompts, "expected": expected}, payload)
        for depth in (2, 4):
            output = temporary / f"depth-{depth}.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--config", str(args.config),
                            "--output", str(output), "--worker-payload", str(payload), "--depth", str(depth)],
                           check=True)
            checked[str(depth)] = json.loads(output.read_text(encoding="utf-8"))
    receipt = {"status": "passed", "source_sha256": source_hash(),
               "manifest_sha256": dataset_hash(Path(config.manifest)), "device": torch.cuda.get_device_name(),
               "peak_torch_bytes": peak_bytes, "stages": stages, "vllm": checked}
    write_json(args.output, receipt)
    event("response_preflight_passed", vllm=checked)


if __name__ == "__main__":
    main()
