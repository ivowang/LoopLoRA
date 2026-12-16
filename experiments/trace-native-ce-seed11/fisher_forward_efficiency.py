"""Compare direct and shared-forward Fisher observations on a sealed checkpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import patch

import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.deferred import _Run, _read_json
from looplora.fisher import RowSketch, score_gradients
from looplora.lora import LoRAAdapter, SharedFisherLoRAAdapter
from looplora.run import Config, dataset_hash, encode_split, event, verify_split_hash, write_json
from looplora.training import AdapterBank, METHODS, _autocast, pack_examples, target_logits

from . import inkling as study
from .training_efficiency import tensor_difference, tensors_sha256


@torch.no_grad()
def direct_score_gradients(bank, batch, readouts, generators, *, device, width):
    parts = bank.parts()
    records = []
    for readout, generator in zip(readouts, generators, strict=True):
        try:
            for part in parts:
                part.prepare_output_probe(width, generator=generator)
            records.append(score_gradients(bank, batch, [part.probe for part in parts],
                                           device=device, depth=readout, generator=generator))
        finally:
            for part in parts:
                part.clear_probe()
    return records


@torch.no_grad()
def grouped_score_gradients(bank, batch, readouts, generators, *, device, width):
    parts = bank.parts()
    if not parts or any(type(part) is not SharedFisherLoRAAdapter or part.probe is not None for part in parts):
        raise ValueError("Expected shared Fisher adapters without active probes.")
    groups = {}
    for index, (depth, generator) in enumerate(zip(readouts, generators, strict=True)):
        groups.setdefault(depth, []).append((index, generator))
    records = [None] * len(readouts)
    for depth, group in groups.items():
        probes_by_part = {part: [] for part in parts}
        for _, generator in group:
            for part in parts:
                try:
                    part.prepare_output_probe(width, generator=generator)
                    probes_by_part[part].append((part.probe, part.probe_outputs))
                finally:
                    part.clear_probe()

        def forward(part, x, step):
            result = LoRAAdapter.forward(part, x, step)
            for probe, output in probes_by_part[part]:
                result = result + F.linear(F.linear(x, probe.to(x.dtype)), output.to(x.dtype))
            return result

        with (torch.enable_grad(), bank.backend.calibration_context(),
              patch.object(SharedFisherLoRAAdapter, "forward", forward)):
            with _autocast(bank, device):
                logits, gold = target_logits(bank.backend, batch, depth)
            count = gold.numel()
            if not count:
                for index, _ in group:
                    records[index] = (), 0
                continue
            log_probs = F.log_softmax(logits.float(), dim=-1)
            probabilities = log_probs.detach().exp()
            for probe_index, (index, generator) in enumerate(group):
                sampled = torch.multinomial(probabilities, 1, generator=generator)
                score = log_probs.gather(1, sampled).sum()
                inputs = tuple(probes_by_part[part][probe_index][0] for part in parts)
                gradients = torch.autograd.grad(score, inputs, retain_graph=probe_index + 1 < len(group))
                records[index] = gradients, count
            # Release the readout tensors before constructing the next depth's graph.
            del logits, log_probs, probabilities, score
    return records


def summarize(observations, *, width, rank):
    """Apply the production row sketch to the ordered observations."""
    exemplar = next(gradients for batch in observations for gradients, count in batch if count)
    groups = {}
    for index, value in enumerate(exemplar):
        groups.setdefault((value.shape, value.device), []).append(index)
    sketches = {key: RowSketch(rank) for key in groups}
    for batch in observations:
        valid = [gradients for gradients, count in batch if count]
        if valid:
            for key, indices in groups.items():
                rows = torch.stack([torch.cat([gradients[i].float() for gradients in valid]) for i in indices])
                sketches[key].add(rows)
    scale = 1 / (width * sum(count for batch in observations for _, count in batch))
    return [tensor for sketch in sketches.values() for tensor in sketch.snapshot(scale)]


MODES = {"original": direct_score_gradients, "reuse-forward": grouped_score_gradients}


def synchronize():
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def digest(values):
    return tensors_sha256((str(index), value) for index, value in enumerate(values))


def trial(mode, bank, config, samples, seed):
    readouts = config.shared_fisher_readouts
    generators = [torch.Generator(device=config.device).manual_seed(seed + index) for index in range(len(readouts))]
    draws = {id(generator): [] for generator in generators}
    multinomial = torch.multinomial

    def record(probs, *args, **kwargs):
        token = multinomial(probs, *args, **kwargs)
        draws[id(kwargs["generator"])].append(token)
        return token

    synchronize()
    torch.cuda.empty_cache()
    for device in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device)
    start = monotonic()
    observations = []
    with patch.object(torch, "multinomial", record):
        for offset in range(0, len(samples), config.calibration_batch):
            batch = pack_examples(samples[offset:offset + config.calibration_batch], bank.backend.tokenizer.pad_token_id,
                                  config.device)
            observations.append(MODES[mode](bank, batch, readouts, generators, width=config.probe_width,
                                            device=config.device))
    summaries = summarize(observations, width=config.probe_width, rank=config.shared_fisher_rank)
    synchronize()
    elapsed = monotonic() - start
    allocated = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    reserved = [torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]
    sampled = [token for batch in zip(*draws.values(), strict=True) for token in batch]
    tensors = [value.detach().cpu() for row in observations for gradients, _ in row for value in gradients]
    gradients = [(str(index), value) for index, value in enumerate(tensors)]
    metrics = {"mode": mode, "seconds": elapsed, "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
               "observations": len(sampled), "target_tokens": sum(count for row in observations for _, count in row),
               "gradients_sha256": tensors_sha256(gradients), "summaries_sha256": digest(summaries),
               "sampled_tokens_sha256": digest(sampled), "rng_states_sha256": digest([g.get_state() for g in generators])}
    return metrics, gradients


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = Config(**_read_json(config_path))
    if (config.model != "inkling" or config.method != "shared_fisher_lora" or config.auxiliary_depth_weight
            or not config.activation_checkpointing or not 1 <= args.examples <= config.calibration_cap):
        parser.error("Expected an Inkling shared-Fisher native-CE configuration and a positive sample count.")
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(study.BASE.MODEL_SNAPSHOT)
    run = _Run(config)
    experiment = run.root.parent.parent
    if not 1 <= args.stage <= len(run.order) or args.output.exists() or run.root in args.output.resolve().parents:
        parser.error("Choose a committed training stage and a new output outside its trajectory.")
    task = run.order[args.stage - 1]
    receipt = study.prepared(experiment)
    study.check_preflight(experiment, receipt)
    study.verify_training(experiment, run.root.name, receipt)
    config_digest = dataset_hash(config_path)
    if config_digest != receipt["configs"][config_path.relative_to(experiment).as_posix()]:
        raise ValueError("The experiment receipt does not match the training configuration.")
    checkpoint_path = run.checkpoint(args.stage)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    run.check_protocol(checkpoint, checkpoint_path, checkpoint=True)
    if checkpoint.get("done") != args.stage:
        raise ValueError("Expected a checkpoint committed at the selected stage.")
    manifest = _read_json(run.manifest)
    verify_split_hash(run.manifest, manifest, task, "calibration")
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir,
                           checkpointing=config.activation_checkpointing)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    bank.restore(checkpoint["bank"])
    bank.backend.model.eval()
    bank.set_folded(False)
    samples = encode_split(backend, run.manifest, task, "calibration", args.examples, config.max_length)
    if len(samples) != args.examples:
        raise ValueError("The prescribed calibration sample count was not available.")
    seed = config.seed * 1009 + args.stage + 7
    order = ("original", "reuse-forward", "original", "reuse-forward", "reuse-forward", "original")
    records = []
    reference = None
    for index, mode in enumerate(order, 1):
        record, gradients = trial(mode, bank, config, samples, seed)
        if index == 3:
            reference = gradients
        if reference is not None:
            record["gradient_difference_from_trial_3"] = tensor_difference(reference, gradients)
        records.append(record)
        event("fisher_forward_trial", trial=index, **record)
    comparable = ("observations", "target_tokens", "gradients_sha256", "summaries_sha256", "sampled_tokens_sha256",
                  "rng_states_sha256")

    def matches_reference(row):
        return all(row[field] == records[2][field] for field in comparable)

    original_repeat = matches_reference(records[-1])
    candidate_match = all(matches_reference(row) for row in records[3:-1])
    result = {"model": config.model, "task": task, "stage_checkpoint": args.stage, "config_sha256": config_digest,
              "checkpoint_sha256": dataset_hash(checkpoint_path), "readouts": list(config.shared_fisher_readouts),
              "sample_lengths": [len(sample.ids) for sample in samples], "original_repeat_exact": original_repeat,
              "reuse_matches_reference": candidate_match,
              "trials": records,
              "median_seconds": {mode: median(r["seconds"] for r in records[2:] if r["mode"] == mode) for mode in MODES}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    if not original_repeat:
        raise ValueError(f"The original calibration differs between repeat trials. See {args.output}.")
    if not candidate_match:
        raise ValueError(f"The shared-forward trial changed calibration observations. See {args.output}.")


if __name__ == "__main__":
    main()
