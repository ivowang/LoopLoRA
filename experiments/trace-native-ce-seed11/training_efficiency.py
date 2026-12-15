"""Measure runtime-only training changes on a matched adapter update."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import median
from unittest.mock import patch
from weakref import ref

import torch

from looplora import deferred
from looplora.backends import load_backend
from looplora.run import Config, dataset_hash, encode_split, event, verify_split_hash, write_json
from looplora.shared_fisher import calibrate_shared
from looplora.training import AdapterBank, METHODS, train_stage


CONTROL_INPUTS = ("attention_mask", "relative_distance", "conv_mask", "position_ids")


class ControlCopies:
    """Share device copies of unchanged, non-differentiable decoder inputs."""

    def __init__(self):
        self.copies = {}
        self.bytes_reused = 0

    def copy(self, source, device, send):
        key = id(source), device
        previous = self.copies.get(key)
        if previous is not None:
            owner, version, copied, copied_version = previous
            if owner() is source and version == source._version and copied_version == copied._version:
                self.bytes_reused += source.numel() * source.element_size()
                return copied

        def discard(owner):
            current = self.copies.get(key)
            if current is not None and current[0] is owner:
                del self.copies[key]

        copied = send(source, device)
        self.copies[key] = ref(source, discard), source._version, copied, copied._version
        return copied


@contextmanager
def reuse_decoder_controls(copies):
    from accelerate import hooks

    original = hooks.send_to_device

    def send(value, device, non_blocking=False, skip_keys=None):
        if (isinstance(value, dict) and device is not None and not non_blocking
                and not torch.is_inference_mode_enabled()):
            skip = {skip_keys} if isinstance(skip_keys, str) else set(skip_keys or ())
            for key in CONTROL_INPUTS:
                tensor = value.get(key)
                if (key in skip or not isinstance(tensor, torch.Tensor) or not tensor.is_cuda
                        or tensor.requires_grad or tensor.is_inference()):
                    continue
                destination = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
                if destination.type == "cuda" and destination.index is not None and tensor.device != destination:
                    moved = copies.copy(tensor, destination, original)
                    value = value | {key: moved}
        return original(value, device, non_blocking=non_blocking, skip_keys=skip_keys)

    with patch.object(hooks, "send_to_device", send):
        try:
            yield
        finally:
            copies.copies.clear()


def tensors_sha256(named_tensors):
    digest = sha256()
    for name, tensor in named_tensors:
        digest.update(name.encode() + b"\0")
        if tensor is not None:
            value = tensor.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode() + b"\0")
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tensor_difference(reference, candidate):
    squared_error = squared_reference = max_error = 0.0
    differing_elements = 0
    for (expected_name, expected), (actual_name, actual) in zip(reference, candidate, strict=True):
        if expected_name != actual_name or (expected is None) != (actual is None):
            raise ValueError("The compared updates produced different trainable tensors.")
        if expected is None:
            continue
        error = actual.double() - expected.double()
        squared_error += error.square().sum().item()
        squared_reference += expected.double().square().sum().item()
        max_error = max(max_error, error.abs().max().item())
        differing_elements += error.count_nonzero().item()
    return {"max_abs": max_error, "relative_l2": sqrt(squared_error / squared_reference) if squared_reference else None,
            "differing_elements": differing_elements}


def trial(config, bank, checkpoint, train, calibration, candidate):
    model = bank.backend.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if candidate == "selective-checkpointing":
        for layer in model.model.layers[3::4]:
            layer.gradient_checkpointing = False
    stage = checkpoint["done"] + 1
    seed = config.seed * 1009 + stage
    torch.manual_seed(seed)
    bank.restore(checkpoint["bank"])
    bank.start_task(config.rank)
    devices = range(torch.cuda.device_count())
    for index in devices:
        torch.cuda.synchronize(index)
    torch.cuda.empty_cache()
    for index in devices:
        torch.cuda.reset_peak_memory_stats(index)
    copies = ControlCopies()
    controls = reuse_decoder_controls(copies) if candidate == "reuse-controls" else nullcontext()
    with controls:
        result = train_stage(bank, train, device=config.device, depth=config.train_depth, seed=seed,
                             micro_batch=config.micro_batch, effective_batch=config.effective_batch, epochs=1,
                             learning_rate=config.learning_rate, strength=config.strength, stage=stage,
                             microbatch_tokens=config.microbatch_tokens)
        parameters = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        weight_values = [(name, value.detach().to(device="cpu", copy=True)) for name, value in parameters]
        gradient_values = [(name, value.grad.detach().to(device="cpu", copy=True) if value.grad is not None else None)
                           for name, value in parameters]
        weights = tensors_sha256(weight_values)
        gradients = tensors_sha256(gradient_values)
        bank.finish_task()
        if calibration:
            if candidate == "selective-checkpointing":
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            info = calibrate_shared(bank, calibration, device=config.device, depth=config.train_depth, seed=seed + 7,
                                    micro_batch=config.calibration_batch, width=config.probe_width,
                                    sketch_rank=config.shared_fisher_rank, readout_depths=config.shared_fisher_readouts)
            result["fisher_seconds"] = info.pop("seconds")
            result["fisher"] = info
            result["fisher_sha256"] = tensors_sha256((str(i), part.history[-1])
                                                    for i, part in enumerate(bank.parts()))
    record = {"candidate": candidate, "adapter_sha256": weights, "gradients_sha256": gradients,
              "peak_allocated_bytes": [torch.cuda.max_memory_allocated(i) for i in devices],
              "peak_reserved_bytes": [torch.cuda.max_memory_reserved(i) for i in devices],
              "control_bytes_reused": copies.bytes_reused, **result}
    return record, weight_values, gradient_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=int, required=True, help="Committed checkpoint before the test update.")
    parser.add_argument("--task", required=True, help="A prepared training split used for the matched updates.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=int, default=0)
    args = parser.parse_args()
    config = Config(**deferred._read_json(args.config))
    candidate = {"ouro": "selective-checkpointing", "inkling": "reuse-controls"}.get(config.model)
    if (candidate is None or config.method not in {"lora", "shared_fisher_lora"}
            or config.auxiliary_depth_weight or not config.activation_checkpointing
            or not 0 <= args.calibration <= config.calibration_cap
            or (args.calibration and config.method != "shared_fisher_lora")):
        parser.error("Use a native-CE LoRA or shared-Fisher training configuration with checkpointing enabled.")
    run = deferred._Run(config)
    if not 1 <= args.stage < len(run.order) or run.order[args.stage] != args.task:
        parser.error("Choose the actual task after the committed checkpoint.")
    manifest = deferred._read_json(run.manifest)
    verify_split_hash(run.manifest, manifest, args.task, "train")
    if args.calibration:
        verify_split_hash(run.manifest, manifest, args.task, "calibration")
    checkpoint_path = run.checkpoint(args.stage)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    run.check_protocol(checkpoint, checkpoint_path, checkpoint=True)
    if checkpoint["done"] != args.stage:
        raise ValueError(f"Unexpected checkpoint stage in {checkpoint_path}.")
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir,
                           checkpointing=config.activation_checkpointing)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    available = encode_split(backend, run.manifest, args.task, "train", config.train_cap, config.max_length)
    train = sorted(available, key=lambda example: len(example.ids))[-config.effective_batch:]
    calibration = encode_split(backend, run.manifest, args.task, "calibration", args.calibration,
                               config.max_length) if args.calibration else []
    modes = ("original", candidate, "original", candidate, candidate, "original")
    records, snapshots = [], []
    for index, mode in enumerate(modes, 1):
        record, weights, gradients = trial(config, bank, checkpoint, train, calibration, mode)
        records.append(record)
        snapshots.append((weights, gradients))
        event("training_efficiency_trial", trial=index, **record)
    observed_runtime = {"candidate", "seconds", "fisher_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
                        "control_bytes_reused"}
    compared = [{key: value for key, value in row.items() if key not in observed_runtime} for row in records]
    identical = all(row == compared[0] for row in compared[1:])
    reference_weights, reference_gradients = snapshots[-1]
    drift = {str(index + 1): {"candidate": modes[index], "adapter": tensor_difference(reference_weights, weights),
                              "gradient": tensor_difference(reference_gradients, gradients)}
             for index, (weights, gradients) in enumerate(snapshots[2:-1], 2)}
    result = {"model": config.model, "task": args.task, "config_sha256": dataset_hash(args.config),
              "checkpoint_sha256": dataset_hash(checkpoint_path), "training_examples": len(train),
              "calibration_examples": len(calibration), "exact_parity": identical,
              "differences_from_last_original": drift,
              "seconds": {mode: median(row["seconds"] for row in records[2:] if row["candidate"] == mode)
                          for mode in ("original", candidate)}, "measurements": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    if not identical:
        raise ValueError(f"The two runtime paths differ. See {args.output}.")


if __name__ == "__main__":
    main()
