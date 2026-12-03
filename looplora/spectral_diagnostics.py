"""Compare fixed-depth phase interventions on a saved spectral development checkpoint."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.run import (Config, dataset_hash, evaluation_records, event, generate_batched, measured_score,
                          signature_for_evaluation, source_hash, write_json)
from looplora.training import AdapterBank, METHODS, encode_pair, pack_examples, target_logits


@dataclass(frozen=True)
class Intervention:
    name: str
    source_bands: tuple[int, ...]
    equalize: bool = False
    removed_band: int | None = None


def phase_interventions(depth, *, seed, equalize=False):
    if depth != 4:
        raise ValueError("The phase diagnostic uses four spectral bands.")
    identity = tuple(range(1, depth + 1))
    reverse = identity[::-1]
    alternatives = [order for order in permutations(identity) if order not in (identity, reverse)]
    result = [Intervention("as_trained", identity), Intervention("reverse", reverse),
              Intervention("random", random.Random(seed).choice(alternatives))]
    if equalize:
        result.extend((Intervention("equalized_as_trained", identity, equalize=True),
                       Intervention("equalized_reverse", reverse, equalize=True)))
    result.extend(Intervention(f"remove_{band}", identity, removed_band=band) for band in identity)
    return result


def _branch(part):
    if part["active"] or len(part["branches"]) != 1:
        raise ValueError("Every projection must contain exactly one frozen stage-1 branch.")
    branch, = part["branches"]
    if not branch["spectral"] or branch["gamma"] != 1.0:
        raise ValueError("The stage-1 branch must use hard spectral routing.")
    return branch


def _band_norms(factors, depth):
    rank = factors["sigma"].numel()
    if rank < depth or rank % depth:
        raise ValueError("Adapter rank must divide into equal bands.")
    a = factors["a"].double().reshape(depth, rank // depth, -1)
    b = (factors["b"].T.double() * factors["sigma"].double()[:, None]).reshape(depth, rank // depth, -1)
    a_gram = a @ a.transpose(1, 2)
    b_gram = b @ b.transpose(1, 2)
    return (a_gram * b_gram).sum(dim=(1, 2)).clamp_min(0).sqrt()


def transform_bank(state, intervention):
    """Change the frozen routing in a new payload, leaving the checkpoint intact."""
    transformed = {}
    for name, layer in state.items():
        transformed[name] = {}
        for key, part in layer.items():
            branch = _branch(part)
            factors = branch["factors"]
            depth = part["depth"]
            sources = intervention.source_bands
            if sorted(sources) != list(range(1, depth + 1)):
                raise ValueError("Each source band must appear exactly once in the routing.")
            sigma = factors["sigma"]
            band_size, remainder = divmod(sigma.numel(), depth)
            if not band_size or remainder:
                raise ValueError("Adapter rank must divide into equal bands.")
            if intervention.equalize:
                norms = _band_norms(factors, depth)
                active = norms > 0
                scale = torch.ones_like(norms)
                if active.any():
                    scale[active] = norms[active].square().mean().sqrt() / norms[active]
                sigma = (sigma.reshape(depth, band_size).double() * scale[:, None]).flatten().to(sigma.dtype)
            band_indices = torch.tensor(sources, device=sigma.device) - 1
            indices = torch.arange(sigma.numel(), device=sigma.device).reshape(depth, band_size)[band_indices].flatten()
            sigma = sigma[indices]
            if intervention.removed_band is not None:
                start = (intervention.removed_band - 1) * band_size
                sigma[start:start + band_size] = 0
            adjusted = {"a": factors["a"][indices], "b": factors["b"][:, indices], "sigma": sigma}
            transformed[name][key] = part | {"branches": [branch | {"factors": adjusted}]}
    return transformed


@torch.inference_mode()
def measure_ce(bank, examples, config, depth):
    parts = [(f"{layer_name}.{part_name}", part) for layer_name, layer in bank.layers.items()
             for part_name, part in layer.parts.items()]
    energy = torch.zeros((len(parts), depth), dtype=torch.float64, device=config.device)
    observed = [[0] * depth for _ in parts]
    logits_loss = torch.zeros((), dtype=torch.float64, device=config.device)
    target_tokens = 0
    input_tokens = sum(len(example.ids) for example in examples)

    def observe(projection):
        def hook(_part, args, output):
            step = int(args[1]) - 1
            if not 0 <= step < depth or output.shape[:-1] != attention.shape:
                raise RuntimeError("Adapter output does not match the fixed-depth nonpadding measurement.")
            squared_norm = torch.linalg.vector_norm(output, dim=-1, dtype=torch.float32).square_()
            energy[projection, step].add_(squared_norm.masked_fill(~attention, 0).sum(dtype=torch.float64))
            observed[projection][step] += batch_tokens
        return hook

    with ExitStack() as hooks:
        for projection, (_, part) in enumerate(parts):
            hooks.callback(part.register_forward_hook(observe(projection)).remove)
        for offset in range(0, len(examples), config.eval_batch):
            group = examples[offset:offset + config.eval_batch]
            batch_tokens = sum(len(example.ids) for example in group)
            batch = pack_examples(group, bank.backend.tokenizer.pad_token_id, config.device)
            attention = batch.attention.bool()
            logits, gold = target_logits(bank.backend, batch, depth)
            logits_loss.add_(F.cross_entropy(logits.float(), gold, reduction="sum"))
            target_tokens += gold.numel()

    if any(row != [input_tokens] * depth for row in observed):
        raise RuntimeError("Adapter hooks missed a projection, loop, or nonpadding position.")
    entries = torch.tensor([part.out_features * input_tokens for _, part in parts], dtype=torch.float64,
                           device=config.device)
    projection_rms = (energy / entries[:, None]).sqrt().tolist()
    return {"ce": float(logits_loss) / target_tokens, "target_tokens": target_tokens,
            "tokens_per_phase": [input_tokens] * depth,
            "injected_delta_rms": (energy.sum(0) / entries.sum()).sqrt().tolist(),
            "projection_delta_rms": {name: rms for (name, _), rms in zip(parts, projection_rms, strict=True)}}


def diagnose(checkpoint_path, *, permutation_seed=11, equalize=False, generation=False, device=None,
             eval_cap=None, eval_batch=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = Config(**checkpoint["config"])
    config.validate()
    method = METHODS[config.method]
    if checkpoint["done"] != 1 or config.eval_split != "dev" or method.adapter != "spectral":
        raise ValueError("Use a completed stage-1 spectral checkpoint from development evaluation.")
    depth = config.train_depth
    manifest = Path(config.manifest)
    manifest_sha = dataset_hash(manifest)
    original_evaluation = signature_for_evaluation(config, manifest_sha)
    if checkpoint["evaluation"] != original_evaluation:
        raise ValueError("The data manifest or evaluation settings differ from the saved checkpoint.")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    task = data["orders"][config.order][0]
    config = replace(config, device=device or config.device,
                     eval_cap=config.eval_cap if eval_cap is None else eval_cap,
                     eval_batch=config.eval_batch if eval_batch is None else eval_batch)
    config.validate()
    rows = evaluation_records(config, manifest, task, depth)
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), cache_dir=config.cache_dir,
                           toy_checkpoint=config.toy_checkpoint)
    examples = [(row, example) for row in rows
                if (example := encode_pair(backend.tokenizer, row, config.max_length)) is not None]
    if not examples:
        raise ValueError("The selected development rows have no usable target tokens.")
    scored_rows, scored_examples = zip(*examples, strict=True)
    ids = json.dumps([row["id"] for row in scored_rows], separators=(",", ":")).encode()
    bank = AdapterBank(backend, method, depth, config.half_life, config.continuation, config.survival)
    results = {}
    original = checkpoint["bank"]
    for intervention in phase_interventions(depth, seed=permutation_seed, equalize=equalize):
        state = original if intervention.name == "as_trained" else transform_bank(original, intervention)
        norms = {f"{name}.{key}": _band_norms(_branch(part)["factors"], depth).tolist()
                 for name, layer in state.items() for key, part in layer.items()}
        start = time.monotonic()
        bank.restore(state)
        bank.set_folded(True)
        measured = measure_ce(bank, scored_examples, config, depth)
        measured["ce_delta"] = measured["ce"] - results.get("as_trained", measured)["ce"]
        measured["ce_seconds"] = time.monotonic() - start
        if generation:
            predictions = generate_batched(backend, scored_rows, config, depth, task)
            measured["generation"] = measured_score(task, scored_rows, predictions)
        measured["projection_weight_frobenius"] = norms
        measured["zero_band_projections"] = [sum(values[step] == 0 for values in norms.values()) for step in range(depth)]
        results[intervention.name] = asdict(intervention) | measured
        event("phase_diagnostic", variant=intervention.name, ce=measured["ce"], ce_delta=measured["ce_delta"])

    return {"task": task, "split": config.eval_split, "depth": depth, "count": len(scored_rows),
            "ids_sha256": hashlib.sha256(ids).hexdigest(), "skipped_long_targets": len(rows) - len(scored_rows),
            "checkpoint": str(checkpoint_path.resolve()), "checkpoint_sha256": dataset_hash(checkpoint_path),
            "checkpoint_method": config.method, "checkpoint_evaluation": original_evaluation,
            "evaluation": signature_for_evaluation(config, manifest_sha), "source_sha256": source_hash(),
            "permutation_seed": permutation_seed, "variants": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutation-seed", type=int, default=11)
    parser.add_argument("--equalize", action="store_true", help="Also permute bands after matching their nonzero norms.")
    parser.add_argument("--generation", action="store_true", help="Also score greedy generation on the same rows.")
    parser.add_argument("--device", help="Override the checkpoint's compute device.")
    parser.add_argument("--eval-cap", type=int, help="Use a deterministic subset of the saved development split.")
    parser.add_argument("--eval-batch", type=int)
    args = parser.parse_args(argv)
    if args.output.resolve() == args.checkpoint.resolve() or args.output.exists():
        parser.error("Choose a new output file for diagnostic scores.")
    if args.eval_cap is not None and args.eval_cap < 0:
        parser.error("Evaluation cap must be nonnegative.")
    try:
        result = diagnose(args.checkpoint, permutation_seed=args.permutation_seed, equalize=args.equalize,
                          generation=args.generation, device=args.device, eval_cap=args.eval_cap,
                          eval_batch=args.eval_batch)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
