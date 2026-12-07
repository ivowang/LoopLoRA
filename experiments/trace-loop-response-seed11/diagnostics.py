"""Measure teacher-forced acquisition NLL and old-task KL on fixed TRACE dev masks."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.deferred import _evaluator_identity
from looplora.run import (
    Config, configuration_settings, dataset_hash, event, load_rows, normalized_prompt,
    signature_for_evaluation, verify_split_hash, write_json,
)
from looplora.training import AdapterBank, Encoded, METHODS, encode_pair, pack_examples


MAX_PROMPTS = 16
MAX_POSITIONS = 256


@dataclass(frozen=True)
class MaskedExample:
    row_id: str
    prompt_sha256: str
    encoded: Encoded
    target_offsets: tuple[int, ...]


def json_digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def prompt_digest(row):
    return sha256(normalized_prompt(row).encode()).hexdigest()


def excluded_prompts(manifest_path, manifest, order):
    excluded = set()
    for task in order:
        for split in ("test", "train", "calibration"):
            verify_split_hash(manifest_path, manifest, task, split)
            with (manifest_path.parent / task / f"{split}.jsonl").open(encoding="utf-8") as stream:
                excluded.update(prompt_digest(json.loads(line)) for line in stream)
    return excluded


def select_mask(config, manifest_path, manifest, task, tokenizer, excluded, max_prompts, max_positions):
    verify_split_hash(manifest_path, manifest, task, "dev")
    rows = load_rows(manifest_path, task, "dev")
    rows.sort(key=lambda row: sha256(f'{config.eval_seed}:{row["id"]}'.encode()).digest())
    chosen = []
    seen = set()
    for row in rows:
        fingerprint = prompt_digest(row)
        if fingerprint in excluded or fingerprint in seen:
            continue
        encoded = encode_pair(tokenizer, row, config.max_length)
        if encoded is None:
            continue
        chosen.append((row["id"], fingerprint, encoded))
        seen.add(fingerprint)
        if len(chosen) == max_prompts:
            break
    if not chosen:
        raise ValueError(f"No disjoint, encodable development prompts for {task}.")

    positions = [(json_digest([config.eval_seed, task, row_id, offset]), i, offset)
                 for i, (row_id, _, encoded) in enumerate(chosen)
                 for offset in range(len(encoded.target_ids))]
    offsets = [[] for _ in chosen]
    for _, i, offset in sorted(positions)[:max_positions]:
        offsets[i].append(offset)
    examples = [MaskedExample(row_id, fingerprint, encoded, tuple(sorted(selected)))
                for (row_id, fingerprint, encoded), selected in zip(chosen, offsets, strict=True) if selected]
    # Length order keeps right padding small and fixes batching across all checkpoints.
    return sorted(examples, key=lambda item: len(item.encoded.ids))


def describe_mask(examples):
    entries = [{"id": example.row_id, "prompt_sha256": example.prompt_sha256,
                "encoding_sha256": json_digest([example.encoded.ids, example.encoded.target_ids]),
                "target_offsets": list(example.target_offsets)} for example in examples]
    return {"examples": entries, "prompt_count": len(entries),
            "target_count": sum(len(example.target_offsets) for example in examples),
            "mask_sha256": json_digest(entries)}


def measure(backend, examples, depths, device, batch_size, *, teacher=None, capture=False):
    nll = {depth: 0. for depth in depths}
    kl = {depth: 0. for depth in depths}
    cache = {depth: [] for depth in depths}
    count = sum(len(example.target_offsets) for example in examples)

    for group, start in enumerate(range(0, len(examples), batch_size)):
        items = examples[start:start + batch_size]
        batch = pack_examples([example.encoded for example in items], backend.tokenizer.pad_token_id, device)
        coordinates = []
        for row, item in enumerate(items):
            first_target = len(item.encoded.ids) - len(item.encoded.target_ids)
            coordinates.extend((row, first_target + i - 1) for i in item.target_offsets)
        rows, columns = torch.tensor(coordinates, device=device).unbind(dim=1)
        gold = batch.labels[rows, columns + 1, None]
        hidden = backend.hidden_at_depths(batch.ids, batch.attention, depths)
        for depth, state in zip(depths, hidden, strict=True):
            log_probs = F.log_softmax(backend.project(state[rows, columns]).float(), dim=-1)
            nll[depth] -= log_probs.gather(-1, gold).sum(dtype=torch.float64).item()
            if teacher is not None:
                reference = teacher[depth][group].to(device)
                difference = F.kl_div(log_probs, reference, log_target=True, reduction="none")
                kl[depth] += difference.sum(dtype=torch.float64).item()
            if capture:
                cache[depth].append(log_probs.cpu())

    return {depth: {"nll": nll[depth] / count,
                    "forward_kl": kl[depth] / count if teacher is not None else None}
            for depth in depths}, cache


@torch.inference_mode()
def diagnose(config, *, max_prompts=MAX_PROMPTS, max_positions=MAX_POSITIONS, batch_size=4):
    config.validate()
    if not 1 <= max_prompts <= MAX_PROMPTS or not 1 <= max_positions <= MAX_POSITIONS or batch_size < 1:
        raise ValueError(f"Use 1–{MAX_PROMPTS} prompts, 1–{MAX_POSITIONS} target positions and a positive batch size.")
    manifest_path = Path(config.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    order = manifest["orders"][config.order]
    if not order or len(set(order)) != len(order) or config.stage_limit > len(order):
        raise ValueError("Expected a distinct, nonempty task order within the manifest.")
    order = order[:config.stage_limit] if config.stage_limit else order
    depths = config.depths
    run_dir = Path(config.run_dir)
    paths = [run_dir / f"stage-{stage}.pt" for stage in range(1, len(order) + 1)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing stage checkpoint {path}.")

    settings = json.loads(json.dumps(configuration_settings(config)))
    protocol = signature_for_evaluation(config, dataset_hash(manifest_path))
    evaluator = _evaluator_identity(replace(config, eval_backend="transformers"))
    evaluator.update(backend="torch_toy" if config.model == "toy" else "transformers", device=config.device,
                     dtype=config.dtype, probability_dtype="float32", batch_size=batch_size,
                     script_sha256=dataset_hash(Path(__file__)))
    if config.toy_checkpoint:
        evaluator["toy_checkpoint_sha256"] = dataset_hash(Path(config.toy_checkpoint))
    if torch.device(config.device).type == "cuda":
        evaluator["device_name"] = torch.cuda.get_device_name(config.device)

    excluded = excluded_prompts(manifest_path, manifest, order)
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                           cache_dir=config.cache_dir, toy_checkpoint=config.toy_checkpoint)
    masks = {task: select_mask(config, manifest_path, manifest, task, backend.tokenizer,
                               excluded, max_prompts, max_positions) for task in order}
    descriptions = {task: describe_mask(items) for task, items in masks.items()}

    def read(task, **kwargs):
        return measure(backend, masks[task], depths, config.device, batch_size, **kwargs)

    before, _ = read(order[0])
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    backend.model.eval()
    checkpoints = {"0": {"kind": "frozen"}}
    teachers, stages = {}, {}
    for stage, (task, path) in enumerate(zip(order, paths, strict=True), 1):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint.get("done") != stage or "bank" not in checkpoint
                or checkpoint.get("config") != settings or checkpoint.get("evaluation") != protocol):
            raise ValueError(f"Expected a compatible completed stage {stage} checkpoint in {path}.")
        stage_key = str(stage)
        checkpoints[stage_key] = {"file": path.name, "sha256": dataset_hash(path)}
        bank.restore(checkpoint["bank"])
        del checkpoint
        bank.set_folded(True)
        after, captured = read(task, capture=stage < len(order))
        old = {prior: read(prior, teacher=teachers[prior])[0] for prior in order[:stage - 1]}
        point = stages[stage_key] = {}
        for depth in depths:
            key = str(depth)
            old_tasks = {prior: {**old[prior][depth], "teacher_stage": i,
                                 "teacher_nll": stages[str(i)][key]["new_nll_after"]}
                         for i, prior in enumerate(order[:stage - 1], 1)}
            tokens = sum(descriptions[prior]["target_count"] for prior in old_tasks)
            point[key] = {"new_task": task, "new_nll_before": before[depth]["nll"],
                          "new_nll_after": after[depth]["nll"],
                          "new_nll_decrease": before[depth]["nll"] - after[depth]["nll"],
                          "old_tasks": old_tasks,
                          "old_forward_kl_macro": fmean(v["forward_kl"] for v in old_tasks.values()) if tokens else None,
                          "old_forward_kl_token_weighted": sum(v["forward_kl"] * descriptions[prior]["target_count"]
                                                               for prior, v in old_tasks.items()) / tokens if tokens else None}
        event("response_diagnostics_stage", stage=stage, task=task, method=config.method, order=config.order)
        if stage < len(order):
            teachers[task] = captured
            before, _ = read(order[stage])

    return {"meta": {"version": 1, "config": settings, "order": order, "depths": list(depths),
                     "manifest_sha256": protocol["manifest_sha256"], "model_revision": protocol["model_revision"],
                     "evaluator": evaluator, "checkpoints": checkpoints, "units": "nats per target token",
                     "mask": {"split": "dev", "seed": config.eval_seed, "max_prompts_per_task": max_prompts,
                              "max_positions_per_task": max_positions, "target_offsets_base": 0,
                              "excluded_splits": ["test", "train", "calibration"]}},
            "masks": descriptions, "stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=MAX_PROMPTS)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    payload = diagnose(config, max_prompts=args.max_prompts, max_positions=args.max_positions,
                       batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, payload)


if __name__ == "__main__":
    main()
