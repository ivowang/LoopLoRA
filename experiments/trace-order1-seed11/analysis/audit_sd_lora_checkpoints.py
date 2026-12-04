"""Controlled comparisons of the archived SD-LoRA checkpoints on Ouro."""
import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean
import time

import torch

from looplora.backends import load_backend
from looplora.deferred import _evaluator_identity, _read_json
from looplora.reproduce import BUNDLE, CHECKPOINT_ROOT, require_digest, saved_settings
from looplora.run import (Config, dataset_hash, evaluation_records, generate_batched, measured_score,
                          source_hash, verify_split_hash, write_json)
from looplora.scoring import TRACE_EXACT_MATCH_TASKS
from looplora.training import AdapterBank, METHODS

CASES = ("stage7", "stage8", "restore-old", "drop-new", "stage8-unmerged")
LABEL_TASKS = ("C-STANCE", "FOMC")
SHORT_TASKS = (*LABEL_TASKS, "NumGLUE-cm", "NumGLUE-ds")


def checkpoint_inputs(config, artifact, checkpoint_root):
    root = checkpoint_root / artifact["archive_dir"]
    bank = {}
    for stage in (7, 8):
        info = artifact["stages"][str(stage)]
        path = require_digest(root / info["file"], info["sha256"])
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        assert checkpoint["done"] == stage
        assert checkpoint["config"] == saved_settings(config)
        bank[stage] = checkpoint["bank"]
    assert bank[7].keys() == bank[8].keys() and len(bank[7]) == 48
    anchors = {}
    for stage in (7, 8):
        first = next(iter(bank[stage].values()))["all"]["branches"]
        anchors[stage] = [branch["c"].item() for branch in first]
        for target in bank[stage].values():
            branches = target["all"]["branches"]
            assert len(branches) == stage
            assert [branch["c"].item() for branch in branches] == anchors[stage]
    for name, layer in bank[7].items():
        for old, new in zip(layer["all"]["branches"], bank[8][name]["all"]["branches"][:7], strict=True):
            assert torch.equal(old["a"], new["a"]) and torch.equal(old["b"], new["b"]), name
    return bank, anchors


def canonical(text):
    return text.strip().casefold()


@torch.inference_mode()
def evaluate_case(config, state, values, *, fold, tasks, depth, manifest, output_path, output):
    torch.manual_seed(config.seed)
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype), config.cache_dir,
                           checkpointing=config.activation_checkpointing)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                       config.continuation, config.survival)
    bank.restore(state)
    branches = bank.parts()[0].branches
    assert len(values) == len(branches)
    for branch, scale in zip(branches, values, strict=True):
        branch.c.fill_(scale)
    assert all([branch.c.item() for branch in part.branches] == values for part in bank.parts())
    bank.backend.model.eval()
    bank.set_folded(fold)
    for task in tasks:
        start = time.monotonic()
        rows = evaluation_records(config, manifest, task, depth)
        predictions = generate_batched(bank.backend, rows, config, depth, task)
        result = measured_score(task, rows, predictions)
        if task.casefold() in TRACE_EXACT_MATCH_TASKS:
            expected = [canonical(row["target"]) for row in rows]
            observed = [canonical(text) for text in predictions]
            result["casefold_strip_accuracy"] = mean(bool(a) and a == b for a, b in zip(observed, expected, strict=True))
            result["empty_after_strip"] = observed.count("")
            # The entire C-STANCE/FOMC label set is available in the evaluation rows.
            if task in LABEL_TASKS:
                label_set = set(expected)
                result["allowed_label_rate_after_strip"] = mean(value in label_set for value in observed)
        result["seconds"] = time.monotonic() - start
        output["scores"][task] = result
        write_json(output_path, output)
        print(task, result, flush=True)
    print("macro_score", mean(row["score"] for row in output["scores"].values()), flush=True)


def main(args):
    index = _read_json(BUNDLE / "artifacts.json")
    artifact = index["methods"]["sd-lora"]
    config_path = require_digest(BUNDLE / "configs/sd-lora.json", artifact["config_sha256"])
    original = Config(**_read_json(config_path))
    config = replace(original,
                     manifest=str(args.manifest) if args.manifest else original.manifest,
                     cache_dir=str(args.cache_dir) if args.cache_dir else original.cache_dir)
    config.validate()
    manifest = require_digest(Path(config.manifest), index["data_manifest_sha256"])
    data = _read_json(manifest)
    order = data["orders"][config.order]
    tasks = order if args.scope == "panel" else SHORT_TASKS
    for task in tasks:
        verify_split_hash(manifest, data, task, "test")
    states, anchors = checkpoint_inputs(original, artifact, args.checkpoint_root)
    stage = 7 if args.case == "stage7" else 8
    coeffs = anchors[stage].copy()
    if args.case == "restore-old":
        coeffs[:7] = anchors[7]
    elif args.case == "drop-new":
        coeffs[-1] = 0.
    if args.scope == "panel":
        config = replace(config, primary_depths=())
    assert args.scope != "full-short" or args.depth == 4
    fold = args.case != "stage8-unmerged"
    evaluator = _evaluator_identity(config)
    assert evaluator["hf_snapshot_weights_sha256"] == index["model"]["weights"]["model.safetensors"]
    output = {"case": args.case, "depth": args.depth, "scope": args.scope, "fold": fold,
              "stage": stage, "manifest_sha256": dataset_hash(manifest), "source_sha256": source_hash(),
              "checkpoint_sha256": artifact["stages"][str(stage)]["sha256"], "amplitudes": coeffs,
              "stage7_amplitudes": anchors[7], "stage8_amplitudes": anchors[8],
              "evaluate_tasks": list(tasks), "evaluator": evaluator, "scores": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("amplitudes", coeffs, flush=True)
    evaluate_case(config, states[stage], coeffs, fold=fold, tasks=tasks, depth=args.depth,
                  manifest=manifest, output_path=args.out, output=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--depth", type=int, choices=(2, 4), required=True)
    parser.add_argument("--scope", choices=("panel", "full-short"), required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args)
