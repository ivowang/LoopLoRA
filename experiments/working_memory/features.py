"""Frozen first-pass keys for exact, already-truncated token prompts."""

from pathlib import Path
import time

import torch

from looplora import run
from looplora.memory.controller import make_keys, prompt_matrix
from looplora.training import Encoded, microbatches, pack_examples, prompt_ids
from .protocol import (MODELS, check_data, device_load, digest, native_backend, order, read, recipe,
                       sources)


def prefix(example):
    return example.ids[:-len(example.target_ids)]


def eval_inputs(tokenizer, cfg, task, rows):
    limit = min(cfg.max_new_tokens or run.EVAL_TOKENS.get(task, 24), cfg.max_length - 1)
    return [prompt_ids(tokenizer, r["prompt"], cfg.max_length - limit) for r in rows]


def token_digest(ids):
    return digest(ids)


def gather_keys(ids, store):
    if store["tokens"] != token_digest(ids) or len(store["keys"]) != len(ids):
        raise ValueError("Frozen key token ordering or truncation differs.")
    return store["keys"]


def folder(cfg):
    return Path(cfg.run_dir).parent / "features"


def identity(cfg, bench):
    return {"name": cfg.model, "depth": 1, "shape": list(MODELS[cfg.model][:2]), "seed": cfg.seed,
            "benchmark": bench, "order": order(cfg, bench), "manifest_sha256": run.dataset_hash(Path(cfg.manifest)),
            "split": cfg.eval_split, "train_cap": cfg.train_cap, "calibration_cap": cfg.calibration_cap,
            "eval_cap": cfg.eval_cap, "max_new_tokens": cfg.max_new_tokens, "max_length": cfg.max_length,
            "sources": sources(), "base_sources": run.source_hash()}


def receipt(cfg, bench):
    output = read(folder(cfg) / "receipt.json")
    if output["signature"] != identity(cfg, bench):
        raise ValueError("Frozen features or dataset have changed.")
    return output


def load_keys(cfg, info, task, split, ids):
    path = folder(cfg) / f"{task}-{split}.pt"
    if run.dataset_hash(path) != info["files"][path.name]["sha256"]:
        raise ValueError(f"Corrupt feature cache {path}")
    return gather_keys(ids, device_load(path))


@torch.no_grad()
def first_pass(backend, model, batch):
    if model == "ouro":
        return backend.hidden(batch.ids, batch.attention, 1)
    # HF returns the coda readout. Use the actual core output before the coda.
    values = []
    handle = backend.model.model.layers[17].register_forward_hook(
        lambda module, inputs, output: values.append(output))
    try:
        backend.hidden(batch.ids, batch.attention, 1)
    finally:
        handle.remove()
    result, = values
    return result


@torch.no_grad()
def extract(backend, model, ids, G):
    unique = sorted(set(map(tuple, ids)), key=lambda row: (len(row), row))
    examples = [Encoded(list(row), []) for row in unique]
    result = []
    for part in microbatches(examples, 32, 4096 if model == "inkling" else 8192):
        batch = pack_examples(part, backend.tokenizer.pad_token_id, G.device)
        result.append(make_keys(first_pass(backend, model, batch), batch.attention, G).cpu())
    lookup = {row: i for i, row in enumerate(unique)}
    keys = torch.cat(result)[[lookup[tuple(row)] for row in ids]]
    if not torch.allclose(keys.norm(dim=1), torch.ones(len(ids)), atol=1e-5):
        raise ValueError("Invalid frozen prompt key.")
    return {"tokens": token_digest(ids), "keys": keys, "unique": len(unique)}


def prepare(model, bench, dev):
    cfg = recipe(model, bench, "wm", dev=dev)
    splits = ["train", "calibration", cfg.eval_split]
    check_data(cfg, bench, splits)
    out = folder(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists():
        return receipt(cfg, bench)
    info = {"signature": identity(cfg, bench), "files": {}}
    start = time.monotonic()
    with native_backend(cfg, training=False) as (backend, meta):
        G = prompt_matrix(*MODELS[model][:2], cfg.seed).to(cfg.device)
        info["weights"] = meta
        probe_prompts = []
        for task in order(cfg, bench):
            for split in splits:
                if split == cfg.eval_split:
                    rows = run.evaluation_records(cfg, Path(cfg.manifest), task, cfg.train_depth)
                    ids = eval_inputs(backend.tokenizer, cfg, task, rows)
                    if dev:
                        probe_prompts.extend(ids[:4])
                else:
                    cap = cfg.train_cap if split == "train" else cfg.calibration_cap
                    examples = run.encode_split(backend, Path(cfg.manifest), task, split, cap, cfg.max_length)
                    ids = [prefix(x) for x in examples]
                store = extract(backend, model, ids, G)
                path = out / f"{task}-{split}.pt"
                run.write_weights(path, store)
                info["files"][path.name] = {"sha256": run.dataset_hash(path), "tokens": store["tokens"],
                                            "count": len(ids), "unique": store["unique"]}
                run.event("frozen_keys", task=task, split=split, seconds=round(time.monotonic() - start, 2),
                          count=len(ids), distinct=store["unique"])
        if dev:
            from .probe import native
            native(backend, cfg, probe_prompts, MODELS[model][0])
            info["probe_sha256"] = run.dataset_hash(out / "probe.json")
    info["seconds"] = time.monotonic() - start
    run.write_json(out / "receipt.json", info)
    return info

