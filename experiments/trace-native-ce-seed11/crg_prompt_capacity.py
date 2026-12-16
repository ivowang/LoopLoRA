"""Exercise real CRG prompt batches, queries and task transitions outside the study outputs."""

import argparse
from dataclasses import replace
import gc
from math import ceil
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import torch

from looplora import prompt_train
from looplora.deferred import _read_json
from looplora.run import dataset_hash, event
from . import crg_capacity, packed_training as worker, relative_runtime, storage_preflight


ARMS = ("coda-prompt", "hide-prompt")


def prompt_groups(examples, config, stage):
    """A constant prefix preserves the order of length-sorted groups, but changes their splits."""
    cfg = config.training
    lengths = [SimpleNamespace(ids=range(len(x.ids) + config.length), target_ids=x.target_ids, item=x)
               for x in examples]
    if cfg.microbatch_tokens and any(len(x.ids) > cfg.microbatch_tokens for x in lengths):
        raise ValueError("The text and prompt exceed the microbatch budget.")
    chosen, profile = crg_capacity.stress_groups(lengths, cfg, stage)
    rng = random.Random(cfg.seed * 1009 + stage)
    padded = count = 0
    for _ in range(cfg.epochs):
        for group in prompt_train.batch_groups(examples, cfg.effective_batch, rng):
            for batch in prompt_train.split_prompt_batch(group, cfg.micro_batch, cfg.microbatch_tokens, config.length):
                count += 1
                padded += len(batch) * (config.length + max(len(x.ids) for x in batch))
    if (count, padded) != (profile["microbatches"], profile["padded_tokens"]):
        raise ValueError("Prompt and length-only microbatch counts or budgets differ.")
    return [[x.item for x in group] for group in chosen], profile


def query_groups(sources, cfg, selected):
    """Keep complete CODA source batches, including both peak shapes, in original query order."""
    budget = cfg.microbatch_tokens or cfg.micro_batch * cfg.max_length
    batches = []
    for index in sorted(range(len(sources)), key=lambda i: len(sources[i])):
        length = len(sources[index])
        if length > budget:
            raise ValueError("A frozen query exceeds its microbatch budget.")
        if not batches or len(batches[-1]) == cfg.micro_batch or (len(batches[-1]) + 1) * length > budget:
            batches.append([])
        batches[-1].append(index)
    peaks = {max(batches, key=lambda b: len(b) * len(sources[b[-1]]) ** power)[0] for power in (1, 2)}
    return [batch for batch in batches if not selected.isdisjoint(batch) or batch[0] in peaks]


def plan_updates(backend, config, audit):
    cfg = config.training
    path, manifest, order = prompt_train.run_order(cfg)
    if set(order) != set(audit):
        raise ValueError("The CRG token audit and task order must cover the same tasks.")
    plan = {}
    for stage, task in enumerate(order, 1):
        items, sources = prompt_train.load_prompt_examples(backend, path, manifest, task, "train",
                                                          cfg.train_cap, cfg.max_length)
        groups, info = prompt_groups(items, config, stage)
        budget = audit[task]["train"]
        if (len(items) != budget["examples"] or info["groups"] != ceil(len(items) / cfg.effective_batch) * cfg.epochs
                or info["train_tokens"] != budget["target_tokens"] * cfg.epochs
                or any(len(g) != cfg.effective_batch for g in groups)):
            raise ValueError(f"Unexpected CRG prompt budget for {task}.")
        rows = list(zip(items, sources, strict=True))
        chosen = {id(x) for g in groups for x in g}
        selected = {idx for idx, item in enumerate(items) if id(item) in chosen}
        batches = query_groups(sources, cfg, selected)
        queries = [[rows[i] for i in b] for b in batches]
        plan[task] = groups, queries
        shapes = [(len(b), len(sources[b[-1]])) for b in batches]
        event("crg_prompt_profile", task=task, stage=stage, selected_examples=len(selected),
              coda_queries=sum(n for n, _ in shapes), coda_batches=len(shapes),
              coda_positions=max(n * length for n, length in shapes),
              coda_attention=max(n * length ** 2 for n, length in shapes), **info)
    return plan


def exercise(backend, config, plan, audit):
    """Train four selected effective batches per task and retain only the in-memory bank."""
    cfg = config.training
    path, manifest, order = prompt_train.run_order(cfg)
    embedding = backend.model.get_input_embeddings().weight
    bank = prompt_train.bank_for(config, embedding.shape[1], backend.model.lm_head.out_features, device=cfg.device)
    std = embedding.detach().float().square().mean().sqrt().item()
    short = replace(config, training=replace(cfg, epochs=1))
    records = []
    for stage, task in enumerate(order, 1):
        seed = cfg.seed * 1009 + stage
        torch.manual_seed(seed)
        groups, batches = plan[task]
        if config.method == "coda-prompt":
            for rows in batches:
                queries = prompt_train.query_batches(backend, [src for _, src in rows], cfg)
                for (item, _), query in zip(rows, queries, strict=True):
                    item.query = query
        bank.begin_stage(seed=seed, embedding_std=std)
        selected = [item for group in groups for item in group]
        with patch.object(prompt_train, "batch_groups", lambda *_: iter(groups)):
            stats = prompt_train.fit_stage(backend, bank, selected, short, stage, task, seed)
        if (stats["updates"] != 4 or stats["tokens"] != sum(len(x.target_ids) for x in selected)
                or stats["auxiliary_loss"] != 0.):
            raise ValueError("Unexpected update count or loss in the prompt capacity test.")
        stats.update(prompt_train.finish_stage(backend, bank, config, path, manifest, task, seed + 7))
        prompt_train.verify_bank_stage(config, bank, stage)
        if config.method == "hide-prompt":
            calibration = audit[task]["calibration"]
            if (stats["calibration_examples"] != calibration["examples"]
                    or stats["calibration_target_tokens"] != min(config.tap_token_cap, calibration["target_tokens"])):
                raise ValueError("HiDe-Prompt did not use its full calibration budget.")
        else:
            stats["queries"] = sum(map(len, batches))
        if torch.device(cfg.device).type == "cuda":
            torch.cuda.synchronize()
            stats.update(peak_reserved=torch.cuda.max_memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                         free_bytes=torch.cuda.mem_get_info()[0])
        records.append(stats)
        event("crg_prompt_stage", method=config.method, stage=stage, **stats)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Omit for CPU shape enumeration only.")
    args = parser.parse_args()
    configs = [worker.configuration("crg", arm)[0] for arm in args.arms]
    keys = ("manifest", "order", "seed", "max_length", "train_cap", "epochs", "effective_batch",
            "micro_batch", "microbatch_tokens")
    if len({c.length for c in configs}) != 1 or any(len({getattr(c.training, k) for c in configs}) != 1 for k in keys):
        raise ValueError("Expected identical CRG prompt sampling and prefix lengths.")
    audit = _read_json(worker.ROOTS["crg"] / "token-audit.json")["crg"]
    if args.gpu is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(worker.BASE.MODEL_SNAPSHOT), local_files_only=True)
        plan_updates(SimpleNamespace(tokenizer=tokenizer), configs[0], audit)
        return
    crg_capacity.check_gpu(args.gpu)
    if args.cache is None or args.work is None:
        parser.error("The GPU test requires the prepared cache and replay directory.")
    receipt = args.work.resolve() / "receipt.json"
    data = _read_json(receipt)
    worker.admit(data, "crg", args.arms[0], receipt.parent)
    relative_runtime.verify_control(data, dataset_hash(receipt))
    backend, _ = storage_preflight.load_packed(worker.BASE.MODEL_SNAPSHOT, args.cache, "cuda",
                                              torch.bfloat16, checkpointing=True)
    event("crg_prompt_load", peak_reserved=torch.cuda.max_memory_reserved(),
          peak_allocated=torch.cuda.max_memory_allocated(), free_bytes=torch.cuda.mem_get_info()[0])
    plan = plan_updates(backend, configs[0], audit)
    for index, config in enumerate(configs):
        if index:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with relative_runtime.activate(backend, data, {}):
            records = exercise(backend, config, plan, audit)
        event("crg_prompt_complete", method=config.method, stages=len(records),
              updates=sum(r["updates"] for r in records), peak_reserved=torch.cuda.max_memory_reserved(),
              peak_allocated=torch.cuda.max_memory_allocated(), includes_load=not index, receipt=dataset_hash(receipt))


if __name__ == "__main__":
    main()
