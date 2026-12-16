"""Profile the CRG training shapes without creating any formal training artifacts."""

import argparse
import gc
from math import ceil
import os
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import torch

from looplora import training
from looplora.deferred import _read_json
from looplora.run import dataset_hash, encode_split, event, verify_split_hash
from . import packed_training as worker, relative_runtime, storage_preflight


ARMS = ("lora", "sd-lora", "o-lora")


def stress_groups(examples, cfg, stage):
    """Select whole updates so the original microbatch splitter and Adam state are exercised."""
    rng = random.Random(cfg.seed * 1009 + stage)
    profile = {"groups": 0, "microbatches": 0, "train_tokens": 0, "padded_tokens": 0}
    chosen = {}
    for epoch in range(1, cfg.epochs + 1):
        for update, group in enumerate(training.batch_groups(examples, cfg.effective_batch, rng), 1):
            profile["groups"] += 1
            chosen.setdefault("first", group)
            batches = training.microbatches(group, cfg.micro_batch, cfg.microbatch_tokens)
            for part, batch in enumerate(batches, 1):
                size = len(batch)
                length = max(len(x.ids) for x in batch)
                targets = sum(len(x.target_ids) for x in batch)
                profile["microbatches"] += 1
                profile["train_tokens"] += targets
                profile["padded_tokens"] += size * length
                for key, value in (("positions", size * length), ("targets", targets),
                                   ("attention", size * length**2)):
                    if key not in chosen or (value, targets) > (profile[key]["value"], profile[key]["targets"]):
                        chosen[key] = group
                        profile[key] = dict(epoch=epoch, update=update, microbatch=part,
                                            size=size, length=length, targets=targets, value=value)
    # Repeated selections are intentional. The first update allocates the optimizer state.
    return [chosen[k] for k in ("first", "positions", "targets", "attention")], profile


def check_gpu(gpu):
    if gpu not in worker.BASE.PHYSICAL_GPUS or not worker.inherited(worker.BASE.GPU_LEASES / f"{gpu}.lock"):
        raise ValueError("Expected an inherited lease for the physical GPU.")
    ordinal, _ = worker.BASE.SCHEDULER.gpu_inventory()[gpu]
    if (os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(ordinal)):
        raise ValueError("The visible device does not match the physical lease.")


def exercise(backend, cfg, plan):
    """Short in-memory training. The selected examples never enter the reported trajectory."""
    original = [(t.parent, t.attribute, getattr(t.parent, t.attribute)) for t in backend.targets()]
    records = []
    try:
        bank = training.AdapterBank(backend, training.METHODS[cfg.method], cfg.train_depth,
                                    cfg.half_life, cfg.continuation, cfg.survival)
        for stage, groups in enumerate(plan, 1):
            seed = cfg.seed * 1009 + stage
            torch.manual_seed(seed)
            bank.start_task(cfg.rank)
            items = [item for g in groups for item in g]
            # Preserve the exact preselected effective batches, including their internal order.
            with patch.object(training, "batch_groups", lambda *_: iter(groups)):
                stats = training.train_stage(
                    bank, items, device=cfg.device, depth=cfg.train_depth, seed=seed,
                    micro_batch=cfg.micro_batch, effective_batch=cfg.effective_batch, epochs=1,
                    learning_rate=cfg.learning_rate, strength=cfg.strength, stage=stage,
                    microbatch_tokens=cfg.microbatch_tokens, sd_amplitude_lr=cfg.sd_amplitude_lr)
            bank.finish_task()
            if stats["updates"] != len(groups) or stats["tokens"] != sum(len(x.target_ids) for x in items):
                raise ValueError("A capacity test skipped selected training examples.")
            if torch.device(cfg.device).type == "cuda":
                torch.cuda.synchronize()
                stats["peak_reserved"] = torch.cuda.max_memory_reserved()
                stats["peak_allocated"] = torch.cuda.max_memory_allocated()
                stats["free_bytes"] = torch.cuda.mem_get_info()[0]
            records.append(stats)
            event("crg_capacity_stage", method=cfg.method, stage=stage, **stats)
    finally:
        storage_preflight.restore(backend, original)
    return records


def check_profile(cfg, profile, tokens, reference):
    expected = ceil(tokens["train"]["examples"] / cfg.effective_batch) * cfg.epochs
    targets = tokens["train"]["target_tokens"] * cfg.epochs
    if (profile["groups"] != expected or profile["train_tokens"] != targets
            or reference["updates"] != expected or reference["tokens"] != targets
            or reference["padded_tokens"] != profile["padded_tokens"]):
        raise ValueError("The CRG sampler differs from the archived split or completed low-rank training.")


def plan_updates(backend, cfg):
    root = worker.ROOTS["crg"]
    path = Path(cfg.manifest)
    manifest = _read_json(path)
    audit = _read_json(root / "token-audit.json")["crg"]
    reference = _read_json(root / "crg/inflora/training.json")
    order = manifest["orders"][cfg.order]
    if order != reference["meta"]["order"] or len(order) != 10:
        raise ValueError("Unexpected CRG task order.")
    plan = []
    for stage, task in enumerate(order, 1):
        verify_split_hash(path, manifest, task, "train")
        items = encode_split(backend, path, task, "train", cfg.train_cap, cfg.max_length)
        groups, profile = stress_groups(items, cfg, stage)
        check_profile(cfg, profile, audit[task], reference["steps"][str(stage)])
        plan.append(groups)
        event("crg_capacity_profile", task=task, stage=stage, **profile)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Omit for CPU shape enumeration only.")
    args = parser.parse_args()
    configs = [worker.configuration("crg", arm)[1] for arm in args.arms]
    for key in ("manifest", "order", "seed", "max_length", "train_cap", "micro_batch",
                "effective_batch", "epochs", "microbatch_tokens"):
        if len({getattr(cfg, key) for cfg in configs}) != 1:
            raise ValueError(f"Cannot reuse training batches with different {key}.")
    if args.gpu is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(worker.BASE.MODEL_SNAPSHOT), local_files_only=True)
        plan_updates(SimpleNamespace(tokenizer=tokenizer), configs[0])
        return
    check_gpu(args.gpu)
    if args.cache is None or args.work is None:
        parser.error("The GPU test requires the prepared cache and replay directory.")
    receipt = args.work.resolve() / "receipt.json"
    data = _read_json(receipt)
    worker.admit(data, "crg", args.arms[0], receipt.parent)
    relative_runtime.verify_control(data, dataset_hash(receipt))
    backend, _ = storage_preflight.load_packed(worker.BASE.MODEL_SNAPSHOT, args.cache, "cuda",
                                                torch.bfloat16, checkpointing=True)
    event("crg_capacity_load", peak_reserved=torch.cuda.max_memory_reserved(),
          peak_allocated=torch.cuda.max_memory_allocated(), free_bytes=torch.cuda.mem_get_info()[0])
    plan = plan_updates(backend, configs[0])
    for index, cfg in enumerate(configs):
        if index:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with relative_runtime.activate(backend, data, {}):
            records = exercise(backend, cfg, plan)
        event("crg_capacity_complete", method=cfg.method, stages=len(records),
              updates=sum(r["updates"] for r in records), peak_reserved=torch.cuda.max_memory_reserved(),
              peak_allocated=torch.cuda.max_memory_allocated(), includes_load=not index, receipt=dataset_hash(receipt))


if __name__ == "__main__":
    main()
