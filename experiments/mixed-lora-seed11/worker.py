"""Single-optimizer mixed LoRA on the same examples, model and evaluation protocol as sequential LoRA."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from importlib import import_module
from itertools import accumulate
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch

from looplora import deferred, run, training
from .protocol import BENCHMARKS, HERE, MODELS, ROOT, archive, digest, plan, read, reference

CACHE = ROOT.parent / "trace-native-ce-seed11/performance/inkling-single"
REUSE = import_module("experiments.trace-native-ce-seed11.vllm_stage_reuse")


def optimizer(bank, cfg):
    bank.backend.model.train()
    params = [p for p in bank.backend.model.parameters() if p.requires_grad]
    if (bank.method != training.METHODS["lora"] or not params
            or set(map(id, params)) != {id(p) for part in bank.parts() for p in part.branches.parameters()}):
        raise ValueError("Expected only plain LoRA factors to be trainable.")
    return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0,
                             fused=torch.device(cfg.device).type == "cuda")


def update(bank, opt, group, cfg):
    """Same loss, accumulation, clipping and AdamW step as training.train_stage for plain LoRA."""
    n_tgt = sum(len(x.target_ids) for x in group)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=cfg.device)
    padded = 0
    for subset in training.microbatches(group, cfg.micro_batch, cfg.microbatch_tokens):
        batch = training.pack_examples(subset, bank.backend.tokenizer.pad_token_id, cfg.device)
        with training._autocast(bank, cfg.device):
            loss, _ = training.readout_losses(bank.backend, batch, cfg.train_depth, 0.)
        (loss / n_tgt).backward()
        total += loss.detach()
        padded += batch.ids.numel()
    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1., error_if_nonfinite=True)
    opt.step()
    return dict(target_tokens=n_tgt, padded_tokens=padded, batch_loss=float(total) / n_tgt,
                grad_norm=float(norm))


def prepare(model, bench):
    cfg, tasks, history = reference(model, bench)
    samples = archive(model, bench)[0]["samples"]
    path = Path(cfg.manifest)
    manifest = read(path)
    if manifest["orders"][cfg.order] != tasks:
        raise ValueError("Unexpected task identities.")
    train_ids = {}
    for task in tasks:
        for split in ("train", "test"):
            run.verify_split_hash(path, manifest, task, split)
            if run.dataset_hash(path.parent / task / f"{split}.jsonl") != samples[task][split + "_sha256"]:
                raise ValueError(f"{task} {split} differs from the sequential comparison.")
        rows = run.load_rows(path, task, "train", cfg.train_cap)
        if len(rows) != samples[task]["train_count"]:
            raise ValueError(f"Changed train cap for {task}.")
        train_ids[task] = digest([row["id"] for row in rows])
    counts = [row["train_examples"] for row in history]
    batches = plan(counts, cfg.effective_batch, cfg.epochs, cfg.seed)
    cuts = list(accumulate(r["updates"] for r in history))
    if sum(map(len, batches)) != cuts[-1]:
        raise ValueError("Update budget differs from sequential LoRA.")
    signature = run.signature_for_evaluation(cfg, run.dataset_hash(path))
    frozen = run.read_frozen_reference(cfg.frozen_reference, signature, backend="vllm")
    if frozen is None or any(any(frozen[str(cfg.train_depth)][t][k] != samples[t][k]
                                 for k in ("count", "ids_sha256")) for t in tasks):
        raise ValueError("Missing or incompatible frozen reference.")
    meta = dict(config=run.configuration_settings(cfg), evaluation=signature, order=tasks,
                source_sha256=run.source_hash(), mixed_source={f: run.dataset_hash(HERE / f)
                for f in ("protocol.py", "worker.py")}, torch=str(torch.__version__),
                scheme="offline_joint_lora", optimizer="continuous_adamw", budget_cuts=cuts,
                train_ids_sha256=train_ids, plan_sha256=digest(batches),
                epoch_size=len(batches[0]), history_sha256=digest(history),
                task_coverage=dict(Counter(len({t for t, _ in g}) for epoch in batches for g in epoch)))
    return cfg, json.loads(json.dumps(meta)), history, batches


def encode(backend, cfg, history):
    data = []
    for row in history:
        examples = run.encode_split(backend, Path(cfg.manifest), row["task"], "train",
                                    cfg.train_cap, cfg.max_length)
        tokens = sum(len(e.target_ids) for e in examples)
        if (len(examples) != row["train_examples"] or tokens * cfg.epochs != row["tokens"]
                or [tokens] * cfg.epochs != row["target_tokens_by_epoch"]
                or len(examples) * cfg.epochs != row["example_exposures"]):
            raise ValueError(f"Changed encoded example or token budget for {row['task']}.")
        data.append(examples)
    return data


@contextmanager
def runtime(cfg, bench, directory):
    torch.manual_seed(cfg.seed)
    if cfg.model == "ouro":
        yield run.load_backend(cfg.model, cfg.device, getattr(torch, cfg.dtype),
                               cache_dir=cfg.cache_dir, checkpointing=cfg.activation_checkpointing)
        return
    packed = import_module("experiments.trace-native-ce-seed11.packed_training")
    work = CACHE / "relative-01"
    proof = read(work / "receipt.json")
    proof_hash = run.dataset_hash(work / "receipt.json")
    packed.admit(proof, bench, "lora", work)
    packed.relative_runtime.verify_control(proof, proof_hash)
    backend, evidence = packed.storage.load_packed(packed.BASE.MODEL_SNAPSHOT, CACHE, cfg.device,
                                                  torch.bfloat16, checkpointing=cfg.activation_checkpointing)
    record = {"preflight_sha256": proof_hash, "weights": evidence}
    with packed.relative_runtime.activate(backend, proof, record):
        run.write_json(directory / "frozen-storage.json", record)
        yield backend
    packed.relative_runtime.verify_binding(record, proof_hash)
    run.write_json(directory / "frozen-storage.json", {**record, "status": "passed"})


def checkpoint(path, meta, row, index, bank):
    state = dict(config=meta["config"], evaluation=meta["evaluation"], bank=bank.export(),
                 done=index, mixed_sha256=digest(meta), update=row["update"])
    run.write_weights(path, state)
    return run.dataset_hash(path)


def fit(backend, cfg, meta, history, batches):
    directory = Path(cfg.run_dir)
    resume = directory / "resume.pt"
    data = encode(backend, cfg, history)
    bank = training.AdapterBank(backend, training.METHODS[cfg.method], cfg.train_depth, cfg.half_life,
                                cfg.continuation, cfg.survival)
    torch.manual_seed(cfg.seed * 1009 + 1)
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.exists() else None
    if state:
        if state["meta"] != meta:
            raise ValueError("Refusing to resume a different study.")
        bank.restore(state["bank"])
    bank.start_task(cfg.rank)
    opt = optimizer(bank, cfg)
    trainable = sum(p.numel() for p in opt.param_groups[0]["params"])
    if {row["trainable_parameters"] for row in history} != {trainable}:
        raise ValueError("LoRA parameter budget differs from the original training.")
    rows, hashes = [], {}
    if state:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rows, hashes = state["rows"], state["hashes"]
        if any(run.dataset_hash(directory / f"stage-{i}.pt") != h for i, h in hashes.items()):
            raise ValueError("A previously committed budget checkpoint changed.")
        run.event("resumed", update=len(rows))
    progress = dict(meta=meta, trainable_parameters=trainable, rows=rows, hashes=hashes)
    cuts = meta["budget_cuts"]
    elapsed = rows[-1]["seconds"] if rows else 0.
    start = time.monotonic()
    updates = [(i, g) for i, epoch in enumerate(batches, 1) for g in epoch]
    for step, (epoch, group) in enumerate(updates, 1):
        if step <= len(rows):
            continue
        items = sorted((data[t][i] for t, i in group), key=lambda x: len(x.ids))
        row = dict(update=step, epoch=epoch, examples=len(items), tasks=len({t for t, _ in group}),
                   **update(bank, opt, items, cfg))
        row.update(seconds=round(time.monotonic() - start + elapsed, 3), peak_bytes=torch.cuda.max_memory_allocated())
        rows.append(row)
        if step == 1 or step % 10 == 0 or step in cuts:
            run.event("training", **row)
        if step in cuts:
            index = cuts.index(step) + 1
            hashes[str(index)] = checkpoint(directory / f"stage-{index}.pt", meta, row, index, bank)
        # Keep the last nonempty interval replayable until the Inkling runtime
        # has checked its execution counters on context exit.
        if step < cuts[-1] and (step % 50 == 0 or step in cuts):
            run.write_weights(resume, dict(**progress, bank=bank.export(), optimizer=opt.state_dict(),
                                           rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            run.write_json(directory / "progress.json", progress)
    if (len(rows) != cuts[-1] or len(hashes) != len(cuts)
            or sum(r["examples"] for r in rows) != sum(r["example_exposures"] for r in history)
            or sum(r["target_tokens"] for r in rows) != sum(r["tokens"] for r in history)):
        raise ValueError("Training budget mismatch.")
    return progress


def train(cfg, bench, meta, history, batches):
    directory = Path(cfg.run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = directory / "started.json"
        if started.exists():
            if read(started)["meta"] != meta:
                raise ValueError("Existing study has a different signature.")
            if (directory / "training.json").exists():
                run.event("already_trained", run=cfg.run_dir)
                return
        else:
            git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            run.write_json(directory / "config.json", run.configuration_recipe(cfg))
            run.write_json(started, dict(meta=meta, git=git, gpu=os.environ["CUDA_VISIBLE_DEVICES"]))
        with runtime(cfg, bench, directory) as backend:
            progress = fit(backend, cfg, meta, history, batches)
        run.write_json(directory / "training.json", progress)
        run.write_json(directory / "progress.json", progress)
        run.event("trained", run=cfg.run_dir, updates=len(progress["rows"]))


def evaluate(cfg, meta, first, last):
    directory = Path(cfg.run_dir)
    progress = read(directory / ("training.json" if (directory / "training.json").exists() else "progress.json"))
    if progress["meta"] != meta or not 1 <= first <= last <= len(meta["order"]):
        raise ValueError("Incompatible evaluator or checkpoint interval.")
    for index in range(first, last + 1):
        path = directory / f"stage-{index}.pt"
        if run.dataset_hash(path) != progress["hashes"][str(index)]:
            raise ValueError(f"Budget checkpoint {index} is not committed.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["mixed_sha256"] != digest(meta) or state["update"] != meta["budget_cuts"][index - 1]:
            raise ValueError(f"Invalid budget checkpoint {index}.")
    with patch.object(deferred, "_Run", REUSE.ArchivedRun):
        deferred.evaluate_depth(cfg, cfg.train_depth, first_stage=first, last_stage=last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "evaluate"])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("bench", choices=BENCHMARKS)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int)
    args = parser.parse_args()
    cfg, meta, history, batches = prepare(args.model, args.bench)
    if args.action == "check":
        run.event("checked", model=cfg.model, bench=args.bench, coverage=meta["task_coverage"],
                  steps=meta["budget_cuts"], plan=meta["plan_sha256"])
        return
    if torch.cuda.device_count() != 1 or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Run through launch.sh with one visible GPU.")
    if args.action == "train":
        train(cfg, args.bench, meta, history, batches)
    else:
        evaluate(cfg, meta, args.first, args.last or len(history))


if __name__ == "__main__":
    main()
