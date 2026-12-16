"""Recompute each mixed batch and rescore every vLLM generation before publishing."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from looplora import run, training
from looplora.backends import model_snapshot
from looplora.reproduce import require_digest, write_if_unset
from . import report, worker
from .protocol import BENCHMARKS, HERE, MODELS, archive, digest, read

ARCHIVE = import_module("experiments.trace-crg-seven-methods-seed11.report")


def length_pairs(data):
    return [[[len(x.ids), len(x.target_ids)] for x in task] for task in data]


def replay_batches(data, cfg, batches, rows):
    """Independently recover committed examples, padding and answer lengths from the training data."""
    step = micro = peak_target = peak_padded = 0
    for epoch, groups in enumerate(batches, 1):
        for group in groups:
            if step >= len(rows):
                break
            row = rows[step]
            step += 1
            items = sorted((data[t][i] for t, i in group), key=lambda x: len(x.ids))
            padded = target = 0
            for subset in training.microbatches(items, cfg.micro_batch, cfg.microbatch_tokens):
                micro += 1
                n = max(len(x.ids) for x in subset) * len(subset)
                k = sum(len(x.target_ids) for x in subset)
                if len(subset) > cfg.micro_batch or n > cfg.microbatch_tokens:
                    raise ValueError("Microbatch exceeds the sequential LoRA limits.")
                peak_padded = max(peak_padded, n)
                peak_target = max(peak_target, k)
                padded += n
                target += k
            expected = dict(update=step, epoch=epoch, examples=len(group), tasks=len({t for t, _ in group}),
                            target_tokens=target, padded_tokens=padded)
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Incorrect examples or token accounting at update {step}.")
    if step != len(rows):
        raise ValueError("Unexpected unplanned updates.")
    return dict(microbatches=micro, max_microbatch_padded_tokens=peak_padded,
                max_microbatch_target_tokens=peak_target,
                lengths_sha256=digest(length_pairs(data)))


def geometry(model):
    indices = range(24) if model == "ouro" else range(6, 18)
    return {f"core.{i}.{p}_proj": ((2048, 2048) if model == "ouro" else (2304, 3072 if p == "q" else 1024))
            for i in indices for p in ("q", "v")}


def factors(bank, shapes):
    if bank.keys() != shapes.keys():
        raise ValueError("Unexpected Q/V projections.")
    full = sha256()
    for name, record in sorted(bank.items()):
        if set(record) != {"all"} or set(record["all"]) != {"branches"} or len(record["all"]["branches"]) != 1:
            raise ValueError("Expected one LoRA pair per projection.")
        branch, = record["all"]["branches"]
        width, output = shapes[name]
        if set(branch) != {"a", "b"} or branch["a"].shape != (8, width) or branch["b"].shape != (output, 8):
            raise ValueError("Unexpected rank or factor shapes.")
        full.update(name.encode())
        for key in ("a", "b"):
            tensor = branch[key]
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() or not torch.count_nonzero(tensor):
                raise ValueError(f"Invalid LoRA tensor at {name}/{key}.")
            full.update(tensor.contiguous().numpy().tobytes())
    return full.hexdigest()


def check_checkpoint(backend, progress, index):
    key = str(index)
    meta = progress["meta"]
    path = backend.checkpoint(index)
    checksum = progress["hashes"][key]
    state = torch.load(require_digest(path, checksum), map_location="cpu", weights_only=True)
    backend.check_protocol(state, path, checkpoint=True)
    if (state["done"] != index or state["mixed_sha256"] != digest(meta)
            or state["update"] != meta["budget_cuts"][index - 1]
            or run.tensor_bytes(state["bank"]) != 4 * progress["trainable_parameters"]):
        raise ValueError(f"Invalid mixed checkpoint {index}.")
    factor_hash = factors(state["bank"], geometry(backend.config.model))
    return dict(update=state["update"], checkpoint_sha256=checksum, factors_sha256=factor_hash)


def scores(backend, checkpoints):
    depth = backend.config.train_depth
    matrix = {}
    for key, checkpoint in checkpoints.items():
        i = int(key)
        expected = backend.shard_metadata(i, depth, checkpoint["checkpoint_sha256"])
        row = backend.read_shard(i, depth, expected, complete=True)
        for task in backend.order:
            path = backend.predictions(i, depth) / f"{task}.json"
            examples = run.evaluation_records(backend.config, backend.manifest, task, depth)
            ARCHIVE.audit_predictions(path, task, examples, row[task])
            if "panel" in row[task]:
                indices = run.panel_indices(examples, backend.config.panel_cap, backend.config.eval_seed)
                records = read(path)
                panel = run.measured_score(task, [examples[j] for j in indices],
                                           [records[j]["prediction"] for j in indices])
                if panel != row[task]["panel"]:
                    raise ValueError("Panel score mismatch.")
        matrix[key] = row
        checkpoint.update(journal_sha256=run.dataset_hash(backend.journal(i, depth)), scores_sha256=digest(row))
        run.event("rescored", benchmark=backend.root.parent.name, step=checkpoint["update"],
                  count=sum(p["count"] for p in row.values()))
    return matrix


def audit(model, bench, *, progress_only=False):
    from transformers import AutoTokenizer

    cfg, meta, history, batches = worker.prepare(model, bench)
    folder = Path(cfg.run_dir)
    source, sequential = archive(model, bench)
    config = read(folder / "config.json")
    started = read(folder / "started.json")
    path = folder / ("progress.json" if progress_only else "training.json")
    progress = read(path)
    if (meta != started["meta"] or meta != progress["meta"]
            or config != dict(sequential["config"], run_dir=cfg.run_dir)
            or {r["trainable_parameters"] for r in history} != {progress["trainable_parameters"]}):
        raise ValueError("Mismatched mixed LoRA run.")
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot(model, cfg.cache_dir)), local_files_only=True,
                                               trust_remote_code=model == "ouro")
    examples = worker.encode(SimpleNamespace(tokenizer=tokenizer), cfg, history)
    rows = progress["rows"]
    replay = replay_batches(examples, cfg, batches, rows)
    evaluator = worker.REUSE.ArchivedRun(cfg)
    frozen = read(Path(cfg.frozen_reference))["meta"]["evaluator"]
    ARCHIVE.verify_evaluator(evaluator.evaluator, frozen, folder)
    if (model, bench) != ("ouro", "crg") and evaluator.evaluator != frozen:
        raise ValueError("Native vLLM source differs from the reference.")
    completed = sum(cut <= len(rows) for cut in meta["budget_cuts"])
    if set(progress["hashes"]) != {str(i) for i in range(1, completed + 1)}:
        raise ValueError("Wrong number of published checkpoints.")
    checkpoints = {str(i): check_checkpoint(evaluator, progress, i) for i in range(1, completed + 1)}
    run.event("replayed", updates=len(rows), checkpoints=completed, **replay)
    if progress_only:
        return
    budget = report.audit_budget(history, batches, rows)
    storage = None
    if model == "inkling":
        storage = read(folder / "frozen-storage.json")
        packed = import_module("experiments.trace-native-ce-seed11.packed_training")
        if (storage["status"] != "passed" or storage["weights"]["state_sha256"] != packed.storage.STATE_SHA256
                or storage["weights"]["checked"] != 693 or storage["weights"]["expanded"] != 40
                or storage["preflight_sha256"] != packed.relative_runtime.proof_digest(storage)):
            raise ValueError("Incomplete Inkling training provenance.")
        packed.relative_runtime.verify_binding(storage, storage["preflight_sha256"])
    matrix = scores(evaluator, checkpoints)
    metrics = report.summarize(matrix, source["samples"], bench)
    log = report.encode_csv(rows)
    data = dict(config=config, meta=meta, git=started["git"], training_sha256=run.dataset_hash(path),
                evaluator=evaluator.evaluator, frozen_evaluator_source=frozen["source_sha256"],
                trainable_parameters=progress["trainable_parameters"], storage=storage, replay=replay,
                log_sha256=sha256(log.encode()).hexdigest(), budget=budget, checkpoints=checkpoints,
                matrix=matrix, final=matrix[str(len(history))], metrics=metrics,
                sequential_average=sequential["metrics"]["average"], swanlab=read(folder / "swanlab.json"))
    if data["swanlab"] != read(HERE / "swanlab-runs.json")[f"{model}/{bench}/lora-mixed"]:
        raise ValueError("Incorrect SwanLab identity.")
    report.verify(model, bench, data, log)
    stem = f"{model}-{bench}"
    report.LOGS.mkdir(exist_ok=True)
    report.REPORT.mkdir(exist_ok=True)
    (report.LOGS / f"{stem}.csv").write_text(log)
    write_if_unset(report.REPORT / f"{stem}.json", data)
    (report.REPORT / f"{stem}.md").write_text(report.render(model, bench, data))
    report.published(model, bench)
    lengths = report.LOGS / "lengths" / f"{stem}.json"
    lengths.parent.mkdir(exist_ok=True)
    body = ",\n".join(json.dumps(task, separators=(",", ":")) for task in length_pairs(examples))
    lengths.write_text("[\n" + body + "\n]\n")
    if digest(read(lengths)) != replay["lengths_sha256"]:
        raise ValueError("The archived token lengths differ from the training data.")
    write_if_unset(folder / "results.json", data)
    run.event("published", model=model, bench=bench, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("bench", choices=BENCHMARKS)
    parser.add_argument("--progress-only", action="store_true")
    args = parser.parse_args()
    audit(args.model, args.bench, progress_only=args.progress_only)
