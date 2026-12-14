"""Cache frozen queries and evaluate complete prompt checkpoints with vLLM."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from looplora.backends import load_backend
from looplora.crg_scoring import CRG_TASKS, score_crg_example
from looplora.deferred import _evaluator_identity
from looplora.metrics import summarize_run
from looplora.prompt_runtime import PromptVLLM, load_prompt_config, prediction_matches, query_ids, read_stage_journal
from looplora.prompt_train import (bank_for, checkpoint_identity, query_batches, read_checkpoint, run_order,
                                   train_prompt_run, verify_bank_stage)
from looplora.run import (EVAL_TOKENS, dataset_hash, evaluation_records, event, measured_score, source_hash,
                          verify_split_hash, write_json, write_weights)
from looplora.training import prompt_ids


def query_signature(config, path, order):
    keys = ("model", "dtype", "eval_split", "eval_seed", "eval_cap", "exclude_test_prompt_duplicates",
            "max_length", "max_new_tokens")
    return {key: getattr(config, key) for key in keys} | {
        "order": order, "manifest_sha256": dataset_hash(path), "depth": config.train_depth,
        "source_sha256": source_hash(),
    }


def sample_digest(rows):
    return sha256(json.dumps([row["id"] for row in rows], separators=(",", ":")).encode()).hexdigest()


def generation_limit(config, task):
    return min(config.max_new_tokens or EVAL_TOKENS.get(task, 24), config.max_length - 1)


def check_task(candidate, rows, task):
    if (candidate["ids_sha256"] != sample_digest(rows) or len(candidate["token_ids"]) != len(rows)
            or candidate["features"].ndim != 2 or candidate["features"].shape[0] != len(rows)):
        raise ValueError(f"Frozen query cache sample identities differ for {task}.")


def cached_inputs(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def cache_queries(config, output):
    train = config.training
    data, manifest, order = run_order(train)
    identity = query_signature(train, data, order)
    if output.is_file():
        if cached_inputs(output)["meta"] != identity:
            raise ValueError(f"Query cache belongs to another evaluation recipe at {output}.")
        return
    backend = load_backend(train.model, train.device, getattr(torch, train.dtype), cache_dir=train.cache_dir)
    features = {}
    for task in order:
        verify_split_hash(data, manifest, task, train.eval_split)
        if train.eval_split == "dev" and train.exclude_test_prompt_duplicates:
            verify_split_hash(data, manifest, task, "test")
        rows = evaluation_records(train, data, task, train.train_depth)
        queries = [query_ids(backend.tokenizer, row["prompt"], train.max_length) for row in rows]
        maximum = generation_limit(train, task)
        sources = [prompt_ids(backend.tokenizer, row["prompt"], train.max_length - maximum) for row in rows]
        features[task] = {"ids_sha256": sample_digest(rows), "token_ids": sources,
                          "features": query_batches(backend, queries, train)}
        event("query_cache_task", task=task, split=train.eval_split, examples=len(rows),
              query_tokens=sum(map(len, queries)))
    write_weights(output, {"meta": identity, "tasks": features})


@torch.inference_mode()
def predict_task(engine, bank, config, candidate, task):
    train = config.training
    tokens = candidate["token_ids"]
    query = candidate["features"]
    maximum = generation_limit(train, task)
    result = [None] * len(tokens)
    route_counts = None
    sorted_indices = sorted(range(len(tokens)), key=lambda index: len(tokens[index]), reverse=True)
    start = time.monotonic()
    for offset in range(0, len(tokens), train.eval_batch):
        indices = sorted_indices[offset:offset + train.eval_batch]
        features = query[indices].to(train.device)
        if config.method == "hide-prompt":
            routes = bank.route(features)
            counts = torch.bincount(routes, minlength=bank.stage_count).tolist()
            route_counts = counts if route_counts is None else [a + b for a, b in zip(route_counts, counts, strict=True)]
        prefixes = bank(features)
        inputs = [tokens[index] for index in indices]
        for index, pair in zip(indices, engine.predict(inputs, prefixes, maximum), strict=True):
            result[index] = pair
    event("vllm_generation", method=config.method, depth=train.train_depth, task=task, requests=len(tokens),
          text_tokens=sum(map(len, tokens)), seconds=time.monotonic() - start, route_counts=route_counts)
    return result, route_counts


def score_predictions(rows, outputs, task, path):
    predictions, reasons = zip(*outputs, strict=True)
    details = [{"id": row["id"], "prediction": pred, "finish_reason": reason}
               for row, pred, reason in zip(rows, predictions, reasons, strict=True)]
    outcomes = None
    if task in CRG_TASKS:
        outcomes = [score_crg_example(task, pred, row) for pred, row in zip(predictions, rows, strict=True)]
        for point, (valid, correct) in zip(details, outcomes, strict=True):
            point.update(format_valid=valid, correct=correct)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, details)
    return measured_score(task, rows, predictions, outcomes=outcomes) | {"predictions_sha256": dataset_hash(path)}


def evaluate_prompt(config, config_path, query_path, first, last):
    train = config.training
    depth = train.train_depth
    root = Path(train.run_dir)
    data, manifest, order = run_order(train)
    if not 1 <= first <= last <= len(order):
        raise ValueError("Requested prompt stages are outside the task stream.")
    identity = checkpoint_identity(config)
    evaluator = _evaluator_identity(train) | {"input_mode": "soft_prompt_embeddings",
                                              "max_model_len": train.max_length + config.length}
    cache = cached_inputs(query_path)
    if cache["meta"] != query_signature(train, data, order) or set(cache["tasks"]) != set(order):
        raise ValueError(f"Incompatible query cache {query_path}.")
    cache_digest, config_digest = dataset_hash(query_path), dataset_hash(config_path)
    rows = {}
    for task in order:
        verify_split_hash(data, manifest, task, train.eval_split)
        if train.eval_split == "dev" and train.exclude_test_prompt_duplicates:
            verify_split_hash(data, manifest, task, "test")
        rows[task] = evaluation_records(train, data, task, depth)
        check_task(cache["tasks"][task], rows[task], task)
    directory = root / "evaluation"
    directory.mkdir(exist_ok=True)
    engine = None
    for stage in range(first, last + 1):
        journal = directory / f"stage-{stage}.json"
        checkpoint_path = root / f"stage-{stage}.pt"
        metadata = {"stage": stage, "depth": depth, "checkpoint_sha256": dataset_hash(checkpoint_path),
                    "query_cache_sha256": cache_digest, "config_sha256": config_digest,
                    "source_sha256": identity["source_sha256"], "manifest_sha256": identity["manifest_sha256"],
                    "evaluator": evaluator}
        with journal.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            scores = read_stage_journal(journal, metadata, order)
            predictions = root / "predictions" / f"stage-{stage}"
            scores = {task: point for task, point in scores.items()
                      if prediction_matches(predictions / f"{task}.json", point)}
            if set(scores) == set(order):
                continue
            checkpoint = read_checkpoint(checkpoint_path, stage, identity)
            if engine is None:
                engine_type = PromptVLLM
                if train.model == "inkling":
                    from looplora.inkling_vllm import InklingPromptVLLM

                    engine_type = InklingPromptVLLM
                engine = engine_type(train, config.length)
            bank = bank_for(config, engine.embedding.shape[-1], engine.vocab_size,
                            state=checkpoint["bank"], device=train.device).eval()
            del checkpoint
            verify_bank_stage(config, bank, stage)
            if config.method == "hide-prompt":
                engine.set_head(tuple(parameter.detach() for parameter in bank.head_parameters()))
            for task in order:
                if task in scores:
                    continue
                outputs, routes = predict_task(engine, bank, config, cache["tasks"][task], task)
                destination = predictions / f"{task}.json"
                scores[task] = score_predictions(rows[task], outputs, task, destination)
                if routes is not None:
                    scores[task]["route_counts"] = routes
                write_json(journal, metadata | {"scores": scores})
                event("evaluation", stage=stage, depth=depth, task=task, **scores[task])
            event("deferred_stage_evaluated", stage=stage, depth=depth, run=str(root))
            del bank


def finalize_prompt(config, config_path):
    train = config.training
    depth = train.train_depth
    depth_key = str(depth)
    root = Path(train.run_dir)
    data, _, order = run_order(train)
    training = json.loads((root / "training.json").read_bytes())
    identity = checkpoint_identity(config)
    if (training["done"] != len(order) or training["meta"]["order"] != order
            or any(training["meta"][key] != value for key, value in identity.items())):
        raise ValueError("Training did not complete under the declared prompt recipe.")
    frozen = json.loads(Path(train.frozen_reference).read_bytes())["scores"]["0"][depth_key]
    samples = {task: (len(rows), sample_digest(rows))
               for task in order if (rows := evaluation_records(train, data, task, depth))}
    for task in order:
        if (frozen[task]["count"], frozen[task]["ids_sha256"]) != samples[task]:
            raise ValueError("Prompt evaluation uses a different test set from the frozen reference.")
    scores = {"0": {depth_key: frozen}}
    for stage, task in enumerate(order, start=1):
        metadata = {"stage": stage, "depth": depth, "config_sha256": dataset_hash(config_path),
                    "checkpoint_sha256": dataset_hash(root / f"stage-{stage}.pt"),
                    "manifest_sha256": identity["manifest_sha256"], "source_sha256": identity["source_sha256"]}
        records = read_stage_journal(root / "evaluation" / f"stage-{stage}.json", metadata, order)
        if (training["steps"][str(stage)]["task"] != task or set(records) != set(order)
                or any((records[t]["count"], records[t]["ids_sha256"]) != samples[t] for t in order)):
            raise ValueError(f"Prompt stage {stage} does not cover all prescribed tasks and samples.")
        scores[str(stage)] = {depth_key: records}
    result = {"meta": training["meta"], "scores": scores, "steps": training["steps"],
              "summary": summarize_run(scores, order, (depth,), depth)}
    write_json(root / "results.json", result)
    event("complete", run=str(root), summary=result["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "queries", "evaluate", "finalize"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int)
    args = parser.parse_args()
    config = load_prompt_config(args.config)
    if args.action == "train":
        train_prompt_run(config)
    elif args.action == "finalize":
        finalize_prompt(config, args.config)
    elif args.queries is None:
        parser.error("--queries is required to prepare or use an evaluation query cache.")
    elif args.action == "queries":
        cache_queries(config, args.queries)
    else:
        order = run_order(config.training)[2]
        evaluate_prompt(config, args.config, args.queries, args.first, args.last or len(order))


if __name__ == "__main__":
    main()
