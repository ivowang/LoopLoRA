"""Immutable inputs for the seed-11 historical-checkpoint drift study."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import torch

from looplora import run
from looplora.backends import model_snapshot
from looplora.prompt_evaluation import check_task, generation_limit, query_signature
from looplora.training import prompt_ids

ROOT = Path("/data0/ziyi/looplora/refinement-drift-seed11")
HERE = Path(__file__).resolve().parent
DEPTH = {"ouro": 4, "inkling": 3}
BENCHMARKS = ("trace", "crg")
PROMPTS = ("hide-prompt", "coda-prompt")
MAIN = ("lora", "o-lora", "sd-lora", "inflora", *PROMPTS, "ours-rank8", "ours-rank32")
ABLATIONS = ("without-fisher", "final-fisher", "fisher24")


def jobs():
    for model in DEPTH:
        for bench in BENCHMARKS:
            for arm in MAIN + (ABLATIONS if model == "ouro" else ()):
                yield model, bench, arm


def read(path):
    return json.loads(path.read_bytes())


def digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked(path, expected):
    if run.dataset_hash(path) != expected:
        raise ValueError(f"SHA-256 mismatch at {path}")
    return path


@lru_cache(maxsize=1)
def ouro_crg():
    return read(HERE.parent / "trace-crg-shared-fisher-seed11/report/summary.json")["benchmarks"]["crg"]


@lru_cache(maxsize=38)
def archive(model, bench, arm):
    if (model, bench, arm) not in jobs():
        raise ValueError("Unknown trajectory.")
    if model == "ouro" and bench == "crg":
        data = ouro_crg()
        record = data["ablations" if arm in ABLATIONS else "methods"][arm]
    else:
        data = read(HERE.parent / "trace-native-ce-seed11/report" / f"{model}-{bench}/{arm}.json")
        record = data["run"]
    return data, record


def config(record):
    c = record["config"]
    return run.Config(**c.get("training", c))


def checkpoint(record, stage):
    files = record["artifacts"]["checkpoints"]
    name = f"stage-{stage}.pt"
    state = files.get(str(stage)) or files[name]
    return Path(config(record).run_dir) / name, state["sha256"]


def response(tokens, budget, stop):
    if not tokens or budget < 1 or stop is None:
        raise ValueError("Expected nonempty reference tokens, generation budget and EOS.")
    add_stop = len(tokens) < budget
    return list(tokens[:budget]) + ([stop] if add_stop else []), add_stop


def batches(lengths, tokens, size):
    if not lengths or min(lengths) < 1 or max(lengths) > tokens or size < 1:
        raise ValueError("Invalid length or token budget.")
    indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    start = 0
    while start < len(indices):
        end = start + min(size, tokens // lengths[indices[start]])
        yield indices[start:end]
        start = end


def verify_run(model, bench, arm, reference, query_sha):
    data, record = archive(model, bench, arm)
    cfg = config(record)
    directory = Path(cfg.run_dir)
    artifacts = record["artifacts"]
    order = data["order"]
    if (cfg.model != model or cfg.train_depth != DEPTH[model] or cfg.seed != 11
            or cfg.auxiliary_depth_weight or cfg.eval_split != "test" or cfg.eval_cap
            or cfg.eval_backend != "vllm" or cfg.train_depth not in cfg.primary_depths
            or cfg.max_length != 2048 or cfg.max_new_tokens or cfg.dtype != "bfloat16"
            or data["samples"] != reference["samples"] or order != reference["order"]
            or len(artifacts["checkpoints"]) != len(order)):
        raise ValueError(f"Settings differ at {directory}")
    disk_cfg = read(directory / "config.json")
    # Legacy Ouro CRG manifests omit keys later added with their default values.
    if config({"config": disk_cfg}) != cfg or (arm in PROMPTS and disk_cfg != record["config"]):
        raise ValueError(f"Configuration mismatch at {directory}")
    hashes = artifacts.get("files", artifacts.get("files_sha256", {}))

    def journal(name):
        expected = hashes.get(f"{bench}/{arm}/{name}") or hashes[name]
        return read(checked(directory / name, expected))

    journal("config.json")
    checkpoints = []
    for stage in range(1, len(order) + 1):
        path, expected = checkpoint(record, stage)
        checked(path, expected)
        checkpoints.append(expected)
        for task in order:
            score = record["matrix"][str(stage)][task]
            if any(score[k] != data["samples"][task][k] for k in ("count", "ids_sha256")):
                raise ValueError(f"Changed test examples in {directory}, stage {stage}.")
        if arm in PROMPTS:
            entry = journal(f"evaluation/stage-{stage}.json")
            if entry["query_cache_sha256"] != query_sha or entry["checkpoint_sha256"] != expected:
                raise ValueError(f"Changed prompt evaluation at {path}")
    return {"archive_sha256": digest(record), "checkpoints": checkpoints}


def prepare(model, bench, output):
    from transformers import AutoTokenizer

    data, record = archive(model, bench, "hide-prompt")
    cfg = config(record)
    manifest = Path(cfg.manifest)
    order = data["order"]
    cache_path = Path(cfg.run_dir).parent / "frozen-queries.pt"
    cache_sha = run.dataset_hash(cache_path)
    runs = {}
    for m, b, arm in jobs():
        if (m, b) == (model, bench):
            runs[arm] = verify_run(model, bench, arm, data, cache_sha)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    expected = query_signature(cfg, manifest, order)
    expected["source_sha256"] = read(Path(cfg.run_dir) / "started.json")["source_sha256"]
    if cache["meta"] != expected or read(manifest)["orders"][cfg.order] != order:
        raise ValueError("Incompatible instruction cache.")
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot(model, cfg.cache_dir)),
                                               trust_remote_code=True, local_files_only=True)
    meta = {"model": model, "bench": bench, "order": order, "runs": runs, "query_cache_sha256": cache_sha,
            "manifest_sha256": expected["manifest_sha256"], "tasks": {}}
    target_files = {}
    for task in order:
        sample = data["samples"][task]
        checked(manifest.parent / task / "test.jsonl", sample["test_sha256"])
        rows = run.evaluation_records(cfg, manifest, task, cfg.train_depth)
        candidate = cache["tasks"][task]
        check_task(candidate, rows, task)
        limit = generation_limit(cfg, task)
        if len(rows) != sample["count"] or candidate["ids_sha256"] != sample["ids_sha256"]:
            raise ValueError("Original evaluation IDs changed.")
        answers, flags, raw_lengths = [], [], []
        for row, prompt in zip(rows, candidate["token_ids"], strict=True):
            if prompt != prompt_ids(tokenizer, row["prompt"], cfg.max_length - limit):
                raise ValueError(f"Different generation prefix at {task}.")
            raw = tokenizer.encode(row["target"], add_special_tokens=False)
            ans, eos = response(raw, limit, tokenizer.eos_token_id)
            answers.append(ans)
            flags.append(eos)
            raw_lengths.append(len(raw))
        target_files[task] = {"answers": answers, "eos": flags}
        meta["tasks"][task] = dict(
            count=len(rows), ids_sha256=sample["ids_sha256"], test_sha256=sample["test_sha256"],
            text_sha256=digest(candidate["token_ids"]), targets_sha256=digest(target_files[task]),
            prompt_tokens=sum(map(len, candidate["token_ids"])), budget=limit, raw_tokens=sum(raw_lengths),
            positions=sum(map(len, answers)) - sum(flags), with_rest=sum(x > 1 for x in raw_lengths),
            truncated=sum(x > limit for x in raw_lengths), eos=sum(flags))
    output.mkdir(parents=True, exist_ok=True)
    run.write_json(output / "targets.json", target_files)
    run.write_json(output / "inputs.json", meta)
    print(f"{model} {bench}: {len(runs)} arms, {sum(v['count'] for v in meta['tasks'].values())} records, "
          f"{sum(v['positions'] for v in meta['tasks'].values())} answer tokens.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DEPTH)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for benchmark in BENCHMARKS:
        prepare(args.model, benchmark, args.root / f"{args.model}-{benchmark}")
