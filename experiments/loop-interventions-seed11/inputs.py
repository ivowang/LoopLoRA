"""Frozen checkpoints and the common, de-duplicated development panel."""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

import torch
from looplora import run, training
from looplora.backends import model_snapshot
from looplora.reproduce import require_digest, write_if_unset

protocol = import_module("experiments.refinement-drift-seed11.protocol")
results = import_module("experiments.fisher-paths-seed11.results")
HERE = Path(__file__).resolve().parent
ROOT = Path("/data0/ziyi/looplora") / HERE.name
MODELS, BENCH = tuple(protocol.DEPTH), protocol.BENCHMARKS
BASE = "without-fisher"
ARMS = (BASE, "lora", "o-lora", "sd-lora", "inflora", "ours-rank8")
read, digest, depth = protocol.read, protocol.digest, protocol.DEPTH
sha = run.dataset_hash


@lru_cache(None)
def record(model, bench, arm=BASE):
    if arm in results.LABELS:
        data = results.validated(model, bench, arm)
        rec = data["run"]
    else:
        data, rec = protocol.archive(model, bench, arm)
    cfg = protocol.config(rec)
    if (cfg.model != model or cfg.seed != 11 or cfg.rank != 8 or cfg.train_depth != depth[model]
            or cfg.max_length != 2048 or cfg.auxiliary_depth_weight or cfg.max_new_tokens
            or cfg.eval_backend != "vllm" or cfg.eval_seed != 3417 or cfg.calibration_cap != 128
            or (arm == BASE and (cfg.method != "shared_fisher_lora" or cfg.strength))
            or data["order"] != read(Path(cfg.manifest))["orders"][cfg.order]):
        raise ValueError(f"Incompatible trajectory {model}/{bench}/{arm}.")
    return rec


def config(model, bench, arm=BASE):
    return protocol.config(record(model, bench, arm))


def order(model, bench):
    cfg = config(model, bench)
    return read(Path(cfg.manifest))["orders"][cfg.order]


def checkpoint(model, bench, arm, i):
    return protocol.checkpoint(record(model, bench, arm), i)


@lru_cache(4)
def bank(model, bench, arm, i):
    path = require_digest(*checkpoint(model, bench, arm, i))
    item = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if item["done"] != i or len(item["bank"]) != {"ouro": 48, "inkling": 24}[model]:
        raise ValueError(f"Unexpected state {path}.")
    return item["bank"]


def token_pair(tok, row, maximum, limit):
    prompt = training.prompt_ids(tok, row["prompt"], maximum - limit)
    answer = tok.encode(row["target"], add_special_tokens=False)[:limit]
    if not answer:
        raise ValueError("Empty reference.")
    return prompt, answer


def reserve(questions, used, cap):
    keep = []
    for j, tokens in enumerate(questions):
        if len(tokens) != len(used):
            raise ValueError("Expected a token prefix from each backbone.")
        if not any(x in pool for x, pool in zip(tokens, used, strict=True)):
            for x, pool in zip(tokens, used, strict=True):
                pool.add(x)
            keep.append(j)
            if len(keep) == cap:
                break
    return keep


def ids_hash(ids):
    return sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def rows(model, bench, task, split):
    mp = Path(config(model, bench).manifest)
    require_digest(mp.parent / task / (split + ".jsonl"), read(mp)["tasks"][task]["splits"][split]["sha256"])
    return run.load_rows(mp, task, split)


def prepare_tokens(model, bench):
    from transformers import AutoTokenizer

    cfg = config(model, bench)
    mp = Path(cfg.manifest)
    log = read(Path(cfg.run_dir) / "training.json")
    require_digest(mp, log["meta"]["evaluation"]["manifest_sha256"])
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot(model, cfg.cache_dir)),
                                               trust_remote_code=True, local_files_only=True)
    tasks = order(model, bench)
    blocked, taken, forbidden = set(), set(), set()
    source = {}
    for task in tasks:
        for split in ("train", "calibration", "test"):
            for row in rows(model, bench, task, split):
                blocked.add(run.normalized_prompt(row))
                p = training.prompt_ids(tokenizer, row["prompt"], cfg.max_length - run.EVAL_TOKENS[task])
                forbidden.add(digest(p))
                if split != "test":
                    e = training.encode_pair(tokenizer, row, cfg.max_length)
                    if e:
                        forbidden.add(digest(e.ids[:-len(e.target_ids)]))
    with (HERE / "eligible.csv").open() as f:
        expected = {row["task"]: row for row in csv.DictReader(f) if row["bench"] == bench}
    for task in tasks:
        dev = rows(model, bench, task, "dev")
        candidates = []
        limit = run.EVAL_TOKENS[task]
        for row in sorted(dev, key=lambda r: sha256(f'3417:{r["id"]}'.encode()).digest()):
            key = run.normalized_prompt(row)
            if key and key not in blocked and key not in taken:
                taken.add(key)
                p, a = token_pair(tokenizer, row, cfg.max_length, limit)
                candidates.append(dict(id=row["id"], prefix=digest(p), answer=digest(a), np=len(p), na=len(a)))
        if (len(candidates) != int(expected[task]["eligible"])
                or ids_hash([x["id"] for x in candidates[:128]]) != expected[task]["ids_sha256"]):
            raise ValueError("Different preselected prompt list.")
        source[task] = candidates
        print(model, bench, task, len(candidates), flush=True)
    write_if_unset(ROOT / f"tokens-{model}-{bench}.json", dict(
        manifest=sha(mp), tasks=source, forbidden=sorted(forbidden)))


def assemble(bench):
    info = [read(ROOT / f"tokens-{m}-{bench}.json") for m in MODELS]
    if len({x["manifest"] for x in info}) != 1:
        raise ValueError("Different benchmark manifests.")
    used = [set(x["forbidden"]) for x in info]
    panel = {}
    for task in order(MODELS[0], bench):
        data = [x["tasks"][task] for x in info]
        ids = [x["id"] for x in data[0]]
        if ids != [x["id"] for x in data[1]] or len(set(ids)) != len(ids):
            raise ValueError("Mismatched development prompts.")
        keep = reserve([(x["prefix"], y["prefix"]) for x, y in zip(*data, strict=True)], used, 128)
        panel[task] = dict(ids=[ids[i] for i in keep], replaced=len(set(range(min(128, len(ids)))) - set(keep)))
        for model, table in zip(MODELS, data, strict=True):
            panel[task][model] = dict(
                inputs=digest([table[i] for i in keep]),
                prompts=sum(table[i]["np"] for i in keep), answers=sum(table[i]["na"] for i in keep))
        print(bench, task, len(keep), panel[task]["replaced"], panel[task][MODELS[0]]["prompts"],
              panel[task][MODELS[1]]["prompts"], flush=True)
    write_if_unset(ROOT / f"panel-{bench}.json", dict(tasks=panel, manifest=info[0]["manifest"]))


def panel(model, bench, task, tokenizer):
    cfg = config(model, bench)
    panel = read(ROOT / f"panel-{bench}.json")
    require_digest(Path(cfg.manifest), panel["manifest"])
    group = panel["tasks"][task]
    by_id = {x["id"]: x for x in rows(model, bench, task, "dev")}
    examples = [by_id[k] for k in group["ids"]]
    pairs = [token_pair(tokenizer, row, cfg.max_length, run.EVAL_TOKENS[task]) for row in examples]
    receipt = [dict(id=r["id"], prefix=digest(p), answer=digest(a), np=len(p), na=len(a))
               for r, (p, a) in zip(examples, pairs, strict=True)]
    if digest(receipt) != group[model]["inputs"]:
        raise ValueError("Unmatched prompt or reference tokens.")
    return examples, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*MODELS, "assemble", "verify"))
    args = parser.parse_args()
    for b in BENCH:
        if args.action == "assemble":
            assemble(b)
        elif args.action == "verify":
            for m in MODELS:
                for arm in ARMS:
                    for i in range(1, len(order(m, b)) + 1):
                        bank(m, b, arm, i)
                    print(m, b, arm, "verified", flush=True)
        else:
            prepare_tokens(args.action, b)
