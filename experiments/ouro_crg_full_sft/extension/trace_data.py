"""Verify the native TRACE manifest and independently reconstruct the training schedule."""

import argparse
from functools import cache
import json
from pathlib import Path
import random
import unicodedata

from looplora.data import ORDERS
from looplora.scoring import task_metric
from ..analysis import SEEDS
from ..audit import require
from ..common import BATCH, CONTEXT, HERE, SEED, digest, log, read, sha, snapshot, stage_seed, verify_model, write

EXT = HERE/"extension"
TRACE = HERE.parent/"trace-order1-seed11/trace-manifest.json"
NATIVE = HERE.parent/"trace-native-ce-seed11/report/ouro-trace/lora.json"
TRACE_SHA = "dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531"
NATIVE_SHA = "62b4d48f8ea9947f97d636a43a8ab2fa12f8c5f25754d9862034fe682a151786"
DEPTHS = (1, 2, 3, 4)
ORDER = ORDERS["trace"]["order1"]
CAPS = dict(zip(ORDER, (12, 12, 192, 64, 12, 24, 24, 128), strict=True))
STAGES = tuple(range(len(ORDER)+1))
TEST_N = 7794
FORMAL_UPDATES = 2220
EPOCHS = 5
PILOT_TASKS = ORDER[:3]
PILOT_TRAIN, PILOT_DEV, PILOT_EPOCHS = 512, 256, 2
PADDING_LIMIT = 8192


@cache
def reference():
    require(sha(TRACE) == TRACE_SHA and sha(NATIVE) == NATIVE_SHA, "Main TRACE references changed")
    manifest, archive = read(TRACE), read(NATIVE)
    require(archive["order"] == manifest["orders"]["order1"] == list(ORDER)
            and archive["seed"] == manifest["seed"] == SEED and archive["auxiliary_depth_weight"] == 0
            and sum(x["count"] for x in archive["samples"].values()) == TEST_N, "Unexpected TRACE study")
    for task in ORDER:
        info = manifest["tasks"][task]
        sample = archive["samples"][task]
        require(sample["metric"] == info["metric"] == task_metric(task)
                and sample["count"] == info["splits"]["test"]["count"]
                and sample["train_count"] == info["splits"]["train"]["count"]
                and all(sample[f"{split}_sha256"] == info["splits"][split]["sha256"]
                        for split in ("train", "test")), f"Unexpected sample split for {task}")
    return manifest["tasks"], archive


def verify_data(root):
    manifest, _ = reference()
    require(sha(root/"trace/manifest.json") == TRACE_SHA, "Wrong TRACE manifest")
    for task, entry in manifest.items():
        for split, item in entry["splits"].items():
            require(sha(root/"trace"/task/f"{split}.jsonl") == item["sha256"],
                    f"Source changed for {task}/{split}")


def rows(root, task, split):
    manifest, archive = reference()
    entry = manifest[task]["splits"][split]
    path = root/"trace"/task/f"{split}.jsonl"
    require(sha(path) == entry["sha256"], f"Wrong {task} {split} split")
    examples = [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]
    ids = [v["id"] for v in examples]
    require(len(examples) == len(set(ids)) == entry["count"], f"Bad {task} IDs")
    if split == "test":
        require(digest(ids) == archive["samples"][task]["ids_sha256"], "TRACE test order mismatch")
    return examples


def dev_rows(root, task):
    def normalized(x):
        return " ".join(unicodedata.normalize("NFKC", x["prompt"]).split())
    excluded = {normalized(r) for r in rows(root, task, "test")}
    return [x for x in rows(root, task, "dev") if normalized(x) not in excluded][:PILOT_DEV]


def plan(lengths, seed, k, epochs, limit):
    """Use lengths and row indices only. No model, optimizer or training helper is loaded."""
    rng = random.Random(stage_seed(seed, k))
    batches, budgets = [], []
    for _ in range(epochs):
        order = list(range(len(lengths)))
        rng.shuffle(order)
        for offset in range(0, len(order), BATCH*16):
            window = sorted(order[offset:offset+BATCH*16], key=lambda i: lengths[i][0])
            groups = [window[i:i+BATCH] for i in range(0, len(window), BATCH)]
            rng.shuffle(groups)
            for group in groups:
                micros = []
                for idx in group:
                    if not micros or (len(micros[-1])+1)*lengths[idx][0] > limit:
                        micros.append([])
                    micros[-1].append(idx)
                padded = [len(m)*lengths[m[-1]][0] for m in micros]
                require(max(padded) <= limit, "Microbatch budget exceeded")
                batches.append(group)
                budgets.append((sum(lengths[j][1] for j in group), padded))
    return dict(updates=len(batches), example_exposures=len(lengths)*epochs,
                schedule_sha256=digest(batches), step_budgets_sha256=digest(budgets),
                tokens=sum(x[0] for x in budgets), padded_tokens=sum(sum(x[1]) for x in budgets),
                microbatches=sum(len(x[1]) for x in budgets),
                max_micro=max(max(x[1]) for x in budgets))


def reconstruct(root, limit):
    from tokenizers import Tokenizer
    verify_model()
    verify_data(root)
    tokenizer = Tokenizer.from_file(str(snapshot()/"tokenizer.json"))
    _, archive = reference()
    tasks = {}
    for k, task in enumerate(ORDER, 1):
        budget = archive["run"]["training"][str(k)]
        splits = {}
        for split in ("train", "test", "dev"):
            examples = dev_rows(root, task) if split == "dev" else rows(root, task, split)
            def size(text):
                return 1+len(tokenizer.encode(text, add_special_tokens=False).ids)
            lengths = [(size(x["prompt"]), size(x["target"])) for x in examples]
            usable = [(min(p+t, CONTEXT), t) for p, t in lengths if t < CONTEXT]
            require(len(lengths) == len(usable), f"Overlong targets at {task}/{split}")
            split_info = dict(count=len(examples), ids_sha256=digest([x["id"] for x in examples]),
                              lengths_sha256=digest(usable), target_sizes_sha256=digest([t for p,t in lengths]),
                              target_tokens=sum(t for p,t in lengths), max_target=max(t for p,t in lengths),
                              max_prompt=max(p for p,t in lengths),
                              teacher_truncations=sum(p+t > CONTEXT for p,t in lengths),
                              prompt_truncations=sum(p+CAPS[task] > CONTEXT for p,t in lengths))
            if split == "train":
                plans = {s: plan(usable, s, k, EPOCHS, limit) for s in SEEDS}
                match = ("updates", "example_exposures", "tokens")
                require(all(plans[s][f] == budget[f] for s in SEEDS for f in match)
                        and budget["task"] == task and len(examples) == budget["train_examples"],
                        "Mismatch against native supervised budget")
                if limit == PADDING_LIMIT:
                    require(plans[SEED]["padded_tokens"] == budget["padded_tokens"], "Main padding mismatch")
                split_info["plans"] = plans
                if task in PILOT_TASKS:
                    split_info["pilot"] = plan(usable[:PILOT_TRAIN], SEED, k, PILOT_EPOCHS, limit)
                    split_info["pilot_ids_sha256"] = digest([x["id"] for x in examples[:PILOT_TRAIN]])
            splits[split] = split_info
        tasks[task] = splits
        log("trace_input", task=task, train=splits["train"]["count"], test=splits["test"]["count"],
            max_target=splits["test"]["max_target"], truncated=splits["test"]["prompt_truncations"])
    require(sum(x["train"]["plans"][SEED]["updates"] for x in tasks.values()) == FORMAL_UPDATES,
            "Unexpected number of updates")
    return dict(manifest=TRACE_SHA, native=NATIVE_SHA, limit=limit, tasks=tasks,
                tokenizer_sha256=sha(snapshot()/"tokenizer.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--limit", type=int, default=PADDING_LIMIT)
    args = parser.parse_args()
    receipt = reconstruct(args.root, args.limit)
    dest = args.root/"trace-inputs.json"
    if dest.exists():
        require(read(dest) == json.loads(json.dumps(receipt)), "Input schedule changed")
    else:
        write(dest, receipt)
