"""Offline joint LoRA. Batch membership and the archived sequential budgets."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random

ROOT = Path("/data0/ziyi/looplora/mixed-lora-seed11")
HERE = Path(__file__).resolve().parent
BENCHMARKS = ("trace", "crg")
MODELS = ("ouro", "inkling")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def archive(model, bench):
    if model not in MODELS or bench not in BENCHMARKS:
        raise ValueError("Unknown comparison.")
    if (model, bench) == ("ouro", "crg"):
        path = HERE.parent / "trace-crg-shared-fisher-seed11/report/summary.json"
        data = read(path)["benchmarks"][bench]
        return data, data["methods"]["lora"]
    path = HERE.parent / "trace-native-ce-seed11/report" / f"{model}-{bench}/lora.json"
    data = read(path)
    return data, data["run"]


def reference(model, bench, root=ROOT):
    from looplora.run import Config

    data, sequential = archive(model, bench)
    config = Config(**sequential["config"])
    directory = root / model / bench / "lora-mixed"
    cfg = replace(config, run_dir=str(directory))
    cfg.validate()
    tasks = data["order"]
    history = [sequential["training"][str(i)] for i in range(1, len(tasks) + 1)]
    if (cfg.model != model or cfg.method != "lora" or cfg.rank != 8 or cfg.strength or cfg.seed != 11
            or cfg.auxiliary_depth_weight or cfg.train_depth != (4 if model == "ouro" else 3)
            or cfg.depths != [cfg.train_depth] or cfg.learning_rate != .0003
            or cfg.effective_batch != 16 or cfg.epochs != (5 if bench == "trace" else 3)
            or cfg.eval_backend != "vllm" or cfg.eval_split != "test" or cfg.eval_cap or cfg.stage_limit
            or not cfg.full_task_grid or not cfg.deferred_evaluation or cfg.initial_stage_checkpoint
            or [r["task"] for r in history] != tasks):
        raise ValueError("Expected the archived native-depth plain LoRA comparison.")
    return cfg, tasks, history


def epoch_groups(counts, batch_size, rng):
    """Match the capacity histogram. Randomly break ties in bipartite degree matching."""
    sizes = [min(batch_size, n - start) for n in counts for start in range(0, n, batch_size)]
    # Fill every batch from each common task. TRACE can fit two per full batch.
    common = [t for t, n in enumerate(counts) if n >= len(sizes)]
    if len(common) < 2 or len(common) > min(sizes):
        raise ValueError("The study requires at least two common tasks that fit all batches.")
    groups = [common * (size // len(common)) for size in sizes]
    used = Counter(t for g in groups for t in g)
    remaining = [n - used[t] for t, n in enumerate(counts)]
    available = [size - len(g) for size, g in zip(sizes, groups, strict=True)]
    tasks = list(range(len(counts)))
    rng.shuffle(tasks)
    for t in sorted(tasks, key=remaining.__getitem__, reverse=True):
        slots = list(range(len(sizes)))
        rng.shuffle(slots)
        slots.sort(key=available.__getitem__, reverse=True)
        if not 0 <= remaining[t] <= len(slots):
            raise ValueError("Infeasible per-task mixing quota.")
        for j in slots[:remaining[t]]:
            groups[j].append(t)
            available[j] -= 1
    if any(available):
        raise ValueError("Infeasible batch sizes.")
    rng.shuffle(groups)
    pools = [list(range(n)) for n in counts]
    for pool in pools:
        rng.shuffle(pool)
    batches = []
    for g in groups:
        rng.shuffle(g)
        batches.append([(t, pools[t].pop()) for t in g])
    if any(pools):
        raise ValueError("Training examples left over.")
    return batches


def plan(counts, batch_size, epochs, seed):
    rng = random.Random(seed)
    return [epoch_groups(counts, batch_size, rng) for _ in range(epochs)]
