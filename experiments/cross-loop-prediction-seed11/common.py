"""Fixed seed-11 inputs and hash-checked, per-switch outputs. No optimizer."""

from contextlib import contextmanager
from functools import lru_cache
import fcntl
from importlib import import_module
from pathlib import Path

import torch
from looplora import run, training

PRIOR = "experiments.loop-interventions-seed11."
inp = import_module(PRIOR + "inputs")
cal = import_module(PRIOR + "calibrate")
op = import_module(PRIOR + "updates")
ev = import_module(PRIOR + "evaluate")
directions = import_module(PRIOR + "directions")
worker = cal.worker
HERE = Path(__file__).resolve().parent
ROOT = inp.ROOT.parent / HERE.name


def artifact(model, bench, i, smoke=False):
    root = ROOT / ("preflight" if smoke else "measurements") / (model + "-" + bench) / f"{i:02}"
    root.mkdir(exist_ok=True, parents=True)
    return root


@contextmanager
def lease(path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def sources(*files):
    return {file: inp.sha(HERE / (file + ".py")) for file in ("common", "mechanism", *files)}


@lru_cache(None)
def panel(model, bench):
    path = inp.ROOT / f"panel-{bench}.json"
    data = inp.read(path)
    if data["manifest"] != inp.sha(Path(inp.config(model, bench).manifest)):
        raise ValueError("Benchmark manifest does not match the verified panel.")
    return data["tasks"]


def examples(model, bench, index, split, tokenizer):
    cfg = inp.config(model, bench)
    task = inp.order(model, bench)[index - 1]
    rows = inp.rows(model, bench, task, split)
    if split == "train":
        eligible = rows[: cfg.train_cap] if cfg.train_cap else rows
        indices = run.panel_indices(eligible, 128, 11)
        rows = [eligible[i] for i in indices]
    elif split == "calibration":
        rows = rows[:128]
    else:
        raise ValueError("Expected training or calibration, never a test sample.")
    encoded = [training.encode_pair(tokenizer, row, cfg.max_length) for row in rows]
    if len(encoded) != 128 or None in encoded or len({r["id"] for r in rows}) != 128:
        raise ValueError(f"Incorrect sample count or duplicate IDs for {task}.")
    return rows, encoded


def restore(state, model, bench, i):
    state.restore(inp.record(model, bench), i, inp.checkpoint(model, bench, inp.BASE, i)[1])
    if list(state.targets) != list(inp.bank(model, bench, inp.BASE, i)):
        raise RuntimeError("Target order differs from the archived Q/V order.")


def checked_weights(path, digest, *, mmap=False):
    return torch.load(inp.require_digest(path, digest), weights_only=True, map_location="cpu", mmap=mmap)
