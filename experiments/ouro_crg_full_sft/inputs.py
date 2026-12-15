"""Independently reconstruct batch schedules and lengths without running the model."""

import argparse
import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
import random
import sys

from tokenizers import Tokenizer

from looplora.crg_data import prepare_dataset, verify_dataset
from .analysis import SEEDS
from .audit import CAPS, require
from .common import (BATCH, CONTEXT, TASKS, base_budget, digest, rows, sha, snapshot,
                     stage_seed, verify_data, verify_model, write)


def prepare(root):
    # Only import the ten selected generators from the pinned wheel. This avoids
    # importing unrelated games and their optional dependencies on compute nodes.
    package = importlib.metadata.distribution("reasoning-gym").locate_file("reasoning_gym")
    for name, source in (("reasoning_gym", package), ("reasoning_gym.algorithmic", package/"algorithmic")):
        spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(source)]
        sys.modules[name] = module
    for task in TASKS:
        importlib.import_module(f"reasoning_gym.algorithmic.{task}")
    from reasoning_gym.factory import create_dataset
    sys.modules["reasoning_gym"].create_dataset = create_dataset
    prepare_dataset(root/"crg")


def schedule(pairs, seed, stage):
    rng = random.Random(stage_seed(seed, stage))
    batches = []
    for _ in range(3):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for pos in range(0, len(order), 16*BATCH):
            window = order[pos:pos+16*BATCH]
            window.sort(key=lambda idx: sum(pairs[idx]))
            groups = [window[i:i+BATCH] for i in range(0, len(window), BATCH)]
            rng.shuffle(groups)
            batches.extend(groups)
    padding = [max(sum(pairs[i]) for i in group)*len(group) for group in batches]
    target = [sum(pairs[i][1] for i in group) for group in batches]
    require(len(batches) == 300 and max(padding) <= 8192, "Unexpected training budget")
    return dict(schedule_sha256=digest(batches), padded_tokens=sum(padding), tokens=sum(target),
                step_budgets_sha256=digest(list(zip(target, padding, strict=True))),
                max_padded=max(padding))


def reconstruct(root):
    verify_model()
    verify_data(root)
    verify_dataset(root/"crg/manifest.json")
    path = snapshot()/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))

    def length(text):
        # Ouro has one BOS on the prompt and one EOS on the target.
        return 1 + len(tokenizer.encode(text, add_special_tokens=False).ids)

    evidence = dict(tokenizer_sha256=sha(path), tasks={})
    for i, task in enumerate(TASKS, 1):
        train = [(length(x["prompt"]), length(x["target"])) for x in rows(root, task, "train")]
        test = [(length(x["prompt"]), length(x["target"])) for x in rows(root, task, "test")]
        sizes = [t for p, t in test]
        limit = CAPS[task]
        require(max(map(sum, train)) <= CONTEXT and max(sizes) <= limit and
                max(p for p, t in test)+limit <= CONTEXT, f"Truncated example in {task}")
        schedules = {s: schedule(train, s, i) for s in SEEDS}
        budget = base_budget(i)
        require(schedules[11]["padded_tokens"] == budget["padded_tokens"] and
                all(s["tokens"] == budget["tokens"] for s in schedules.values()), "Unmatched budget")
        evidence["tasks"][task] = dict(train=schedules, test_target_sizes_sha256=digest(sizes),
                                       test_tokens=sum(sizes), max_test_target=max(sizes),
                                       max_test_prompt=max(p for p, t in test), cap=limit)
    require(sum(t["test_tokens"] for t in evidence["tasks"].values()) == 71306,
            "Unexpected reference token count")
    return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Generate the CRG dataset before auditing")
    mode.add_argument("--data-only", action="store_true", help="Generate and verify all CRG splits without Ouro")
    args = cli.parse_args()
    if args.prepare or args.data_only:
        prepare(args.root)
    if args.data_only:
        verify_data(args.root)
    else:
        write(args.root/"preflight"/"inputs.json", reconstruct(args.root))
