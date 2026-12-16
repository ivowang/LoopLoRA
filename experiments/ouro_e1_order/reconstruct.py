"""Rebuild the frozen batch order from seed, CRG rows and the base tokenizer."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from experiments.ouro_crg_full_sft.common import CONTEXT, TASKS, sha, snapshot, write
from .protocol import BATCH, CAPS, SEED, Batch, inputs, load_plan, require


def groups(sizes, task_number):
    rng = Random(SEED * 1009 + task_number)
    for _ in range(3):
        order = list(range(len(sizes)))
        rng.shuffle(order)
        for start in range(0, len(order), 256):
            window = sorted(order[start:start+256], key=sizes.__getitem__)
            chunks = [window[k:k+BATCH] for k in range(0, len(window), BATCH)]
            rng.shuffle(chunks)
            yield from chunks


def interleave():
    """One random permutation of 30 copies of each task per 300-step block."""
    for block in range(1, 11):
        tasks = [task for task in TASKS for _ in range(30)]
        Random(SEED * 2_000_003 + block).shuffle(tasks)
        yield from tasks


def rebuild():
    from tokenizers import Tokenizer
    path = snapshot()/"tokenizer.json"
    tok = Tokenizer.from_file(str(path))

    def length(text):
        # One BOS on the prompt or one EOS on the answer.
        return 1 + len(tok.encode(text, add_special_tokens=False).ids)

    plan, _ = load_plan()
    train, dev = inputs("train"), inputs("dev")
    result = dict(tokenizer_sha256=sha(path), seed=SEED, tasks={})
    rebuilt = {}
    for i, name in enumerate(TASKS, 1):
        prompts = [length(row["prompt"]) for row in train[name]]
        targets = [length(row["target"]) for row in train[name]]
        sizes = [x+y for x, y in zip(prompts, targets, strict=True)]
        dev_max = max(length(r["prompt"]) + CAPS[name] for r in dev[name])
        require(max(max(sizes), dev_max) <= CONTEXT, f"Potential truncation: {name}")
        for j, group in enumerate(groups(sizes, i), 1):
            b = Batch(name, j, tuple(group), sum(targets[k] for k in group),
                      BATCH * max(sizes[k] for k in group))
            rebuilt[name, j] = b
        result["tasks"][name] = dict(train=len(sizes), dev=len(dev[name]),
                                      longest_training_sequence=max(sizes),
                                      longest_dev_prompt_plus_cap=dev_max,
                                      input_tokens=3*sum(prompts), target_tokens=3*sum(targets))
    require(list(rebuilt.values()) == plan["seq"], "Sequential batch reconstruction")
    seen = Counter()
    for expected, name in zip(plan["mix"], interleave(), strict=True):
        seen[name] += 1
        require(rebuilt[name, seen[name]] == expected, f"Mixed batch: {name} {seen[name]}")
    result.update(batches=len(rebuilt), examples=len(rebuilt)*BATCH,
                  target_tokens=sum(b.tokens for b in rebuilt.values()),
                  padded_tokens=sum(b.padded for b in rebuilt.values()),
                  largest_padded_batch=max(b.padded for b in rebuilt.values()),
                  unpadded_tokens=sum(t["input_tokens"] + t["target_tokens"]
                                      for t in result["tasks"].values()))
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = rebuild()
    if args.out:
        write(args.out, result)
    print({k: v for k, v in result.items() if k != "tasks"})
