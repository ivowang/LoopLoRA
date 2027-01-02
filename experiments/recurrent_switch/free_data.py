"""Rebuild the archived native batches for exactly the four registered tasks."""
from dataclasses import dataclass
import gzip
import json

import numpy as np

from experiments.ouro_crg_full_sft.common import CONTEXT, digest, read, sha
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH, truncate
from experiments.peft_replication import native_generation as native
from experiments.peft_replication.protocol import check
from looplora.crg_scoring import _parse_matrix, _WHITESPACE, score_crg_example
from looplora.run import EVAL_TOKENS
from looplora.training import prompt_ids
from . import BUDGETS, CHOICE, MATRICES, ROWS, TASKS, archive


@dataclass
class Prompts:
    index: list
    ids: list
    attention: list
    signature: str


def plan(tok, task, rows):
    """Only access prompts here. Neither targets nor metadata enter generation."""
    check(task in TASKS and len(rows) == ROWS, "Unknown task or wrong row count")
    check(EVAL_BATCH == 50 and tok.bos_token_id == tok.eos_token_id == native.EOS == 0,
          "Unexpected native batch or special token")
    prompts = []
    for row in rows:
        prefix = prompt_ids(tok, row["prompt"], CONTEXT - EVAL_TOKENS[task])
        check(prefix == [0] + tok.encode(row["prompt"], add_special_tokens=False)
              and len(prefix) > 1 and 0 not in prefix[1:], "Truncated or altered prompt prefix")
        prompts.append(prefix)
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    parts = []
    for j in range(0, ROWS, EVAL_BATCH):
        ix = order[j:j + EVAL_BATCH]
        ids, attention = native.padded(prompts, ix)
        parts.append(Prompts(ix, ids, attention, digest([ids, attention])))
    return parts


def reconstruct(tok, task, rows, parts, sequences):
    check(task in TASKS, "Unregistered task")
    items = [None] * len(rows)
    for part, block in zip(parts, sequences, strict=True):
        width = len(block[0])
        for i, raw in zip(part.index, block, strict=True):
            tokens, _ = truncate(raw, native.EOS)
            check(len(raw) == width and all(t == native.EOS for t in raw[len(tokens):]),
                  "Invalid post-EOS padding")
            item = native.item(tok, rows[i], tokens, EVAL_TOKENS[task])
            valid, correct = score_crg_example(task, item["prediction"], rows[i])
            check(items[i] is None, "Repeated row index")
            items[i] = dict(item, format_valid=valid, correct=correct)
        check(width == max(items[i]["generated_tokens"] for i in part.index),
              "Wrong batch termination")
    check(all(items), "Missing generated item")
    return items


def history(source, tok, task, budget, stage, rows, parts):
    """Authenticate both original passes and recover each exact padded token block."""
    check(task in TASKS and budget in BUDGETS, "Unregistered task or budget")
    refs = {}
    for kind in ("primary", "replay"):
        stem = f"{archive.SERIES}/{budget}/eval/{stage['step']:06d}/{kind}/{task}"
        file = source / "series" / (stem + ".jsonl.gz")
        meta = read(file.with_name(task + ".json"))
        check(sha(file) == meta["sha256"] == archive.inventory(source)[stem + ".jsonl.gz"]
              and meta["batch"] == EVAL_BATCH and meta["cache"] == native.CACHE == "dynamic_full",
              "Unverified historical file or cache")
        with gzip.open(file, "rt", encoding="utf-8") as stream:
            items = [json.loads(line) for line in stream]
        check(len(items) == ROWS and digest(items) == meta["rows_sha256"] == stage["rows_sha256"]
              and digest([x["prediction"] for x in items]) == meta["texts"]
              and sum(x["correct"] for x in items) == meta["score"] * ROWS,
              "Historical answers or scores changed")
        blocks = []
        for part in parts:
            seqs = [items[i]["token_ids"] for i in part.index]
            steps = max(map(len, seqs))
            blocks.append([s + [native.EOS] * (steps - len(s)) for s in seqs])
        observed = [(p.signature, EVAL_TOKENS[task], b) for p, b in zip(parts, blocks, strict=True)]
        check(digest(observed) == meta["blocks_sha256"]
              and reconstruct(tok, task, rows, parts, blocks) == items,
              "Historical prompt layout, token decoding or scoring changed")
        refs[kind] = items
    check(refs["primary"] == refs["replay"], "Historical replay differs")
    return refs


def metrics(task, rows, items):
    """Integer counts preserve denominators. Invalid matrices have no element rate."""
    check(task in TASKS, "Unregistered task")
    records = []
    for index, (row, item) in enumerate(zip(rows, items, strict=True)):
        text = item["prediction"]
        valid, correct = score_crg_example(task, text, row)
        check(score_crg_example(task, row["target"], row) == (True, True), "Incorrect canonical target")
        entry = dict(index=index, correct=correct, format_valid=valid,
                     stop=item["finish_reason"] == "stop", generated_tokens=item["generated_tokens"])
        if task in MATRICES:
            size = len(row["metadata"]["matrix"])
            gold = _parse_matrix(row["target"], size)
            pred = _parse_matrix(text.strip(_WHITESPACE), size) if valid else None
            check(gold is not None and (pred is not None) == valid, "Matrix parser drift")
            hits = sum(pred[i][j] == gold[i][j] for i in range(size)
                       for j in range(size)) if valid else -1
            entry.update(n_elements=size**2, aligned=valid, element_correct=hits,
                         element_fraction=hits / size**2 if valid else np.nan)
        elif task == CHOICE:
            entry.update(gold=int(row["target"] == str(True)),
                         choice=int(text.strip(_WHITESPACE) == str(True)) if valid else -1)
        records.append(entry)
    return {k: np.asarray([r[k] for r in records]) for k in records[0]}
