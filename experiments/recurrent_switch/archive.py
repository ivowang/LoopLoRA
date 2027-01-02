"""Bind selected checkpoints to the immutable handoff and its native readouts."""
from copy import deepcopy
from functools import cache

import torch

from experiments.inflora_scaling.evaluate import projection_key
from experiments.inflora_scaling.ledger import load_weights
from experiments.inflora_scaling.merge import materialize
from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.peft_replication.protocol import check
from looplora.run import EVAL_TOKENS
from . import BUDGETS, ROWS, TASKS
from .intervention import installed, modules

SERIES = "inflora-20261222/sequential_lora/ouro-crg"
# Pinned by experiments/inflora_scaling/handoff/pull.sh
TRANSFER = "20324fc4ed0ffd9e44acd092f586465bbf2c0d80721247208eb51764db7af031"


@cache
def inventory(source):
    path = source / "series/transfer.sha256"
    check(sha(path) == TRANSFER, "Changed transfer inventory")
    return {line[66:]: line[:64] for line in path.read_text().splitlines()
            if line[66:].startswith(SERIES + "/")}


def steps(outputs, budget, task):
    check(budget in BUDGETS and task in TASKS, "Unregistered budget or task")
    by_k = {k: int(step) for step, (n, k) in outputs.items() if n == budget}
    check(len(outputs) == 10 and by_k == {j: budget * j // 160 for j in range(1, 11)},
          "Incomplete or changed serial output map")
    k = TASKS[task][1]
    return by_k[k], by_k[k + 1]


def checkpoints(source, budget, task, ids):
    check(budget in BUDGETS and task in TASKS, "Unregistered budget or task")
    def verified(relative):
        key = f"{SERIES}/{budget}/{relative}"
        path = source / "series" / key
        check(sha(path) == inventory(source)[key], f"Changed historical file {relative}")
        return path

    spec = read(verified("manifest.json"))
    check((spec["tag"], spec["method"], spec["seed"], spec["rank"], spec["budget"],
           spec["order"], spec["optimizer"]) ==
          ("ouro-crg", "sequential_lora", 101, 8, budget, "serial", "continuous_adamw"),
          "Wrong LoRA trajectory")
    pair = []
    for step in steps(spec["outputs"], budget, task):
        k = spec["outputs"][str(step)][1]
        journal = verified(f"records/{step:06d}.json")
        record = read(journal)
        model = sha(verified(f"models/{step:06d}.pt"))
        check(record["signature"] == digest(spec) and record["stage"] == 1 and
              record["step"] == record["optimizer_step"] == step and record["model"] == model
              and record["examples"] == k * budget // 10 and len(record["factors"]) == 1,
              "Unmatched training record")
        common = dict(tag="ouro-crg", method="sequential_lora", budget=budget, task=task,
                      cap=EVAL_TOKENS[task], k=k, step=step, model=model, ids=ids,
                      training_record=sha(journal))
        receipts = []
        for kind in ("primary", "replay"):
            receipt = read(verified(f"eval/{step:06d}/{kind}/{task}.json"))
            check(receipt["rows"] == ROWS and receipt["source"]["kind"] == kind
                  and common.items() <= receipt["source"].items(), "Changed evaluation source")
            receipts.append((receipt["projection_sha256"], receipt["rows_sha256"]))
        check(receipts[0] == receipts[1], "Historical native replay differs")
        pair.append(dict(k=k, step=step, model=model, factors=record["factors"],
                         projection=receipts[0][0], rows_sha256=receipts[0][1],
                         training_record=common["training_record"]))
    check(pair[0]["projection"] != pair[1]["projection"], "Identical historical projections")
    return pair


def weights(source, budget, item):
    # The historical loader names the one-branch ordinary LoRA format 'mixed'.
    return load_weights(source / "series" / SERIES / str(budget), item, mixed=True)


@torch.no_grad()
def materialized(backend, state, expected):
    copied = deepcopy(modules(backend))
    with installed(backend, copied):
        materialize(backend, state, mixed=True)
        check(projection_key(backend, None, True) == expected, "Historical projection hash differs")
    return copied
