"""Apply the two one-epoch PEFT orders to the E1 full-SFT recipe."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import (
    TASKS, WEIGHT_SHA, digest, sha, training_identity,
)
from experiments.ouro_e1_order import protocol as e1
from experiments.ouro_e1_order.protocol import (
    ARMS, BATCH, CAPS, DEPTH, LR, SEED, inputs, jobs, require,
)

HERE = Path(__file__).resolve().parent
PARENT = e1.HERE
STRIDE, END = 100, 1000
GRID = tuple(range(0, END + 1, STRIDE))
ORDER = dict(seq="56822f04e4506136c2ea843cfc48f56d833456b86819e87eaf75095b4726f255",
             mix="f9ed2405ba410df10373e5dcb60ab756e93fb39537bfa59d1417e36283b31323")
BUDGET = dict(steps=END, examples=16000, target_tokens=288549, padded_tokens=2445280)
CONFIG = dict(e1.CONFIG, stage_steps=STRIDE, epochs=1, order_sha256=ORDER, budget=BUDGET)
CONFIG["parent_plan_sha256"] = CONFIG.pop("plan_sha256")
CONFIG["parent_observations_sha256"] = CONFIG.pop("observations_sha256")


@lru_cache(maxsize=1)
def load_plan():
    parent, _ = e1.load_plan()
    plans, points = {}, {}
    for arm in ARMS:
        # Restrict by within-task index, then renumber the global clock.
        batches = tuple(b for b in parent[arm] if b.local <= STRIDE)
        require(digest([b.identity for b in batches]) == ORDER[arm], f"Unexpected order {arm}")
        require(dict(steps=len(batches), examples=sum(len(b.indices) for b in batches),
                     target_tokens=sum(b.tokens for b in batches),
                     padded_tokens=sum(b.padded for b in batches)) == BUDGET, "Budget")
        seen, examples = Counter(), Counter()
        plans[arm], points[arm] = batches, {0: TASKS}
        for g, b in enumerate(batches, 1):
            seen[b.task] += 1
            require(b.local == seen[b.task] and len(b.indices) == BATCH, "Within-task order")
            require(arm != "seq" or b.task == TASKS[(g-1)//STRIDE], "Wrong task order")
            examples.update((b.task, j) for j in b.indices)
            if g in GRID:
                points[arm][g] = TASKS
            elif b.local == STRIDE:
                points[arm][g] = (b.task,)
        require(examples == Counter((t, j) for t in TASKS for j in range(1600)),
                f"Missing or repeated row in {arm}")
    require(Counter(plans["seq"]) == Counter(plans["mix"]), "Schedules are not paired")
    require(sum(len(ts) for _, _, ts in jobs(points)) == 219, "Unexpected assessment plan")
    return plans, points


def root():
    return Path(os.environ["SINGLE_RUN"])


def store():
    return Path(os.environ["SINGLE_STORE"])


def locations(arm, step):
    stem = f"{arm}/{step:04}"
    model = (store()/"final"/f"{arm}.safetensors" if step == END else
             Path(os.environ["SINGLE_QUEUE"])/f"{stem}.safetensors")
    return root()/"train"/f"{stem}.json", model, root()/"dev"/stem


def identity(env, phase):
    parts = {"train": ("train.py", "recovery.py"), "evaluate": ("evaluate.py",),
             "replay": ()}[phase]
    dependencies = [PARENT/f for f in ("protocol.py", *parts)]
    sources = [HERE/"protocol.py", HERE/f"{phase}.py", *dependencies]
    files = {p.relative_to(HERE.parent).as_posix(): sha(p) for p in sources}
    return digest([CONFIG, phase, training_identity(env), files])


if __name__ == "__main__":
    plans, points = load_plan()
    for split, n in (("train", 1600), ("dev", 256)):
        require(all(len(rows) == n for rows in inputs(split).values()), split)
    for arm in ARMS:
        print(arm, BUDGET, ORDER[arm], "final batches",
              [(g, b.task) for g, b in enumerate(plans[arm], 1) if b.local == STRIDE])
    print("Dev answers including the common base", sum(len(t) for _, _, t in jobs(points))*256)
