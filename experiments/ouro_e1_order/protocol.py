"""Frozen E1 order comparison. Plan parsing and budget checks need no GPU."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import (
    ARCHIVE, BATCH, MANIFEST_SHA, TASKS, WEIGHT_SHA, digest, read, rows, sha,
)

HERE = Path(__file__).resolve().parent
BATCHES = HERE / "plan/LoopLoRA-E1-batches.csv"
OBS = HERE / "plan/LoopLoRA-E1-observations.csv"
BATCH_HASH = "64b0c132d208f8aa36847039c09b95657f5a9dffc4b2ff12b1983378006bd789"
OBS_HASH = "96ac32b617143c128d04dfcb06e641bf05c422152b91d4da53ff32b7f6ba0616"
DEPTH, SEED, LR, END = 4, 101, 5e-6, 3000
ARMS = ("seq", "mix")
GRID = tuple(range(0, END + 1, 300))
CAPS = dict(zip(TASKS, (24, 12, 160, 96, 160, 12, 192, 192, 96, 128), strict=True))
CONFIG = dict(depth=DEPTH, seed=SEED, rate=LR, optimizer="AdamW", betas=[.9, .999],
              eps=1e-8, decay=0., clip=1., reset_optimizer=False, batch=BATCH,
              fp32_master=True, compute="bfloat16", stage_steps=300, epochs=3,
              eval_split="dev", decode="native_greedy", eval_batch=50, caps=CAPS,
              model_sha256=WEIGHT_SHA, data_sha256=MANIFEST_SHA,
              plan_sha256=BATCH_HASH, observations_sha256=OBS_HASH)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Batch:
    task: str
    local: int
    indices: tuple[int, ...]
    tokens: int
    padded: int

    @property
    def identity(self):
        return digest([self.task, self.local, self.indices])


def load_plan():
    require(sha(BATCHES) == BATCH_HASH and sha(OBS) == OBS_HASH, "E1 plans changed")
    with BATCHES.open(newline="") as file:
        table = list(csv.DictReader(file))
    batches = [Batch(r["task"], int(r["task_step"]),
                     tuple(int(r[f"train_index_{j:02}"]) for j in range(1, BATCH+1)),
                     int(r["target_tokens"]), int(r["padded_tokens"])) for r in table]
    require(len(batches) == END and all(int(r["seed"]) == SEED for r in table), "Plan length/seed")
    require((sum(x.tokens for x in batches), sum(x.padded for x in batches)) ==
            (865647, 7337792), "Unexpected token budget")
    for name in TASKS:
        items = [b for b in batches if b.task == name]
        require([b.local for b in items] == list(range(1, 301)), f"Local batch numbers: {name}")
        for i in range(0, 300, 100):
            require(sorted(j for b in items[i:i+100] for j in b.indices) == list(range(1600)),
                    f"Lost or repeated training rows: {name}")

    schedules, points = {}, {}
    observed = []
    for arm in ARMS:
        order = [int(r[arm + "_step"]) for r in table]
        require(sorted(order) == list(range(1, END+1)), f"Not a permutation: {arm}")
        schedules[arm] = [b for _, b in sorted(zip(order, batches, strict=True))]
        points[arm] = {}
        seen, block = Counter(), Counter()
        for g, b in enumerate([None] + schedules[arm]):
            if g:
                seen[b.task] += 1
                block[b.task] += 1
                require(seen[b.task] == b.local, f"Within-task order changed: {arm} {g}")
                if g % 300 == 0:
                    want = {TASKS[g//300-1]: 300} if arm == "seq" else dict.fromkeys(TASKS, 30)
                    require(dict(block) == want, f"Bad block: {arm} {g}")
                    block.clear()
            local = g and b.local % 100 == 0
            if g in GRID or local:
                names = TASKS if g in GRID else (b.task,)
                points[arm][g] = names
                for task in names:
                    epoch = str(b.local//100) if local and task == b.task else ""
                    observed.append([arm, str(g), str(g*BATCH), task, str(seen[task]),
                                     str(seen[task]*BATCH), str(int(g in GRID)), epoch])
    with OBS.open(newline="") as file:
        require(observed == list(csv.reader(file))[1:], "Plan and observation times disagree")
    return schedules, points


def inputs(split):
    require(split in ("train", "dev"), "Only the training and development sets are in E1")
    require(sha(ARCHIVE) == MANIFEST_SHA, "Manifest mismatch")
    manifest = read(ARCHIVE)
    require(manifest["seed"] == 20261212 and tuple(manifest["orders"]["algorithmic"]) == TASKS,
            "Unexpected data seed or task order")
    return {t: rows(Path(os.environ["E1_INPUT_ROOT"]), t, split) for t in TASKS}


def jobs(points):
    yield "base", 0, TASKS
    for arm in ARMS:
        for step, tasks in points[arm].items():
            if step:
                yield arm, step, tasks


def locations(arm, g):
    stem = f"{arm}/{g:04}"
    run = Path(os.environ["E1_RUN"])
    store = Path(os.environ["E1_STORE"])
    path = (store/"final"/f"{arm}.safetensors" if g == END else
            Path(os.environ["E1_SNAPSHOTS"])/f"{stem}.safetensors")
    return run/"train"/f"{stem}.json", path, run/"dev"/stem


def identity(env, files):
    """Match the code used by both arms while allowing analysis to evolve."""
    from experiments.ouro_crg_full_sft.common import training_identity
    code = {name: sha(HERE/name) for name in files}
    return digest([CONFIG, training_identity(env), code])


if __name__ == "__main__":
    plans, events = load_plan()
    for split in ("train", "dev"):
        print(split, {t: len(records) for t, records in inputs(split).items()})
    print("planned dev decodes with shared base:", sum(len(ts) for _, _, ts in jobs(events))*256)
