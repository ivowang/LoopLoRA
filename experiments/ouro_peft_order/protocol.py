"""Read-only view of the frozen E1 batches. No torch or GPU dependency."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import (
    MANIFEST_SHA, SNAPSHOT_SHA, TASKS, WEIGHT_SHA, digest, rows, sha, training_identity,
)
from experiments.ouro_e1_order.protocol import (
    BATCH, BATCH_HASH, CAPS, DEPTH, SEED, inputs, load_plan, require,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMS = ("s1", "o1", "m1", "s3", "o3", "m3")
LR, RANK, LAMBDA = 3e-4, 8, .1
PASSES = (2, 2, 3, 3, 4, 4)
CAL_BATCH, WIDTH, SKETCH = 4, 8, 24
CONFIG = dict(model="Ouro-1.4B", depth=DEPTH, seed=SEED, lr=LR, optimizer="AdamW",
              betas=[.9, .999], eps=1e-8, decay=0., clip=1., batch=BATCH,
              parameters="FP32 Q/V factors", compute="BF16", rank=RANK, alpha=RANK,
              plain="one adapter and one optimizer throughout",
              ours="one new adapter and optimizer per task", strength=LAMBDA,
              calibration=128, calibration_batch=CAL_BATCH, width=WIDTH, sketch=SKETCH,
              readouts=list(PASSES), eval_split="dev", eval_batch=50, caps=CAPS,
              model_sha256=WEIGHT_SHA, snapshot_sha256=SNAPSHOT_SHA, data_sha256=MANIFEST_SHA,
              parent_plan_sha256=BATCH_HASH)


def stride(arm):
    require(arm in ARMS, "Unknown PEFT arm")
    return 100 * int(arm[1])


def method(arm):
    require(arm in ARMS, "Unknown PEFT arm")
    return "shared_fisher_lora" if arm[0] == "o" else "lora"


@lru_cache(maxsize=1)
def plans():
    original, _ = load_plan()
    result = {}
    for arm in ARMS:
        n = stride(arm)
        schedule = tuple(b for b in original["mix" if arm[0] == "m" else "seq"] if b.local <= n)
        require(len(schedule) == n * len(TASKS), f"Batch count {arm}")
        points, seen = {}, Counter()
        for g, b in enumerate(schedule, 1):
            seen[b.task] += 1
            require(b.local == seen[b.task] and b.padded <= 8192, "Local order or microbatch")
            if arm[0] != "m":
                require(b.task == TASKS[(g-1)//n], "Serial task order")
            if g % n == 0:
                points[g] = tuple(TASKS)
            elif b.local % 100 == 0:
                points[g] = (b.task,)
        for task in TASKS:
            ids = [i for b in schedule if b.task == task for i in b.indices]
            for j in range(n // 100):
                require(sorted(ids[1600*j:1600*(j+1)]) == list(range(1600)), f"Coverage {arm} {task}")
        require(sum(b.tokens for b in schedule) == 288549 * (n // 100), "Target budget")
        require(sum(b.padded for b in schedule) == {100: 2445280, 300: 7337792}[n], "Padded budget")
        result[arm] = schedule, points
    for e in "13":
        want = Counter(result["s"+e][0])
        require(all(Counter(result[m+e][0]) == want for m in "om"), "Different batch multisets")
    return result


def calibration(train):
    data = {}
    for task in TASKS:
        records = rows(Path(os.environ["E1_INPUT_ROOT"]), task, "calibration")
        by_id = {r["id"]: r for r in train[task]}
        require(len(records) == 128 and all(r == by_id.get(r["id"]) for r in records),
                f"Calibration must be a train subset: {task}")
        data[task] = records
    return data


def jobs():
    yield "base", 0, tuple(TASKS)
    for arm, (_, points) in plans().items():
        for step, tasks in points.items():
            yield arm, step, tasks


def run():
    return Path(os.environ["PEFT_RUN"])


def store():
    return Path(os.environ["PEFT_STORE"])


def locations(arm, g):
    stem = f"{arm}/{g:04}"
    return (run()/"train"/f"{stem}.json", store()/"factors"/f"{stem}.pt",
            run()/"dev"/stem)


def source(files):
    return {p.relative_to(REPO).as_posix(): sha(p) for p in files}


def identity(env):
    paths = [HERE/"protocol.py", HERE/"train.py", HERE.parent/"ouro_e1_order/protocol.py"]
    paths += [REPO/"looplora"/f"{name}.py" for name in
              ("lora", "adapters", "fisher", "shared_fisher", "training", "backends")]
    return dict(config=CONFIG, shared=training_identity(env), source=source(paths))


if __name__ == "__main__":
    train, dev = inputs("train"), inputs("dev")
    cal = calibration(train)
    for task in TASKS:
        require((len(train[task]), len(cal[task]), len(dev[task])) == (1600, 128, 256), task)
    for name, (batches, checkpoints) in plans().items():
        print(name, len(batches), len(batches)*BATCH, sum(b.tokens for b in batches),
              "schedule", digest([b.identity for b in batches]), "snapshots", len(checkpoints))
    print("dev generations with common base", 256*sum(len(t) for _, _, t in jobs()))
