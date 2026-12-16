"""Exact exposure grid, with one joint stream and ten fresh continual runs."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
from random import Random

from experiments.ouro_crg_full_sft.common import digest, training_identity
from experiments.ouro_peft_order.protocol import (
    CAPS, CONFIG as PEFT, DEPTH, SEED, TASKS, inputs, require, source,
)

HERE = Path(__file__).resolve().parent
GRID = tuple(1000 * 2**i for i in range(10))
INITIAL_GRID = GRID[:8]
BOUNDARY = 8000
N = len(TASKS)
EPOCH = 1600
MIX = "mixed"
CL = {b: f"cl{b//1000:03}" for b in GRID}
ARMS = (MIX, *CL.values())
# 100 examples in 6 updates, another 100 in 6, then 200 in 13.
# All arms have the same batch size histogram at each checkpoint.
FIRST = (17, 17, 16) * 4 + (15, 16, 15) * 4 + (16,)
WIDTHS = FIRST + (16,) * ((GRID[-1]//N - sum(FIRST))//16)
STEPS = dict(zip(GRID, (60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000), strict=True))
CONFIG = {k: v for k, v in PEFT.items() if k not in ("parent_plan_sha256", "batch", "calibration")}
CONFIG.update(grid=list(GRID), tasks=list(TASKS), epoch=EPOCH, batch_nominal=16,
              first_widths=list(FIRST), mix="ten tasks in every update",
              calibration="first min(exposures per task, 128) distinct training rows",
              deterministic=True, cublas_workspace=":4096:8")


def run():
    return Path(os.environ["SCALE_RUN"])


def store():
    return Path(os.environ["SCALE_STORE"])


def method(arm):
    require(arm in ARMS, "Invalid run")
    return "lora" if arm == MIX else "shared_fisher_lora"


def jobs():
    for budget in GRID:
        for arm in (MIX, CL[budget]):
            yield arm, budget, STEPS[budget]


def marks(arm):
    """Restart points. Only checkpoints from jobs() are scored."""
    if arm == MIX:
        return tuple(sorted(set(STEPS.values()) | set(range(500, STEPS[GRID[-1]]+1, 500))))
    end = next(STEPS[b] for b in GRID if arm == CL[b])
    return tuple(range(end//N, end+1, end//N))


def locations(arm, g):
    stem = f"{arm}/{g:04}"
    return (run()/"train"/f"{stem}.json", store()/"factors"/f"{stem}.pt",
            run()/"dev"/stem, store()/"resume"/f"{stem}.pt")


@lru_cache(maxsize=1)
def streams():
    """Each task has one independent shuffled row stream, shared by all arms."""
    result = {}
    for stage, task in enumerate(TASKS, 1):
        rng = Random(SEED*1009 + stage)
        rows = []
        for _ in range(GRID[-1]//(N*EPOCH)):
            order = list(range(EPOCH))
            rng.shuffle(order)
            rows.extend(order)
        result[task] = tuple(rows)
    return result


def mixed():
    # A cycle of 10 batches of size w consumes exactly w rows per task.
    # Each batch takes one of every task, plus w-10 distinct extras.
    rng = Random(2_000_003*SEED)
    cursor = Counter()
    for width in WIDTHS:
        ring = list(TASKS)
        rng.shuffle(ring)
        for i in range(N):
            names = list(TASKS) + (ring*2)[i:i+width-N]
            rng.shuffle(names)
            batch = []
            for t in names:
                batch.append((t, streams()[t][cursor[t]]))
                cursor[t] += 1
            yield tuple(batch)


def sequential(n):
    for t in TASKS:
        start = 0
        for width in WIDTHS[:n]:
            yield tuple((t, j) for j in streams()[t][start:start+width])
            start += width


@lru_cache(maxsize=len(ARMS))
def plan(arm):
    return tuple(mixed() if arm == MIX else sequential(marks(arm)[0]))


def calibration(arm, task):
    require(arm in CL.values(), "Mixed has no calibration")
    count = sum(WIDTHS[:marks(arm)[0]])
    return streams()[task][:min(count, 128)]


def validate():
    require(len(FIRST) == 25 and sum(FIRST) == 400 and N == 10, "Batch schedule")
    for t, stream in streams().items():
        for start in range(0, GRID[-1]//N, EPOCH):
            require(sorted(stream[start:start+EPOCH]) == list(range(EPOCH)), f"Coverage {t}")
    batches = plan(MIX)
    require(len(batches) == STEPS[GRID[-1]], "Wrong mixed length")
    for batch in batches:
        counts = Counter(t for t, _ in batch)
        require(set(counts) == set(TASKS) and set(counts.values()) == {1, 2},
                "Every mixed batch must include all ten tasks")
    info = []
    for b in GRID:
        arm, g = CL[b], STEPS[b]
        a, c = batches[:g], plan(arm)
        require(len(c) == g and Counter(map(len, a)) == Counter(map(len, c)),
                f"Unequal update sizes at {b}")
        for i, batch in enumerate(c):
            require({t for t, _ in batch} == {TASKS[i//(g//N)]}, f"Wrong stage {arm} {i}")
        for mode, values in ((MIX, a), (arm, c)):
            ids = {t: [] for t in TASKS}
            for group in values:
                for t, j in group:
                    ids[t].append(j)
            for t in TASKS:
                require(len(ids[t]) == b//N and tuple(ids[t]) == streams()[t][:b//N],
                        f"Unequal data exposure or order {mode} {b} {t}")
                sel = calibration(arm, t)
                require(len(sel) == len(set(sel)) == min(128, b//N) and set(sel) <= set(ids[t]),
                        "Calibration outside training prefix")
        info.append(dict(examples=b, steps=g, per_task=b//N, widths=dict(Counter(map(len, a))),
                         cal_per_task=len(calibration(arm, TASKS[0])), ordered_rows=digest(ids)))
    return info


def identity(env, original=False):
    from .prefix import initial_sources
    parent = HERE.parent/"ouro_peft_order"
    files = [HERE/"protocol.py", HERE/"train.py", parent/"protocol.py", parent/"train.py",
             HERE.parent/"ouro_e1_order/protocol.py"]
    files.extend(HERE.parents[1]/"looplora"/f"{x}.py" for x in
                 ("lora", "adapters", "fisher", "shared_fisher", "training", "backends"))
    if original:
        return dict(config=dict(CONFIG, grid=list(INITIAL_GRID)), shared=training_identity(env),
                    source=initial_sources(source(files)))
    return dict(config=CONFIG, shared=training_identity(env), source=source(files+[HERE/"prefix.py"]))


def signature(arm, version):
    batches = plan(arm)
    if version["config"]["grid"] == list(INITIAL_GRID):
        require(arm in (MIX, *(CL[b] for b in INITIAL_GRID)), "Unknown original arm")
        if arm == MIX:
            batches = batches[:BOUNDARY]
    return digest([version, arm, batches])


if __name__ == "__main__":
    for split, n in (("train", EPOCH), ("dev", 256)):
        require(all(len(r) == n for r in inputs(split).values()), "Bad split")
    for row in validate():
        print(row)
