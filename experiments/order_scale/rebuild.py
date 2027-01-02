"""All matched-budget, order and within-task contrasts from public paired counts."""

import argparse
from itertools import product
from pathlib import Path
import numpy as np

from .panels import SEEDS, OBJECTIVES, PUBLIC, registry, recover, emit, stage
from .design import ORDERS
from .compare import (
    Study,
    ALL,
    CORE,
    MACRO,
    GROUP,
    paired,
    pct,
    effects,
    development,
    aggregates,
    positions,
    window,
)
from .breakdown import (
    key_positions,
    per_schedule,
    averaging,
    extrema,
    trajectories,
    changes,
    preferences,
    grouped,
    breakdown,
)


def transform(s, intervals=True):
    output = []
    for obj, first, task in product(s.targets, "MCI", ALL):
        left, right = [o for o in ORDERS if o[0] == first]

        def delta(j):
            v = s.Y[task]
            return np.stack(
                [
                    v[s.id[stage(seed, obj, left, 64 * j)]]
                    - v[s.id[stage(seed, obj, right, 64 * j)]]
                    for seed in s.seeds
                ]
            )

        start, middle, end = map(delta, (1, 2, 3))
        if start.any():
            raise ValueError("Different initial path")
        output.append(
            dict(
                objective=obj,
                first=first,
                contrast=left + "-" + right,
                task=task,
                early=pct(start.mean()),
                divergence=pct(middle.mean()),
                last_change=pct((end - middle).mean()),
                later=pct((end - start).mean()),
                **paired(s, end, intervals),
            )
        )
    return output


def tradeoffs(s, intervals=True):
    # Each item remains paired across all permutations and seeds. Acquisition
    # uses the checkpoint immediately after the item's own domain.
    rows = []
    for obj, order in product(s.targets, (*ORDERS, "blocked")):
        seq = (order,) if order != "blocked" else ORDERS

        def column(o, seed):
            return np.stack(
                [s.Y[t][s.id[stage(seed, obj, o, 64 * window(o, t))]] for t in CORE]
            )

        immediate = np.stack(
            [np.mean([column(o, seed) for o in seq], axis=0) for seed in s.seeds]
        )
        final = np.stack([s.outcome(obj, seed, order, 192, MACRO) for seed in s.seeds])
        mixed = np.stack([s.outcome(obj, seed, "MIX", 192, MACRO) for seed in s.seeds])
        for k, value in (
            ("immediate-mixed", immediate - mixed),
            ("final-immediate", final - immediate),
            ("final-mixed", final - mixed),
        ):
            rows.append(
                dict(
                    objective=obj,
                    schedule=order,
                    metric=k,
                    immediate=pct(immediate.mean()),
                    final=pct(final.mean()),
                    mixed=pct(mixed.mean()),
                    **paired(s, value, intervals),
                )
            )
    return rows


def summarize(s, intervals=True):
    return {
        "paths": trajectories(s),
        "endpoints": per_schedule(s),
        "means": averaging(s),
        "effects": effects(s, intervals),
        "own-stage": development(s),
        "adjusted-stage": aggregates(s),
        "positions": positions(s),
        "position-effects": key_positions(s, intervals),
        "tradeoffs": tradeoffs(s, intervals),
        "order-range": extrema(s),
        "shared-first": transform(s, intervals),
        "warm-outcomes": breakdown(s, intervals),
        "warm-change": changes(s),
        "subgroups": grouped(s, intervals),
        "first-choice": preferences(s, intervals),
    }


def check_tables(s, data):
    def check(a, b):
        if not np.isclose(a, b, atol=4.1e-6, rtol=0):
            raise ValueError(f"Additivity check failed {a} and {b}")

    effects = {
        (r["objective"], r["contrast"], r["budget"], r["task"]): r
        for r in data["effects"]
    }
    for obj, budget in product(s.targets, (48, 96, 192, "192-48")):
        for task in ALL:
            a, b, c = [
                effects[obj, arm, budget, task]["difference"]
                for arm in ("MCI-MIX", "MCI-RR", "RR-MIX")
            ]
            check(a, b + c)
    for r in data["order-range"]:
        row = effects[r["objective"], "blocked-MIX", 192, r["task"]]
        value = row["difference" if r["seed"] == "mean" else str(r["seed"])]
        check(r["average"], value)
    for r in data["paths"] + data["endpoints"] + data["means"]:
        check(r[MACRO], sum(r[t] for t in CORE) / 3)
    for r in data["warm-change"]:
        check(r["acquired"] - r["lost"], r["difference"])
        check(r["hit"] - r["warm"], r["difference"])
    for r in data["own-stage"] + data["adjusted-stage"]:
        check(
            r["final"] - r["mixed_final"],
            r["relative_gain"] + r["relative_pre"] + r["relative_later"],
        )
        check(r["final"] - r.get("after", r.get("immediate")), r["gained"] - r["lost"])
    for r in data["tradeoffs"]:
        if r["metric"] == "final-mixed":
            check(
                r["difference"],
                effects[r["objective"], r["schedule"] + "-MIX", 192, MACRO][
                    "difference"
                ],
            )
    for r in data["shared-first"]:
        check(r["early"], 0)
        check(r["difference"], r["divergence"] + r["last_change"])
    for obj, t in product(s.targets, (*CORE, MACRO)):
        means = np.mean(
            [
                r["difference"]
                for r in data["tradeoffs"]
                if r["objective"] == obj
                and r["schedule"] == "blocked"
                and r["metric"] == "final-mixed"
            ]
        )
        if t == MACRO:
            check(means, effects[obj, "blocked-MIX", 192, t]["difference"])
        else:
            gaps = [
                r["gap"]
                for r in data["position-effects"]
                if r["objective"] == obj and r["task"] == t
            ]
            check(np.mean(gaps), effects[obj, "blocked-MIX", 192, t]["difference"])
    if GROUP not in s.Y:
        raise ValueError("Missing grouped sensitivity")


def run(folder, seeds, targets, check):
    keys = registry(seeds, targets)
    s = Study(keys, recover(folder, keys), seeds, targets)
    data = summarize(s)
    check_tables(s, data)
    for name, rows in data.items():
        emit(folder, name, rows, check)
    print(
        len(keys), "models", len(data), "tables", sum(map(len, data.values())), "rows"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    p.add_argument("--targets", nargs="+", default=list(OBJECTIVES), choices=OBJECTIVES)
    p.add_argument("--folder", type=Path, default=PUBLIC)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.folder, args.seeds, args.targets, args.check)
