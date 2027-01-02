"""Each seed is paired before averaging. Every trajectory uses the same item alignment."""

from itertools import product
import numpy as np

from .design import ORDERS, FULL, DOMAINS
from .panels import (
    INTERNAL as CORE,
    SUITES,
    ARC,
    MMLU,
    OBJECTIVES,
    SEEDS,
    BUDGETS,
    ref,
    stage,
    registry,
)
from .inference import point_ci, percent, clusters

MACRO = "mean"
GROUP = "mmlu_grouped"
ALL = (*CORE, MACRO, ARC, MMLU, GROUP)
MAIN = ("MCI", "RR", "MIX")
LAST = tuple("last_" + k for k in DOMAINS)


def schedules(n):
    if n == 192:
        return (*FULL, "blocked", *LAST)
    if n in BUDGETS:
        return MAIN
    raise ValueError(n)


def members(order):
    if order == "blocked":
        return ORDERS
    if order in LAST:
        return tuple(k for k in ORDERS if k[-1] == order[-1])
    if order in FULL:
        return (order,)
    raise ValueError(order)


def pct(v):
    return round(100 * float(v), 6)


class Study:
    def __init__(self, keys, panels, seeds=SEEDS, objectives=OBJECTIVES):
        if keys != registry(seeds, objectives):
            raise ValueError("Unexpected state list")
        self.keys = keys
        self.panels = panels
        self.id = {key: i for i, key in enumerate(keys)}
        self.seeds = seeds
        self.targets = objectives
        self.Y = {k: panels[k].success.astype(np.float64) for k in SUITES}
        self.Y[MACRO] = np.stack([self.Y[k] for k in CORE], axis=1)
        self.Y[GROUP] = clusters(self.Y[MMLU], panels[MMLU].ids)
        self.basis = np.eye(len(keys))

    def ids(self, obj, s, order, n):
        if order not in schedules(n):
            raise ValueError("Unknown schedule or budget")
        return [self.id[ref(s, obj, x, n)] for x in members(order)]

    def mean(self, obj, s, order, n):
        return self.basis[self.ids(obj, s, order, n)].mean(0)

    def outcome(self, obj, s, order, n, key):
        return self.Y[key][self.ids(obj, s, order, n)].mean(axis=0)

    def compare(self, obj, x, y, n, task):
        return np.stack(
            [
                self.outcome(obj, s, x, n, task) - self.outcome(obj, s, y, n, task)
                for s in self.seeds
            ]
        )


def paired(s, z, intervals=True):
    if z.shape[0] != len(s.seeds):
        raise ValueError("Unpaired seeds")
    value = z.mean(axis=0)
    result = dict(
        difference=pct(value.mean()),
        **{str(seed): pct(v.mean()) for seed, v in zip(s.seeds, z, strict=True)},
    )
    if intervals:
        mean, low, high = percent(point_ci(value))
        if abs(mean - result["difference"]) > 1.5e-6:
            raise ValueError("Unpaired bootstrap")
        result.update(lo=low, hi=high)
    return result


def effects(s, intervals=True):
    rows = []
    for obj, k in product(s.targets, ALL):
        for name in schedules(192):
            if name == "MIX":
                continue
            samples = BUDGETS if name in MAIN else (192,)
            for other in ("MIX", "RR") if name == "MCI" else ("MIX",):
                contrast = name + "-" + other
                values = {n: s.compare(obj, name, other, n, k) for n in samples}
                if len(values) == 3:
                    values["192-48"] = values[192] - values[48]
                for n, z in values.items():
                    rows.append(
                        dict(
                            objective=obj,
                            contrast=contrast,
                            budget=n,
                            task=k,
                            **paired(s, z, intervals),
                        )
                    )
        # Within the same final domain there are exactly two orders.
        for group in LAST:
            a, b = members(group)
            v = s.compare(obj, a, b, 192, k)
            rows.append(
                dict(
                    objective=obj,
                    contrast=a + "-" + b,
                    budget=192,
                    task=k,
                    **paired(s, v, intervals),
                )
            )
    return rows


def transition(a, b):
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if x.shape != y.shape:
        raise ValueError("Different populations")
    return dict(
        lost=int((x & ~y).sum()),
        gained=int((~x & y).sum()),
        kept=int((x & y).sum()),
        neither=int((~x & ~y).sum()),
    )


def window(order, k):
    if order not in ORDERS or k not in CORE:
        raise ValueError("No exclusive domain position")
    return [DOMAINS[x] for x in order].index(k) + 1


def development(s):
    out = []
    for obj, seed, order, k in product(s.targets, s.seeds, ORDERS, CORE):
        x = s.Y[k]
        t = window(order, k)

        def obs(name, stage_index):
            if not stage_index:
                return x[0]
            return x[s.id[stage(seed, obj, name, 64 * stage_index)]]

        before, immediate, end = [obs(order, i) for i in (t - 1, t, 3)]
        mixed = [obs("MIX", i) for i in (t - 1, t, 3)]
        cf = transition(immediate, end)
        pre = int((before - mixed[0]).sum())
        gain = int((immediate - before - mixed[1] + mixed[0]).sum())
        remaining = int((end - immediate - mixed[2] + mixed[1]).sum())
        if int((end - mixed[-1]).sum()) != pre + gain + remaining:
            raise ValueError("Changes must add up")
        out.append(
            dict(
                objective=obj,
                seed=seed,
                order=order,
                task=k,
                position=t,
                n=len(before),
                before=int(before.sum()),
                after=int(immediate.sum()),
                gain=int((immediate - before).sum()),
                final=int(end.sum()),
                **cf,
                mixed_before=int(mixed[0].sum()),
                mixed_after=int(mixed[1].sum()),
                mixed_final=int(mixed[2].sum()),
                relative_pre=pre,
                relative_gain=gain,
                relative_later=remaining,
            )
        )
    return out


def aggregates(s):
    return aggregate_orders(development(s), s)


def aggregate_orders(rows, s):
    out = []
    for obj, seed, order in product(s.targets, s.seeds, ORDERS):
        data = [
            r
            for r in rows
            if (r["objective"], r["seed"], r["order"]) == (obj, seed, order)
        ]
        if len(data) != 3:
            raise ValueError("Missing domains")
        vals = {
            k: sum(r[k] for r in data)
            for k in (
                "n",
                "before",
                "after",
                "gain",
                "final",
                "gained",
                "lost",
                "relative_pre",
                "relative_gain",
                "relative_later",
                "mixed_final",
            )
        }
        vals["immediate"] = vals.pop("after")
        out.append(dict(objective=obj, seed=seed, order=order, **vals))
    return out


def positions(s):
    rows = development(s)
    result = []
    for obj, task, j in product(s.targets, CORE, (1, 2, 3)):
        part = [
            r
            for r in rows
            if r["objective"] == obj and r["task"] == task and r["position"] == j
        ]
        if len(part) != len(s.seeds) * 2:
            raise ValueError("Incomplete order-position panel")
        n = sum(r["n"] for r in part)
        fields = (
            "before",
            "after",
            "gain",
            "final",
            "gained",
            "lost",
            "mixed_final",
            "relative_pre",
            "relative_gain",
            "relative_later",
        )
        result.append(
            dict(
                objective=obj,
                task=task,
                position=j,
                trajectories=len(part),
                **{k: pct(sum(r[k] for r in part) / n) for k in fields},
            )
        )
    return result
