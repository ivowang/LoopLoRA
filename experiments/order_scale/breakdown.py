"""Separate order, within-domain learning, later outcomes and conditional transfers."""

from itertools import product
import numpy as np

from .panels import MMLU, ARC, stage
from .design import ORDERS, FULL
from .compare import (
    ALL,
    MACRO,
    CORE,
    LAST,
    BUDGETS,
    window,
    schedules,
    pct,
    paired,
)


def trajectories(s):
    out = []
    for obj, seed, order, t in product(s.targets, s.seeds, FULL, (0, 64, 128, 192)):
        name = stage(seed, obj, order, t) if t else "start"
        i = s.id[name]
        domain = "start" if not t else order[t // 64 - 1] if order in ORDERS else order
        out.append(
            dict(
                objective=obj,
                seed=seed,
                order=order,
                step=t,
                block=domain,
                key=name,
                **{k: pct(v[i].mean()) for k, v in s.Y.items()},
            )
        )
    return out


def _scores(s, obj, seed, order, n):
    return {k: s.outcome(obj, seed, order, n, k).mean() for k in ALL}


def per_schedule(s):
    return [
        dict(
            objective=obj,
            seed=seed,
            schedule=order,
            budget=n,
            questions=n * 12,
            **{k: pct(v) for k, v in _scores(s, obj, seed, order, n).items()},
        )
        for obj, seed, n in product(s.targets, s.seeds, BUDGETS)
        for order in schedules(n)
    ]


def averaging(s):
    rows = per_schedule(s)
    out = []
    for obj, n in product(s.targets, BUDGETS):
        for order in schedules(n):
            z = [
                r
                for r in rows
                if (r["objective"], r["budget"], r["schedule"]) == (obj, n, order)
            ]
            if len(z) != len(s.seeds):
                raise ValueError("Missing seed")
            out.append(
                dict(
                    objective=obj,
                    budget=n,
                    schedule=order,
                    **{k: round(float(np.mean([x[k] for x in z])), 6) for k in ALL},
                )
            )
    return out


def key_positions(s, intervals=True):
    result = []
    for obj, task, pos in product(s.targets, CORE, (1, 2, 3)):
        names = [o for o in ORDERS if window(o, task) == pos]
        if len(names) != 2:
            raise ValueError("Unbalanced permutations")

        def column(j):
            return np.stack(
                [
                    s.Y[task][
                        [s.id[stage(seed, obj, name, j * 64)] for name in names]
                    ].mean(0)
                    for seed in s.seeds
                ]
            )

        mix = np.stack([s.outcome(obj, seed, "MIX", 192, task) for seed in s.seeds])
        immediate, end = column(pos), column(3)
        if pos == 1 and any(
            stage(seed, obj, names[0], 64) != stage(seed, obj, names[1], 64)
            for seed in s.seeds
        ):
            raise ValueError("First stage was not shared")
        row = dict(objective=obj, task=task, position=pos, orders="+".join(names))
        for k, v in dict(
            own=immediate - mix,
            after=end - immediate,
            gap=end - mix,
            final_order_diff=s.compare(obj, names[0], names[1], 192, task),
        ).items():
            for field, x in paired(s, v, intervals).items():
                row[k if field == "difference" else k + "_" + field] = x
        result.append(row)
    return result


def contrasts(n):
    return ("MCI", "RR") if n < 192 else ("blocked", "MCI", "RR", *LAST)


def by_seed(s, obj, n, schedule, task):
    for seed in s.seeds:
        yield s.ids(obj, seed, schedule, n), s.ids(obj, seed, "MIX", n)[0]


def panels(s):
    return [
        (obj, n, schedule)
        for obj, n in product(s.targets, BUDGETS)
        for schedule in contrasts(n)
    ]


def breakdown(s, intervals=True):
    out = []
    for obj, n, name in panels(s):
        for task in (*CORE, MACRO, ARC, MMLU):
            z = s.Y[task]
            start = z[0]
            parts = {"hit": start == 1, "wrong": start == 0}
            if task in (ARC, MMLU):
                a = s.panels[task].aux[0]
                parts.pop("wrong")
                parts.update(
                    wrong_A=(start == 0) & (a == 1), wrong_other=(start == 0) & (a == 0)
                )
            wins = []
            losses = []
            for left, right in by_seed(s, obj, n, name, task):
                wins.append((z[left] * (1 - z[right])).mean(axis=0))
                losses.append(((1 - z[left]) * z[right]).mean(axis=0))
            w, lost = np.stack(wins), np.stack(losses)
            total = 0.0
            for label, mask in parts.items():
                effect = (w - lost) * mask
                total += effect.mean()
                out.append(
                    dict(
                        objective=obj,
                        budget=n,
                        schedule=name,
                        task=task,
                        start=label,
                        questions=int(mask.sum()),
                        total=mask.size,
                        wins=pct((w * mask).mean()),
                        losses=pct((lost * mask).mean()),
                        **paired(s, effect, intervals),
                    )
                )
            if not np.isclose(total, s.compare(obj, name, "MIX", n, task).mean()):
                raise ValueError("Nonadditive outcomes")
    return out


def grouped(s, intervals=True):
    out = []
    for obj, name, k in product(s.targets, ("MCI", "RR", "blocked"), ("if", MMLU)):
        tags = np.asarray(s.panels[k].categories)
        for label in sorted(set(tags)):
            mask = tags == label
            a, b = [
                np.stack([s.outcome(obj, seed, arm, 192, k)[mask] for seed in s.seeds])
                for arm in (name, "MIX")
            ]
            out.append(
                dict(
                    objective=obj,
                    schedule=name,
                    task=k,
                    category=label,
                    n=int(mask.sum()),
                    selected=pct(a.mean()),
                    mixed=pct(b.mean()),
                    **paired(s, a - b, intervals),
                )
            )
    return out


def preferences(s, intervals=True):
    out = []
    for obj, n, name in panels(s):
        for task in (ARC, MMLU):
            x = s.panels[task]
            a, b = [], []
            for left, right in by_seed(s, obj, n, name, task):
                a.append(x.aux[left].mean(0))
                b.append(x.aux[right])
            for group in ("all", "gold_A", "gold_other"):
                mask = (
                    np.ones(len(x.ids), bool)
                    if group == "all"
                    else x.first_gold == int(group == "gold_A")
                )
                if not mask.any():
                    continue
                u, v = np.stack(a)[:, mask], np.stack(b)[:, mask]
                out.append(
                    dict(
                        objective=obj,
                        budget=n,
                        schedule=name,
                        task=task,
                        truth=group,
                        n=int(mask.sum()),
                        a_share=pct(u.mean()),
                        mixed_a_share=pct(v.mean()),
                        **paired(s, u - v, intervals),
                    )
                )
    return out


def extrema(s):
    out = []
    for obj, k in product(s.targets, ALL):
        scores = {o: s.compare(obj, o, "MIX", 192, k).mean(-1) for o in ORDERS}
        block = np.stack([a.mean(-1) if a.ndim == 2 else a for a in scores.values()])
        for j, seed in enumerate([*s.seeds, "mean"]):
            c = block[:, j] if j < len(s.seeds) else block.mean(axis=1)
            means = np.array(
                [
                    np.mean([v for v, o in zip(c, ORDERS, strict=True) if o[-1] == q])
                    for q in "MCI"
                ]
            )
            within = np.array(
                [
                    np.ptp([v for v, o in zip(c, ORDERS, strict=True) if o[-1] == q])
                    for q in "MCI"
                ]
            )
            out.append(
                dict(
                    objective=obj,
                    seed=seed,
                    task=k,
                    low_order=ORDERS[int(c.argmin())],
                    low=pct(c.min()),
                    high_order=ORDERS[int(c.argmax())],
                    high=pct(c.max()),
                    span=pct(np.ptp(c)),
                    average=pct(c.mean()),
                    last_span=pct(np.ptp(means)),
                    within_last_mean=pct(within.mean()),
                    within_last_max=pct(within.max()),
                )
            )
    return out


def changes(s):
    """Directional flips from the warm start to each saved readout, including shared prefix counts."""
    result = []
    for obj, name, t, k in product(
        s.targets, (*FULL, "blocked"), (64, 128, 192), (*CORE, MACRO, MMLU, ARC)
    ):
        states = []
        orders = ORDERS if name == "blocked" else (name,)
        for seed in s.seeds:
            i = [s.id[stage(seed, obj, o, t)] for o in orders]
            states.append(s.Y[k][i].mean(0))
        y = np.stack(states)
        b = s.Y[k][0]
        lost = pct((b * (1 - y)).mean())
        acquired = pct(((1 - b) * y).mean())
        result.append(
            dict(
                objective=obj,
                schedule=name,
                step=t,
                task=k,
                n=b.size,
                warm=pct(b.mean()),
                hit=pct(y.mean()),
                lost=lost,
                acquired=acquired,
                **paired(s, y - b),
            )
        )
    return result
