"""Derive paired endpoint and local-exposure tables from audited, unrounded counts."""

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path

from .protocol import ARMS, BATCH, TASKS, plans, require, stride

N = 256
TOTAL = N * len(TASKS)
NAMES = {"s": "Sequential LoRA", "o": "Sequential LoopLoRA", "m": "Mixed LoRA"}
COMPARISONS = (("o1", "s1"), ("o1", "m1"), ("s1", "m1"),
               ("o3", "s3"), ("o3", "m3"), ("s3", "m3"),
               ("s3", "s1"), ("o3", "o1"), ("m3", "m1"))


def pct(count, size=TOTAL):
    return count * 100 / size


def changes(after, before):
    pairs = Counter((int(a[1]), int(b[1])) for a, b in zip(after, before, strict=True))
    return dict(both=pairs[1, 1], after_only=pairs[1, 0], before_only=pairs[0, 1],
                neither=pairs[0, 0])


def last(arm):
    return 10 * stride(arm)


def indices():
    return {(arm, b.task, b.local//100): g for arm, (plan, _) in plans().items()
            for g, b in enumerate(plan, 1) if b.local % 100 == 0}


@dataclass
class Tables:
    summary: list
    tasks: list
    pairs: list
    grid: list
    local: list
    observations: list
    prefix: list

    def export(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, rows in vars(self).items():
            with (folder/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def derive(answers, scores):
    local_end = indices()
    observations, local, grid, tasks, summary, pairs, prefix = [], [], [], [], [], [], []

    def row(a, g, t, k, epoch, is_grid):
        stats = scores[a, g, t]
        return dict(arm=a, step=g, examples=g*BATCH, task=t, local_updates=k, local_examples=k*BATCH,
                    completed_epoch=epoch, grid=int(is_grid), correct=stats["correct"], count=stats["count"],
                    pass1_pct=pct(stats["correct"], N), format_valid=stats["format_valid"],
                    length_stops=stats["length_stops"], generated_tokens=stats["generated_tokens"])

    for t in TASKS:
        observations.append(row("base", 0, t, 0, "", True))
    for a in ARMS:
        schedule, points = plans()[a]
        n, epochs = stride(a), int(a[1])
        seen = Counter()
        tokens = 0
        for g, b in enumerate([None, *schedule]):
            if g:
                seen[b.task] += 1
                tokens += b.tokens
                for t in points.get(g, ()):
                    epoch = b.local//100 if t == b.task and b.local % 100 == 0 else ""
                    r = row(a, g, t, seen[t], epoch, g % n == 0)
                    observations.append(r)
                    if epoch:
                        local.append(r)
            if g % n == 0:
                source = a if g else "base"
                values = {t: scores[source, g, t]["correct"] for t in TASKS}
                grid.append(dict(arm=a, progress_pct=g//n*10, step=g, examples=g*BATCH,
                                 target_tokens=tokens, correct=sum(values.values()), count=TOTAL,
                                 pass1_pct=pct(sum(values.values())),
                                 **{t+"_pct": pct(v, N) for t, v in values.items()}))

        trajectory = []
        for t in TASKS:
            when = local_end[a, t, epochs]
            acq, final = (scores[a, g, t]["correct"] for g in (when, last(a)))
            switch = changes(answers[a, last(a), t], answers[a, when, t])
            require(final - acq == switch["after_only"] - switch["before_only"], "A to F")
            entry = dict(arm=a, task=t, epoch=epochs, last_exposure=when, remaining=last(a)-when,
                         count=N, A_correct=acq, F_correct=final, A_pct=pct(acq, N), F_pct=pct(final, N),
                         F_minus_A_pp=pct(final-acq, N), gained=switch["after_only"],
                         lost=switch["before_only"], retained=switch["both"], neither=switch["neither"])
            tasks.append(entry)
            trajectory.append(entry)
        sums = {k: sum(r[k] for r in trajectory) for k in
                ("A_correct", "F_correct", "gained", "lost", "retained", "neither")}
        epochs_pct = [pct(sum(scores[a, local_end[a, t, i], t]["correct"] for t in TASKS))
                      for i in range(1, epochs+1)]
        summary.append(dict(arm=a, method=NAMES[a[0]], epochs=epochs, updates=last(a), examples=last(a)*BATCH,
                            target_tokens=tokens, count=TOTAL, **sums,
                            A_pct=pct(sums["A_correct"]), F_pct=pct(sums["F_correct"]),
                            F_minus_A_pp=pct(sums["F_correct"] - sums["A_correct"]),
                            local_1_pct=epochs_pct[0], local_2_pct=epochs_pct[1] if epochs == 3 else "",
                            local_3_pct=epochs_pct[2] if epochs == 3 else "",
                            trainable=1572864, final_factors=1572864*(10 if a[0] == "o" else 1)))

    by_task = {(r["arm"], r["task"]): r for r in tasks}
    for left, right in COMPARISONS:
        for name in (*TASKS, "all"):
            names = TASKS if name == "all" else [name]
            def get(a, k):
                return sum(by_task[a, t][k] for t in names)

            count = N * len(names)
            d_a = get(left, "A_correct") - get(right, "A_correct")
            d_f = get(left, "F_correct") - get(right, "F_correct")
            switch = changes([r for t in names for r in answers[left, last(left), t]],
                             [r for t in names for r in answers[right, last(right), t]])
            require(d_f == switch["after_only"] - switch["before_only"] and sum(switch.values()) == count,
                    "Paired endpoint counts")
            delta = [by_task[left, t]["F_correct"]-by_task[right, t]["F_correct"] for t in names]
            pairs.append(dict(left=left, right=right, task=name, count=count,
                              F_left_correct=get(left, "F_correct"), F_right_correct=get(right, "F_correct"),
                              left_only=switch["after_only"], right_only=switch["before_only"],
                              both=switch["both"], neither=switch["neither"], F_delta_correct=d_f,
                              F_delta_pp=pct(d_f, count), A_delta_pp=pct(d_a, count),
                              change_delta_pp=pct(d_f-d_a, count),
                              tasks_higher=sum(d > 0 for d in delta), tasks_equal=delta.count(0),
                              tasks_lower=sum(d < 0 for d in delta)))

    for a, b, steps in (("s1", "o1", (100,)), ("s3", "o3", (300,)),
                        ("m1", "m3", (300, 600, 900))):
        for g in steps:
            aa, bb = ([r for t in TASKS for r in answers[m, g, t]] for m in (a, b))
            f = changes(aa, bb)
            prefix.append(dict(left=a, right=b, step=g, count=TOTAL,
                               texts_differ=sum(x[0] != y[0] for x, y in zip(aa, bb, strict=True)),
                               scores_differ=f["after_only"]+f["before_only"],
                               left_correct=f["after_only"]+f["both"], right_correct=f["before_only"]+f["both"],
                               left_minus_right_pp=pct(f["after_only"]-f["before_only"])))
    result = Tables(summary, tasks, pairs, grid, local, observations, prefix)
    require([len(v) for v in vars(result).values()] == [6, 60, 99, 66, 120, 688, 5],
            "Export coverage")
    return result
