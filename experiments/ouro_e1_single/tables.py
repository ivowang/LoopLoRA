"""Counts on matched questions at global steps and immediately after each task."""

from collections import Counter
import csv
from dataclasses import dataclass

from experiments.ouro_crg_full_sft.common import atomic
from experiments.ouro_e1_order.tables import compare, progress
from .protocol import ARMS, BATCH, END, GRID, SEED, STRIDE, TASKS, load_plan, require


@dataclass
class Tables:
    observations: list
    grid: list
    tasks: list
    pairs: list

    def save(self, folder):
        for name, rows in {**vars(self), "batches": batch_table()}.items():
            with atomic(folder/f"{name}.csv") as tmp:
                with tmp.open("w", newline="", encoding="utf-8") as out:
                    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)


def batch_table():
    """One row per shared batch with the actual, compressed global step for each arm."""
    plans, _ = load_plan()
    mixed = {b: g for g, b in enumerate(plans["mix"], 1)}
    result = []
    for g, b in enumerate(plans["seq"], 1):
        indices = {f"train_index_{i:02}": j for i, j in enumerate(b.indices, 1)}
        result.append(dict(seed=SEED, task=b.task, task_step=b.local, seq_step=g, mix_step=mixed[b],
                           target_tokens=b.tokens, padded_tokens=b.padded, **indices,
                           batch_sha256=b.identity))
    return result


def observation(arm, g, task, info, done, rec):
    return dict(arm=arm, step=g, task=task, examples=info["total_examples"],
                target_tokens=info["target_tokens"], padded_tokens=info["padded_tokens"],
                task_batches=info["seen"][task], task_examples=info["seen"][task]*BATCH,
                task_target_tokens=info["supervised"][task], task_complete_here=int(done),
                full_grid=int(g in GRID), n=rec["count"], correct=rec["correct"],
                pass_pct=100*rec["correct"]/rec["count"], format_valid=rec["format_valid"],
                length_stops=rec["length_stops"], generated_tokens=rec["generated_tokens"],
                predictions_sha256=rec["sha256"])


def compare_pairs(before, after):
    """Ordered pairs 10 and 01 are directional. Keep both even if net change is zero."""
    counts = Counter()
    for b, a in zip(before, after, strict=True):
        require(b["id"] == a["id"], "Different dev order")
        counts[int(b["correct"]), int(a["correct"])] += 1
    return dict(both=counts[1, 1], only_left=counts[1, 0], only_right=counts[0, 1],
                neither=counts[0, 0])


CONTRASTS = (("seq_A", "seq_F"), ("mix_A", "mix_F"),
             ("seq_A", "mix_A"), ("seq_F", "mix_F"))


def match(task, n, seq_a, mix_a, seq_f, mix_f, seq_step="", mix_step=""):
    a, f = compare(seq_a, mix_a, n), compare(seq_f, mix_f, n)
    later_s, later_m = seq_f-seq_a, mix_f-mix_a
    require((seq_a-mix_a)+(later_s-later_m) == seq_f-mix_f, "Decomposition")
    return dict(task=task, n=n, seq_last_step=seq_step, mix_last_step=mix_step,
                seq_remaining=END-seq_step if seq_step else "",
                mix_remaining=END-mix_step if mix_step else "",
                seq_a=seq_a, mix_a=mix_a, seq_f=seq_f, mix_f=mix_f,
                seq_a_pct=a["seq_pct"], mix_a_pct=a["mix_pct"], a_gap_pp=a["gap_pp"],
                seq_f_pct=f["seq_pct"], mix_f_pct=f["mix_pct"], f_gap_pp=f["gap_pp"],
                seq_change_pp=100*later_s/n, mix_change_pp=100*later_m/n,
                change_gap_pp=100*(later_s-later_m)/n)


def build(scores, raw):
    plans, points = load_plan()
    obs, grid, tasks, pairs = [], [], [], []
    series, finish = {}, {}
    for arm, schedule in plans.items():
        series[arm] = progress(schedule)
        for g, names in points[arm].items():
            info = series[arm][g]
            require(info["total_examples"] == info["unique_examples"], "Repeated example")
            for t in names:
                entry = scores[arm if g else "base", g, t]
                done = bool(g and schedule[g-1].task == t and schedule[g-1].local == STRIDE)
                if done:
                    require((arm, t) not in finish, "Repeated task completion")
                    finish[arm, t] = g
                obs.append(observation(arm, g, t, info, done, entry))
    require(len(obs) == 229 and len(finish) == 20, "Wrong observation set")
    for g in GRID:
        correct = [sum(scores[a if g else "base", g, t]["correct"] for t in TASKS) for a in ARMS]
        row = dict(step=g, examples=g*BATCH, **compare(*correct, 2560))
        for arm in ARMS:
            for key in ("tasks_seen", "target_tokens", "padded_tokens"):
                row[f"{arm}_{key}"] = series[arm][g][key]
        grid.append(row)
    for t in TASKS:
        s, m = (finish[arm, t] for arm in ARMS)
        require(series["seq"][s]["supervised"][t] == series["mix"][m]["supervised"][t],
                f"Task token budget {t}")
        views = {"seq_A": ("seq", s, t), "mix_A": ("mix", m, t),
                 "seq_F": ("seq", END, t), "mix_F": ("mix", END, t)}
        counts = [scores[k]["correct"] for k in views.values()]
        tasks.append(match(t, 256, *counts, s, m))
        for left, right in CONTRASTS:
            a, b = views[left], views[right]
            c = compare_pairs(raw[a], raw[b])
            require(sum(c.values()) == 256 and c["both"] + c["only_left"] == scores[a]["correct"]
                    and c["both"] + c["only_right"] == scores[b]["correct"], f"Paired counts {t}")
            pairs.append(dict(task=t, left=left, right=right, **c))
    tasks.append(match("macro", 2560, *(sum(r[k] for r in tasks)
                                        for k in ("seq_a", "mix_a", "seq_f", "mix_f"))))
    for left, right in CONTRASTS:
        rows = [r for r in pairs if (r["left"], r["right"]) == (left, right)]
        require(len(rows) == len(TASKS), "Incomplete pairing")
        counts = {k: sum(r[k] for r in rows) for k in ("both", "only_left", "only_right", "neither")}
        pairs.append(dict(task="all", left=left, right=right, **counts))
    require(tasks[-1]["f_gap_pp"] == grid[-1]["gap_pp"] and
            all(tasks[-1][f"{a}_f"] == grid[-1][f"{a}_correct"] for a in ARMS), "Macro counts")
    return Tables(obs, grid, tasks, pairs)
