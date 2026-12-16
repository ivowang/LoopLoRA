"""E1 estimates. Compute all contrasts from integer counts before formatting."""

from collections import Counter
import csv
from dataclasses import dataclass

from experiments.ouro_crg_full_sft.common import TASKS, atomic
from .protocol import ARMS, BATCH, END, GRID, OBS, load_plan, require


def compare(seq, mix, count):
    return dict(n=count, seq_correct=seq, mix_correct=mix,
                seq_pct=100*seq/count, mix_pct=100*mix/count, gap_pp=100*(seq-mix)/count)


def progress(plan):
    result = []
    counts, labels, covered = Counter(), Counter(), set()
    tokens = padded = 0
    for g, batch in enumerate([None, *plan]):
        if batch:
            tokens += batch.tokens
            padded += batch.padded
            counts[batch.task] += 1
            labels[batch.task] += batch.tokens
            covered.update((batch.task, j) for j in batch.indices)
        result.append(dict(global_step=g, total_examples=g*BATCH, unique_examples=len(covered),
                           tasks_seen=len(counts), target_tokens=tokens, padded_tokens=padded,
                           seen=counts.copy(), supervised=labels.copy()))
    return result


def observations(scores, series):
    # The 10 baseline predictions are shared between schedules in the view.
    with OBS.open(newline="") as f:
        for row in csv.DictReader(f):
            arm, g, t = row["schedule"], int(row["global_step"]), row["eval_task"]
            info = series[arm][g]
            rec = scores[arm if g else "base", g, t]
            require(rec["count"] == 256 and 0 <= rec["correct"] <= 256, f"Bad dev count {t}")
            require(info["seen"][t] == int(row["task_batches_seen"]), f"Task count {t}")
            yield dict(schedule=arm, global_step=g, total_examples=info["total_examples"],
                       unique_examples=info["unique_examples"], target_tokens=info["target_tokens"],
                       padded_tokens=info["padded_tokens"], task=t,
                       task_batches_seen=info["seen"][t], task_examples_seen=info["seen"][t]*BATCH,
                       task_target_tokens=info["supervised"][t],
                       global_grid=int(row["global_grid"]), task_epoch_end=row["task_epoch_end"],
                       n=rec["count"], correct=rec["correct"], pass_pct=100*rec["correct"]/256,
                       format_valid=rec["format_valid"], length_stops=rec["length_stops"],
                       generated_tokens=rec["generated_tokens"], predictions_sha256=rec["sha256"])


def endpoint(name, count, f_seq, f_mix, a_seq, a_mix, g_seq="", g_mix=""):
    delta_a = a_seq - a_mix
    delta_s, delta_m = f_seq - a_seq, f_mix - a_mix
    delta_later = delta_s - delta_m
    require(f_seq - f_mix == delta_a + delta_later, "Decomposition error")
    return dict(task=name, **compare(f_seq, f_mix, count),
                seq_last_step=g_seq, mix_last_step=g_mix,
                seq_remaining_steps=END-g_seq if g_seq else "",
                mix_remaining_steps=END-g_mix if g_mix else "",
                seq_a_correct=a_seq, mix_a_correct=a_mix,
                seq_a_pct=100*a_seq/count, mix_a_pct=100*a_mix/count,
                a_gap_pp=100*delta_a/count, seq_after_pp=100*delta_s/count,
                mix_after_pp=100*delta_m/count, after_gap_pp=100*delta_later/count)


@dataclass
class Tables:
    observations: list
    grid: list
    local: list
    final: list

    def save(self, folder):
        for name, rows in vars(self).items():
            with atomic(folder/f"{name}.csv") as p, p.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def build(scores):
    plans, _ = load_plan()
    series = {arm: progress(plan) for arm, plan in plans.items()}
    obs = list(observations(scores, series))
    by_step = {(r["schedule"], r["global_step"], r["task"]): r for r in obs}
    # Select only the update on which this task completed the epoch. The
    # same exposure count can reappear many times on the global grid.
    by_epoch = {(r["schedule"], r["task"], int(r["task_epoch_end"])): r
                for r in obs if r["task_epoch_end"]}
    require(len(obs) == len(by_step) == 269 and len(by_epoch) == 60, "Missing E1 observations")
    grid, local, final = [], [], []
    for g in GRID:
        correct = [sum(by_step[a, g, t]["correct"] for t in TASKS) for a in ARMS]
        row = dict(global_step=g, total_examples=g*BATCH, **compare(*correct, 2560))
        for a in ARMS:
            for key in ("tasks_seen", "unique_examples", "target_tokens", "padded_tokens"):
                row[f"{a}_{key}"] = series[a][g][key]
        grid.append(row)
    for epoch in (1, 2, 3):
        current = []
        for task in TASKS:
            s, m = (by_epoch[a, task, epoch] for a in ARMS)
            require(s["task_target_tokens"] == m["task_target_tokens"]
                    and s["task_batches_seen"] == m["task_batches_seen"] == epoch*100,
                    f"Exposure mismatch: {task} epoch {epoch}")
            current.append(dict(task=task, epoch=epoch, task_examples=1600*epoch,
                                task_target_tokens=s["task_target_tokens"],
                                seq_step=s["global_step"], mix_step=m["global_step"],
                                **compare(s["correct"], m["correct"], 256)))
            if epoch == 3:
                final.append(endpoint(task, 256, *(by_step[a, END, task]["correct"] for a in ARMS),
                                      s["correct"], m["correct"], s["global_step"], m["global_step"]))
        local.extend(current)
        local.append(dict(task="macro", epoch=epoch, task_examples=1600*epoch,
                          task_target_tokens="", seq_step="", mix_step="",
                          **compare(sum(r["seq_correct"] for r in current),
                                    sum(r["mix_correct"] for r in current), 2560)))
    keys = ("seq_correct", "mix_correct", "seq_a_correct", "mix_a_correct")
    final.append(endpoint("macro", 2560, *(sum(r[k] for r in final) for k in keys)))
    require(all(final[-1][key] == grid[-1][key] for key in ("seq_pct", "mix_pct", "gap_pp"))
            and final[-1]["a_gap_pp"] == local[-1]["gap_pp"], "Inconsistent macro scores")
    return Tables(obs, grid, local, final)
