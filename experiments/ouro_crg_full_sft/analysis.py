"""Paired task- and prompt-level contrasts. Scores use 0–100, NLL uses nats/token."""

import math
from itertools import combinations
from statistics import mean, stdev

from looplora.metrics import summarize_depth
from .audit import require
from .common import DEPTHS, SEED, STAGES, TASKS

SEEDS = (SEED, 22, 33)
CONTRASTS = ((2, 3), (3, 4), (2, 4))
OLD = TASKS[:-1]


def percent(n, d):
    return 100*n/d if d else None


def outcomes(before, end, subset=None):
    """Partition the selected items into lost, preserved, gained, and neither."""
    now = before.correct
    then = end.correct
    n = before.stats["count"]
    if subset is not None:
        now, then, n = now & subset, then & subset, len(subset)
    lost = now - then
    gained = then - now
    return dict(count=n, immediate=len(now), final=len(then), kept=len(now & then),
                lost=len(lost), gained=len(gained), neither=n-len(now | then),
                net_lost=len(lost)-len(gained), invalid_among_lost=len(lost-end.valid),
                capped_among_lost=len(lost & end.capped))


def pool(parts):
    """Counters remain integers until the last operation."""
    totals = {key: sum(p[key] for p in parts) for key in parts[0]}
    require(totals["net_lost"] == totals["lost"]-totals["gained"] ==
            totals["immediate"]-totals["final"], "Loss/gain decomposition failed")
    return dict(**totals, immediate_pct=percent(totals["immediate"], totals["count"]),
                final_pct=percent(totals["final"], totals["count"]),
                forgetting=percent(totals["net_lost"], totals["count"]),
                relative=percent(totals["net_lost"], totals["immediate"]),
                lost_pct=percent(totals["lost"], totals["immediate"]),
                lost_invalid_pct=percent(totals["invalid_among_lost"], totals["lost"]),
                lost_capped_pct=percent(totals["capped_among_lost"], totals["lost"]))


def common_subset(cube, tasks, *, require_new=False):
    by_task = {}
    for i, task in enumerate(tasks, 1):
        selected = frozenset.intersection(*(cube[d][i][task].correct for d in DEPTHS))
        if require_new:
            selected = selected.difference(*(cube[d][i-1][task].correct for d in DEPTHS))
        by_task[task] = dict(count=len(selected), scores={})
        for d in DEPTHS:
            lost = len(selected-cube[d][len(TASKS)][task].correct)
            by_task[task]['scores'][d] = dict(lost=lost, lost_pct=percent(lost, len(selected)))
    size = sum(x["count"] for x in by_task.values())
    nonempty = [x for x in by_task.values() if x["count"]]
    scores = {}
    for d in DEPTHS:
        lost = sum(x["scores"][d]["lost"] for x in by_task.values())
        scores[d] = dict(lost=lost, micro=percent(lost, size),
                         macro=mean(x["scores"][d]["lost_pct"] for x in nonempty) if nonempty else None)
    return dict(count=size, nonempty=len(nonempty), by_task=by_task, scores=scores)


def history(cells, k):
    """At k, task k is newly acquired and is excluded from old-task statistics."""
    pairs = [(cells[i][task], cells[k][task]) for i, task in enumerate(TASKS[:k-1], 1)]
    old = pool([outcomes(start, end) for start, end in pairs])
    old.update(delta_nll=mean(b.stats["nll"]-a.stats["nll"] for a, b in pairs),
               valid_immediate=percent(sum(len(a.valid) for a, b in pairs), old["count"]),
               valid_final=percent(sum(len(b.valid) for a, b in pairs), old["count"]))
    return old


def depth_result(cells, d):
    raw = {str(k): {str(d): {task: c.stats for task, c in cells[k].items()}} for k in STAGES}
    ref = summarize_depth(raw, list(TASKS), d)
    metrics = {k: 100*v for k, v in ref.items() if k != "per_task"}
    per_task = {}
    for i, task in enumerate(TASKS, 1):
        start, end = cells[i][task], cells[len(TASKS)][task]
        part = pool([outcomes(start, end)])
        part.update(frozen=len(cells[0][task].correct), before=len(cells[i-1][task].correct),
                    nll_immediate=start.stats["nll"], nll_final=end.stats["nll"],
                    delta_nll=end.stats["nll"]-start.stats["nll"],
                    valid_immediate=len(start.valid), valid_final=len(end.valid),
                    capped_immediate=len(start.capped), capped_final=len(end.capped))
        per_task[task] = part
    trajectory = {k: history(cells, k) for k in range(2, len(TASKS)+1)}
    old = trajectory[len(TASKS)]
    require(math.isclose(metrics["forgetting"], old["forgetting"], abs_tol=1e-12),
            "Net correct counts differ from repository -BWT")
    require(math.isclose(metrics["average"], metrics["immediate"] - len(OLD)/len(TASKS)*old["forgetting"],
                         abs_tol=1e-12), "A = I + 0.9 BWT failed")
    metrics.update(forgetting=old["forgetting"], bwt=-old["forgetting"])
    return dict(metrics=metrics, old=old, per_task=per_task, trajectory=trajectory)


def contrast(results, lo, hi):
    a, b = results[lo], results[hi]
    count = a["old"]["count"]
    require(count == b["old"]["count"], "Unpaired contrast")
    diff = b["old"]["net_lost"] - a["old"]["net_lost"]
    omit = {}
    task_differences = {}
    for t in OLD:
        left, right = a["per_task"][t], b["per_task"][t]
        require(left["count"] == right["count"], "Unpaired task comparison")
        contribution = right["net_lost"] - left["net_lost"]
        task_differences[t] = percent(contribution, left["count"])
        omit[t] = percent(diff-contribution, count-left["count"])
    return dict(lo=lo, hi=hi, net_lost_delta=diff, delta=percent(diff, count),
                delta_nll=b["old"]["delta_nll"]-a["old"]["delta_nll"],
                task_differences=task_differences, leave_one_out=omit,
                positive_tasks=sum(v > 0 for v in task_differences.values()),
                negative_tasks=sum(v < 0 for v in task_differences.values()))


def summarize(seed, cube):
    depths = {d: depth_result(cube[d], d) for d in DEPTHS}
    differences = {f"{hi}-{lo}": contrast(depths, lo, hi) for lo, hi in CONTRASTS}
    ok = all(differences[k]["net_lost_delta"] > 0 for k in ("3-2", "4-3"))
    return dict(seed=seed, depths=depths, contrasts=differences, strictly_increasing=ok,
                common=common_subset(cube, OLD), common_new=common_subset(cube, OLD, require_new=True))


def estimate(values):
    values = list(values)
    usable = [v for v in values if v is not None]
    return dict(values=values, n=len(usable), mean=mean(usable) if usable else None,
                sd=stdev(usable) if len(usable) >= 2 else None)


def paired_changes(results, lo, hi):
    """Contrast two depths within each seed. Keep the two accuracy denominators identical."""
    def delta(r, key):
        if key.startswith("common_"):
            a, b = (r["common"]["scores"][d][key.removeprefix("common_")] for d in (lo, hi))
        else:
            left, right = (r["depths"][d]["old"] for d in (lo, hi))
            if key in ("immediate", "final"):
                require(left["count"] == right["count"], "Unpaired old tasks")
                return percent(right[key] - left[key], left["count"])
            a, b = left[key], right[key]
        return None if a is None or b is None else b-a

    return {key: estimate(delta(r, key) for r in results)
            for key in ("immediate", "final", "relative", "common_micro", "common_macro", "delta_nll")}


def leave_two_out(results, lo, hi):
    """Descriptive sensitivity only. No model is retrained and all task pairs are included."""
    def remaining(r, omit):
        pairs = [(r["depths"][lo]["per_task"][t], r["depths"][hi]["per_task"][t])
                 for t in OLD if t not in omit]
        return percent(sum(b["net_lost"] - a["net_lost"] for a, b in pairs),
                       sum(a["count"] for a, b in pairs))

    return [{"omitted": list(omit), **estimate(remaining(r, omit) for r in results)}
            for omit in combinations(OLD, 2)]


def trajectory_means(results):
    rows = {}
    for k in range(2, len(TASKS)+1):
        net = {d: [r["depths"][d]["trajectory"][k]["net_lost"] for r in results] for d in DEPTHS}
        counts = {r["depths"][d]["trajectory"][k]["count"] for d in DEPTHS for r in results}
        require(len(counts) == 1, "Unpaired stage sizes")
        denom = counts.pop()
        rows[k] = dict(count=denom, means={d: percent(sum(net[d]), len(results)*denom) for d in DEPTHS},
                       positive={f"{hi}-{lo}": sum(b > a for a, b in zip(net[lo], net[hi], strict=True))
                                 for lo, hi in CONTRASTS})
    return rows


def across_seeds(results):
    require([r["seed"] for r in results] == list(SEEDS), "Unpaired or missing replication")
    contrasts = {}
    for lo, hi in CONTRASTS:
        key = f"{hi}-{lo}"
        effect = estimate(r["contrasts"][key]["delta"] for r in results)
        denom = [r["depths"][lo]["old"]["count"] for r in results]
        require(len(set(denom)) == 1, "Differing sample counts across seeds")
        counts = [r["contrasts"][key]["net_lost_delta"] for r in results]
        effect["mean"] = percent(sum(counts), sum(denom))
        effect["positive"] = sum(x > 0 for x in counts)
        effect["by_task"] = {t: estimate(r["contrasts"][key]["task_differences"][t] for r in results)
                             for t in OLD}
        effect["leave_one_out"] = {t: mean(r["contrasts"][key]["leave_one_out"][t] for r in results)
                                   for t in OLD}
        effect["paired_changes"] = paired_changes(results, lo, hi)
        effect["leave_two_out"] = leave_two_out(results, lo, hi)
        contrasts[key] = effect
    depths = {}
    for d in DEPTHS:
        metrics = {k: estimate(r["depths"][d]["metrics"][k] for r in results)
                   for k in results[0]["depths"][d]["metrics"]}
        metrics.update({k: estimate(r["depths"][d]["old"][k] for r in results)
                        for k in ("relative", "lost_pct", "lost_invalid_pct", "lost_capped_pct", "delta_nll",
                                  "immediate_pct", "final_pct", "valid_immediate", "valid_final")})
        for pop in ("common", "common_new"):
            for average in ("micro", "macro"):
                metrics[f"{pop}_{average}"] = estimate(r[pop]["scores"][d][average] for r in results)
        depths[d] = metrics
    return dict(seeds=list(SEEDS), depths=depths, contrasts=contrasts, trajectory=trajectory_means(results),
                increasing_count=sum(r["strictly_increasing"] for r in results),
                increasing_mean=all(contrasts[k]["mean"] > 0 for k in ("3-2", "4-3")))
