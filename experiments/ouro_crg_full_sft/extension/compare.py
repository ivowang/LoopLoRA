"""Paired four-depth analysis. Scores are percentages, score differences are percentage points."""

import math
from statistics import mean

from looplora.metrics import summarize_depth
from ..analysis import SEEDS, estimate, percent
from ..audit import require
from .trace_data import DEPTHS

ADJACENT = ((1, 2), (2, 3), (3, 4))
PAIRS = (*ADJACENT, (1, 4), (2, 4))
TOL = 1e-10


def common_items(hits, order, *, new_only=False):
    """Within a seed, pair the very same items at the four acquisition checkpoints."""
    tasks = {}
    require(set(hits) == set(DEPTHS), "Missing depth in common-item analysis")
    for task in hits[1]:
        k = order.index(task)+1
        require(k < len(order), "Only old tasks enter the item analysis")
        correct = {d: hits[d][task] for d in DEPTHS}
        selected = frozenset.intersection(*(group[k] for group in correct.values()))
        if new_only:
            selected = selected.difference(*(group[k-1] for group in correct.values()))
        lost = {d: len(selected-correct[d][len(order)]) for d in DEPTHS}
        tasks[task] = dict(count=len(selected), lost=lost)
    nonempty = [x for x in tasks.values() if x["count"]]
    total = sum(x["count"] for x in nonempty)
    scores = {}
    for d in DEPTHS:
        lost = sum(x["lost"][d] for x in nonempty)
        scores[d] = dict(lost=lost, micro=percent(lost, total), macro=mean(
            percent(x["lost"][d], x["count"]) for x in nonempty) if nonempty else None)
    return dict(count=total, nonempty=len(nonempty), tasks=tasks, scores=scores)


def check(left, right, message):
    require(math.isclose(left, right, abs_tol=TOL, rel_tol=1e-12), message)


def analyze_depth(cells, order, d, field="score"):
    last = len(order)
    require(set(cells) == set(range(last+1)) and last > 2 and len(set(order)) == last,
            "Missing stages or duplicate tasks")
    for points in cells.values():
        require(set(points) == set(order), "Missing evaluation tasks")
    matrix = {}
    for k, tasks in cells.items():
        matrix[str(k)] = {str(d): {t: p | {"score": p[field]} for t, p in tasks.items()}}
        for t, p in tasks.items():
            require((p["ids_sha256"], p["count"], p["tokens"]) ==
                    tuple(cells[0][t][v] for v in ("ids_sha256", "count", "tokens"))
                    and p["count"] > 0 and p["tokens"] >= p["count"] and 0 <= p[field] <= 1
                    and 0 <= p["nll"] < math.inf, "Unmatched test cell")
    reference = summarize_depth(matrix, list(order), d)

    def score(k, task):
        return 100*cells[k][task][field]

    tasks = {}
    for i, task in enumerate(order, 1):
        frozen, before, immediate, final = [score(k, task) for k in (0, i-1, i, last)]
        start, end = cells[i][task], cells[last][task]
        tasks[task] = dict(index=i, count=start["count"], frozen=frozen, before=before, immediate=immediate,
                           final=final, acquisition=immediate-before, forgetting=immediate-final,
                           nll_immediate=start["nll"], nll_final=end["nll"], delta_nll=end["nll"]-start["nll"])
    trajectory, changes = {}, {}
    for k in range(2, last+1):
        old = order[:k-1]
        # These increments telescope to F. The running old-task average uses a different denominator.
        changes[k] = {t: score(k-1, t)-score(k, t) for t in old}
        trajectory[k] = dict(immediate=mean(tasks[t]["immediate"] for t in old),
                             retained=mean(score(k, t) for t in old),
                             forgetting=mean(tasks[t]["immediate"]-score(k, t) for t in old),
                             contribution=math.fsum(changes[k].values())/(last-1),
                             delta_nll=mean(cells[k][t]["nll"]-tasks[t]["nll_immediate"] for t in old))
        check(math.fsum(row["contribution"] for row in trajectory.values()),
              (k-1)*trajectory[k]["forgetting"]/(last-1), "Wrong cumulative stage contributions")
    for i, t in enumerate(order[:-1], 1):
        check(math.fsum(changes[k][t] for k in range(i+1, last+1)), tasks[t]["forgetting"],
              "Per-task step losses do not sum to final forgetting")
    end = trajectory[last]
    forget = end["forgetting"]
    metrics = {key: mean(row[key] for row in tasks.values()) for key in ("immediate", "acquisition")}
    metrics.update(frozen_average=mean(x["frozen"] for x in tasks.values()),
                   average=mean(x["final"] for x in tasks.values()),
                   forward_transfer=mean(tasks[t]["before"]-tasks[t]["frozen"] for t in order[1:]),
                   forgetting=forget, bwt=-forget)
    for key, value in metrics.items():
        check(value, 100*reference[key], "Mismatch with looplora.metrics for "+key)
    metrics.update(old_immediate=end["immediate"], old_final=end["retained"],
                   gain_from_frozen=metrics["average"]-metrics["frozen_average"],
                   relative=100*forget/end["immediate"] if end["immediate"] else None,
                   delta_nll=end["delta_nll"])
    check(metrics["old_immediate"]-metrics["old_final"], forget, "Old-task decomposition failed")
    check(metrics["immediate"]-metrics["average"], forget*(last-1)/last, "I−A decomposition failed")
    return dict(metrics=metrics, tasks=tasks, trajectory=trajectory, changes=changes)


def difference(left, right):
    if left is None or right is None:
        return None
    return right-left


def contrast(depths, order, lo, hi):
    left, right = depths[lo], depths[hi]
    a, b = left["metrics"], right["metrics"]
    require(a.keys() == b.keys(), "Nonmatching metric sets")
    changes = {key: difference(a[key], b[key]) for key in a}
    per_task = {t: right["tasks"][t]["forgetting"]-left["tasks"][t]["forgetting"] for t in order[:-1]}
    omitted = {t: mean(v for name, v in per_task.items() if name != t) for t in per_task}
    by_stage = {k: right["trajectory"][k]["contribution"]-left["trajectory"][k]["contribution"]
                for k in range(2, len(order)+1)}
    check(mean(per_task.values()), changes["forgetting"], "Task contributions disagree with F")
    check(math.fsum(by_stage.values()), changes["forgetting"], "Stage contributions disagree with F")
    check(changes["old_immediate"]-changes["old_final"], changes["forgetting"], "Paired F mismatch")
    return dict(metrics=changes, per_task=per_task, leave_one_out=omitted, by_stage=by_stage)


def analyze_seed(cube, seed, order, field="score", diagnostic=None):
    require(set(cube) == set(DEPTHS), "Missing depth")
    depths = {d: analyze_depth(cube[d], order, d, field) for d in DEPTHS}
    for t in order:
        require(len({tuple(cube[d][0][t][k] for k in ("count", "ids_sha256", "tokens"))
                     for d in DEPTHS}) == 1, "Different samples across depths")
    if diagnostic is not None:
        for d in DEPTHS:
            metrics, old = depths[d]["metrics"], diagnostic["old"][d]
            check(metrics["forgetting"], 100*old["net_lost"]/old["count"], "Net item loss disagrees with F")
            metrics.update(forgetting=old["forgetting"], bwt=-old["forgetting"],
                           lost_rate=old["lost_pct"], valid_final=old["valid_final"],
                           common_loss=diagnostic["common"]["scores"][d]["micro"],
                           common_new_loss=diagnostic["common_new"]["scores"][d]["micro"])
    pairs = {f"{hi}-{lo}": contrast(depths, order, lo, hi) for lo, hi in PAIRS}
    increasing = all(pairs[f"{hi}-{lo}"]["metrics"]["forgetting"] > TOL for lo, hi in ADJACENT)
    return dict(seed=seed, field=field, depths=depths, contrasts=pairs, strictly_increasing=increasing)


def aggregate(runs, order):
    require(tuple(r["seed"] for r in runs) == SEEDS and len({r["field"] for r in runs}) == 1,
            "Expected paired seeds 11, 22, 33 for one metric")
    depths, pairs = {}, {}
    for d in DEPTHS:
        rows = [r["depths"][d] for r in runs]
        metrics = {k: estimate(row["metrics"][k] for row in rows) for k in rows[0]["metrics"]}
        tasks = {t: {key: estimate(row["tasks"][t][key] for row in rows)
                     for key in rows[0]["tasks"][t] if key not in ("index", "count")} for t in order}
        history = {k: {key: estimate(row["trajectory"][k][key] for row in rows)
                       for key in rows[0]["trajectory"][k]} for k in range(2, len(order)+1)}
        depths[d] = dict(metrics=metrics, tasks=tasks, trajectory=history)
    for lo, hi in PAIRS:
        key = f"{hi}-{lo}"
        rows = [r["contrasts"][key] for r in runs]
        pair = {group: {k: estimate(row[group][k] for row in rows) for k in rows[0][group]}
                for group in ("metrics", "per_task", "leave_one_out", "by_stage")}
        values = pair["metrics"]["forgetting"]["values"]
        pair["direction"] = dict(positive=sum(x > TOL for x in values),
                                 tied=sum(abs(x) <= TOL for x in values),
                                 negative=sum(x < -TOL for x in values))
        check(mean(values), depths[hi]["metrics"]["forgetting"]["mean"]
              - depths[lo]["metrics"]["forgetting"]["mean"], "Unpaired mean difference")
        pairs[key] = pair
    return dict(runs=runs, order=list(order), seeds=list(SEEDS), field=runs[0]["field"],
                increasing=sum(r["strictly_increasing"] for r in runs), depths=depths, contrasts=pairs)
