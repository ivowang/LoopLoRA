"""匿名联合频数上的精确计数与任务内配对重采样。"""

from collections import Counter

import numpy as np


def pct(count, total):
    return 100 * count / total if total else None


def interval(strata):
    """每层给出差为 +1、−1 的题数和总题数。固定每层题数，题目等权。"""
    rng = np.random.default_rng(20270102)
    diffs = np.zeros(10000, dtype=np.int64)
    size = 0
    for plus, minus, total in strata:
        if total:
            tied = total - plus - minus
            pos, neg, _ = rng.multinomial(
                total, [plus / total, minus / total, tied / total], size=len(diffs)
            ).T
            diffs += pos - neg
            size += total
    if not size:
        return None, None
    diffs.sort()
    return pct(int(diffs[249]), size), pct(int(diffs[9749]), size)


def endpoint(rows):
    """按串行即时、串行最终、混合终点联表，差值统一为串行减混合。"""
    cells = Counter()
    bad = cap = overlap = 0
    for i, f, m, invalid, length, n in rows:
        cells[i, f, m] += n
        if i and not f:
            bad += invalid * n
            cap += length * n
            overlap += invalid * length * n
    lost = cells[1, 0, 0] + cells[1, 0, 1]
    gained = cells[0, 1, 0] + cells[0, 1, 1]
    both = cells[1, 1, 0] + cells[1, 1, 1]
    neither = cells[0, 0, 0] + cells[0, 0, 1]
    mixed_only = cells[1, 0, 1] + cells[0, 0, 1]
    serial_only = cells[1, 1, 0] + cells[0, 1, 0]
    mixed = cells[1, 1, 1] + cells[0, 1, 1] + mixed_only
    return dict(
        rows=sum(cells.values()),
        immediate=both + lost,
        final=both + gained,
        mixed=mixed,
        both=both,
        lost=lost,
        gained=gained,
        neither=neither,
        loss_pct=pct(lost, both + lost),
        lost_invalid=bad,
        lost_length=cap,
        lost_invalid_length=overlap,
        mixed_only=mixed_only,
        mixed_only_i1=cells[1, 0, 1],
        mixed_only_i0=cells[0, 0, 1],
        serial_only=serial_only,
        serial_only_i1=cells[1, 1, 0],
        serial_only_i0=cells[0, 1, 0],
        delta_i1=cells[1, 1, 0] - cells[1, 0, 1],
        delta_i0=cells[0, 1, 0] - cells[0, 0, 1],
        final_minus_mixed=serial_only - mixed_only,
        final_minus_mixed_pp=pct(serial_only - mixed_only, sum(cells.values())),
    )


def matched(rows):
    """同题比较两档或两方法。丢题数差按右减左计算。"""
    shared = Counter()
    exited = entered = exited_lost = entered_lost = total = 0
    for left_i, left_f, right_i, right_f, n in rows:
        total += n
        if left_i and right_i:
            shared[left_f, right_f] += n
        elif left_i:
            exited += n
            exited_lost += (1 - left_f) * n
        elif right_i:
            entered += n
            entered_lost += (1 - right_f) * n
    common = sum(shared.values())
    left = shared[0, 0] + shared[0, 1]
    right = shared[0, 0] + shared[1, 0]
    return dict(
        rows=total,
        left_risk=common + exited,
        right_risk=common + entered,
        shared=common,
        exited=exited,
        entered=entered,
        shared_left_lost=left,
        shared_right_lost=right,
        shared_both=shared[0, 0],
        shared_left_only=shared[0, 1],
        shared_right_only=shared[1, 0],
        shared_neither=shared[1, 1],
        exited_lost=exited_lost,
        entered_lost=entered_lost,
        left_lost=left + exited_lost,
        right_lost=right + entered_lost,
        shared_delta=right - left,
        turnover_delta=entered_lost - exited_lost,
        lost_delta=(right + entered_lost) - (left + exited_lost),
        shared_delta_pp=pct(right - left, common),
    )


def timing(paths):
    """只看该项刚学完至全部学完的观测。首次转错和末次转错只定位最终丢题。"""
    stages = [
        dict(first_miss_lost=0, last_exit_lost=0, lost_now=0, gained_now=0)
        for _ in range(len(next(iter(paths))) - 1)
    ]
    out = dict(
        rows=sum(paths.values()),
        lost=0,
        lost_after_recovery=0,
        kept_after_recovery=0,
        always_correct=0,
        gained=0,
        neither=0,
        transient_only=0,
        never_correct=0,
    )
    for path, n in paths.items():
        for stage, a, b in zip(stages, path[:-1], path[1:], strict=True):
            stage["lost_now"] += n * (a > b)
            stage["gained_now"] += n * (a < b)
        if path[0] == "1" and path[-1] == "0":
            first, last = path.index("10"), path.rindex("10")
            stages[first]["first_miss_lost"] += n
            stages[last]["last_exit_lost"] += n
            out["lost"] += n
            out["lost_after_recovery"] += n * (last != first)
        elif path[0] == "1":
            out["kept_after_recovery" if "0" in path else "always_correct"] += n
        elif path[-1] == "1":
            out["gained"] += n
        else:
            out["neither"] += n
            out["transient_only" if "1" in path else "never_correct"] += n
    return out, stages
