"""Paired order effects with equal-weight development strata and exploratory contrasts."""

import numpy as np

from .analytics import paired, stage
from .records import ARMS, DEV, aligned, stage_scores

INTERACTION = "rl_gap_minus_sft_gap"


def mean_contrast(pairs):
    """Resample questions within each domain, then average fixed domain means."""
    if not pairs:
        raise ValueError("No strata")
    if len(pairs) == 1:
        return paired(*pairs[0])
    rng = np.random.default_rng(101)
    samples = np.zeros(10000)
    n = win = loss = 0
    first, second = [], []
    for a, b in pairs:
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
            raise ValueError("Incompatible strata")
        diff = a - b
        n += len(a)
        win += int((diff > 0).sum())
        loss += int((diff < 0).sum())
        first.append(a.mean())
        second.append(b.mean())
        values, counts = np.unique(diff, return_counts=True)
        samples += (rng.multinomial(len(a), counts / len(a), size=len(samples)) @ values) / len(a)
    lo, hi = np.quantile(samples * (100 / len(pairs)), [0.025, 0.975])
    x, y = float(100 * np.mean(first)), float(100 * np.mean(second))
    return dict(
        n=n,
        first=x,
        second=y,
        diff=x - y,
        low=float(lo),
        high=float(hi),
        win=win,
        loss=loss,
        tie=n - win - loss,
    )


def contrasts(panels, d, mode, suite, *, reject_truncated=False, step=192):
    """Return first, second and shared start vectors for each available pair."""
    key = ("start", d, mode, suite)
    if key not in panels:
        return {}
    observed = {}
    for obj in ("sft", "rl"):
        keys = [(f"{arm}-{obj}-{step:03d}", d, mode, suite) for arm in ("seq", "mixed")]
        if not all(k in panels for k in keys):
            continue
        rows = [panels[k] for k in (*keys, key)]
        scores = aligned(*rows)
        if reject_truncated:
            scores *= np.array([[r["end"] != "length" for r in row] for row in rows])
        observed[obj] = tuple(scores)
    if "sft" in observed and "rl" in observed:
        a, b, _ = observed["sft"]
        rl_seq, rl_mix, _ = observed["rl"]
        observed[INTERACTION] = (rl_seq - rl_mix, a - b, None)
    return observed


def summarize(panels, *, reject_truncated=False, by_depth=False, step=192):
    cells = {}
    for point, d, mode, suite in sorted(panels):
        if point != "start" or mode == "sample":
            continue
        if by_depth and (mode != "dev" or d <= 1 or ("start", d - 1, mode, suite) not in panels):
            continue
        pairs = contrasts(panels, d, mode, suite, reject_truncated=reject_truncated, step=step)
        if by_depth:
            # Same item and order must also hold between adjacent depths.
            aligned(panels[point, d, mode, suite], panels[point, d - 1, mode, suite])
            prev = contrasts(panels, d - 1, mode, suite, reject_truncated=reject_truncated, step=step)
            pairs = {
                obj: (a - b, prev[obj][0] - prev[obj][1], None)
                for obj, (a, b, _) in pairs.items()
                if obj in prev
            }
        for obj, vectors in pairs.items():
            cells.setdefault((d, mode, obj), {})[suite] = vectors
    output = []
    for (d, mode, obj), tasks in sorted(cells.items()):
        groups = {task: [vectors] for task, vectors in tasks.items()}
        if mode == "dev" and all(k in tasks for k in DEV[:3]):
            groups["dev3"] = [tasks[k] for k in DEV[:3]]
        for suite, values in groups.items():
            item = dict(depth=d, mode=mode, suite=suite, objective=obj)
            if by_depth:
                item.update(reference=d - 1)
            if not by_depth and obj != INTERACTION:
                start = float(100 * np.mean([v[2].mean() for v in values]))
                item.update(
                    start=start,
                    seq_change=float(100 * np.mean([(v[0] - v[2]).mean() for v in values])),
                    mix_change=float(100 * np.mean([(v[1] - v[2]).mean() for v in values])),
                )
            output.append(dict(**item, **mean_contrast([(a, b) for a, b, _ in values])))
    return output


def terminal(panels):
    return summarize(panels)


def interim(panels):
    """Match update count. The two schedules have different domain exposures at these checkpoints."""
    dev = {key: value for key, value in panels.items() if key[2] == "dev"}
    return [dict(step=t, **x) for t in (64, 128) for x in summarize(dev, step=t)]


def vs_start(panels):
    """Paired changes vs the shared frozen warm-up, including domain-level strata."""
    grouped = {}
    for (point, d, mode, k), start in sorted(panels.items()):
        if point != "start" or mode == "sample":
            continue
        for arm in ARMS:
            key = (arm + "-192", d, mode, k)
            if key in panels:
                grouped.setdefault((arm, d, mode), {})[k] = aligned(panels[key], start)
    records = []
    for (arm, d, mode), tasks in sorted(grouped.items()):
        cells = {name: [value] for name, value in tasks.items()}
        if mode == "dev" and all(k in tasks for k in DEV[:3]):
            cells["dev3"] = [tasks[k] for k in DEV[:3]]
        for name, values in cells.items():
            records.append(dict(arm=arm, depth=d, mode=mode, suite=name, **mean_contrast(values)))
    return records


def cap_sensitivity(panels):
    return summarize(panels, reject_truncated=True)


def depth_interaction(panels):
    return summarize(panels, by_depth=True)


def compare_windows(panels):
    """Chronological score changes within one arm, read out at two adjacent depths."""
    rows = []
    for arm in ARMS:
        for d in range(2, 5):
            total_changes = []
            for suite in DEV[:3]:
                try:
                    upper, lower = (stage_scores(panels, arm, v, suite) for v in (d, d - 1))
                except KeyError:
                    continue
                aligned(panels["start", d, "dev", suite], panels["start", d - 1, "dev", suite])
                total_changes.append((upper[-1] - upper[0], lower[-1] - lower[0]))
                k = stage(suite)
                for name, i, j in (
                    ("forward", 0, k - 1),
                    ("gain", k - 1, k),
                    ("remaining", k, 3),
                    ("net", 0, 3),
                ):
                    if i == j:
                        continue
                    effect = paired(upper[j] - upper[i], lower[j] - lower[i])
                    rows.append(
                        dict(
                            arm=arm,
                            suite=suite,
                            depth=d,
                            reference=d - 1,
                            quantity=name,
                            begin=64 * i,
                            end=64 * j,
                            **effect,
                        )
                    )
            if len(total_changes) == 3:
                rows.append(
                    dict(
                        arm=arm,
                        suite="dev3",
                        depth=d,
                        reference=d - 1,
                        quantity="net",
                        begin=0,
                        end=192,
                        **mean_contrast(total_changes),
                    )
                )
    return rows
