"""Sensitivity of fixed endpoint contrasts to choosing the earlier budget on separate prompts."""

from collections import Counter
import numpy as np
from .analysis import LABELS, SEED, TRACE, CRG, extract, load_table
from .analysis import BINARY, DRAWS, clustered, conditional, intervals
from .catalog import require
from .combine import REPORT, archived_peaks
from .analysis import require_grid
from .measure import write_csv

SPLITS = 2000


def split_masks(cluster, *, n, seed):
    groups, idx = np.unique(cluster, return_inverse=True)
    count = len(groups)
    require(n > 0 and count > 1, "Not enough prompt groups")
    rng = np.random.default_rng(seed)
    permuted = np.argsort(rng.random((n, count)), axis=1)
    first = permuted[:, idx] < count // 2
    second = ~first
    return first / first.sum(axis=1, keepdims=True), second / second.sum(axis=1, keepdims=True)


def choose(scores, end):
    require(0 < end < scores.shape[1], "Need earlier budgets")
    return np.argmax(scores[:, :end], axis=1)


def held_out(search, review, end):
    require(search.shape == review.shape and search.shape[-1] == len(LABELS), "Misaligned halves")
    chosen = choose(search[:, :, LABELS.index("S")], end)
    delta = review[:, end] - review[np.arange(len(review)), chosen]
    require(np.allclose(delta[:, 0] - delta[:, 4], delta[:, 1]), "Broken decomposition")
    return chosen, delta


def selection(group, panel, n=SPLITS):
    method, tag = group
    grid = sorted(panel)
    targets = [b for b in (256, 512) if b in grid and grid.index(b) >= 2]
    if not targets:
        return [], []
    order = TRACE if tag.endswith("trace") else CRG
    left = np.zeros((n, len(grid), len(LABELS)))
    right = np.zeros_like(left)
    for i, name in enumerate(order):
        x, clusters, _ = extract(panel, name, grid)
        masks = split_masks(clusters, n=n, seed=SEED * 1000 + 10 * len(order) + i)
        for dest, mask in zip((left, right), masks, strict=True):
            dest += (mask @ x.reshape(len(x), -1)).reshape(dest.shape) / len(order)
    rows, details = [], []
    for b in targets:
        end = grid.index(b)
        selected, delta = held_out(np.concatenate([left, right]), np.concatenate([right, left]), end)
        count = Counter(selected)
        dropped = delta[:, 1] < -1e-9
        dominated = (delta[:, 4] + delta[:, 0]) > 1e-9
        ctx = dict(method=method, tag=tag, target=b * 1000, folds=len(delta))
        values = dict(zip(LABELS, delta.mean(0), strict=True))
        rows.append(
            dict(
                **ctx,
                **{"delta_" + k: v for k, v in values.items()},
                lower_final=float(np.mean(dropped)),
                count_lower_final=int(dropped.sum()),
                count_lower_and_larger_F=int((dropped & dominated).sum()),
                lower_immediate=float(np.mean(delta[:, 0] < 0)),
                worse_retention=float(np.mean(delta[:, 4] > 0)),
            )
        )
        for j, budget in enumerate(grid[:end]):
            details.append(
                dict(**ctx, picked=budget * 1000, count=count[j], fraction=count[j] / len(selected))
            )
    return rows, details


def uncapped(x, length_a, length_p, j, k):
    """Same items, all four generations stopped before exhausting their cap."""
    keep = (length_a[:, [j, k]] == 0).all(1) & (length_p[:, [j, k]] == 0).all(1)
    if not keep.any():
        return dict(stopped=0, delta_A=None, delta_P=None, delta_F=None)
    a, p = (x[keep, k, :2] - x[keep, j, :2]).mean(0)
    return dict(stopped=int(keep.sum()), delta_A=a, delta_P=p, delta_F=a - p)


def pooled(counts):
    denom, numer = counts.sum(axis=1).T
    keep = denom > 0
    lo, hi = (
        np.quantile(100 * numer[keep] / denom[keep], [0.025, 0.975]) if keep.mean() >= 0.99 else (None, None)
    )
    return dict(defined_draws=int(keep.sum()), pooled_rate_lo=lo, pooled_rate_hi=hi)


def support(group, panel, n=DRAWS, *, peak):
    method, tag = group
    order = TRACE if tag.endswith("trace") else CRG
    grid = sorted(panel)
    data = [extract(panel, task, grid) for task in order]
    pairs = intervals(grid, peak)
    stopped = []
    binary = {pair: [] for pair in pairs}
    draws = {pair: [] for pair in pairs}
    for i, (task, (x, cluster, info)) in enumerate(zip(order, data, strict=True)):
        blocks = []
        for (low, high), reason in pairs.items():
            ctx = dict(method=method, tag=tag, low=low * 1000, high=high * 1000, reason=reason)
            j, k = grid.index(low), grid.index(high)
            stopped.append(
                dict(**ctx, task=task, count=len(x), **uncapped(x, info["length_A"], info["length_P"], j, k))
            )
            if task in BINARY and i < len(order) - 1:
                a, b = x[:, j], x[:, k]
                binary[low, high].append(conditional(a, b))
                common = (a[:, 0] == 100) & (b[:, 0] == 100)
                blocks.append(np.stack([common, common * (a[:, 1] - b[:, 1]) / 100], axis=1))
        if blocks:
            stats = clustered(
                np.stack(blocks, axis=1), cluster, n=n, seed=SEED * 100 + 10 * len(order) + i
            ) * len(x)
            for j, pair in enumerate(pairs):
                draws[pair].append(stats[:, j])
    outputs = []
    excluding = []
    for (low, high), reason in pairs.items():
        records = binary[low, high]
        totals = {k: sum(row[k] for row in records) for k in records[0] if k != "delta_loss_rate"}
        require(
            totals["extra_losses"] == totals["new_losses"] - totals["recovered"], "Lost and recovered counts"
        )
        rates = [r["delta_loss_rate"] for r in records if r["common"]]
        outputs.append(
            dict(
                method=method,
                tag=tag,
                low=low * 1000,
                high=high * 1000,
                reason=reason,
                **totals,
                tasks_with_support=len(rates),
                macro_rate=np.mean(rates) if rates else None,
                pooled_rate=100 * totals["extra_losses"] / totals["common"] if rates else None,
                **pooled(np.stack(draws[low, high], axis=1)),
            )
        )
        block = np.stack(draws[low, high], axis=1)
        for index, task in enumerate(t for t in order[:-1] if t in BINARY):
            rest = {k: total - records[index][k] for k, total in totals.items()}
            excluding.append(
                dict(
                    method=method,
                    tag=tag,
                    low=low * 1000,
                    high=high * 1000,
                    excluded=task,
                    **rest,
                    pooled_rate=100 * rest["extra_losses"] / rest["common"] if rest["common"] else None,
                    **pooled(np.delete(block, index, axis=1)),
                )
            )
    return outputs, stopped, excluding


def fixed_cohort(tag, panel, *, peak, n=DRAWS):
    """Trace one fixed set of learned binary items across the whole long-budget tail."""
    from .analysis import qbounds

    grid = [32, 64, 128, 256] + ([] if tag == "inkling-trace" else [512])
    require(sorted(k for k in panel if k >= 32) == grid, "Incomplete long-budget cohort")
    order = TRACE if tag.endswith("trace") else CRG
    t = len(order)
    curve, contrasts = [], []
    totals = np.zeros((len(grid), 2))
    boot = np.zeros((n, len(grid), 2))
    losses = np.zeros((len(grid), 3), dtype=int)
    eligible = common = 0

    def trace(task, count, kept, lost, points):
        for b, (missed, stored, mixed), score in zip(grid, lost, points, strict=True):
            curve.append(
                dict(
                    method="fisher",
                    tag=tag,
                    budget=b * 1000,
                    task=task,
                    eligible=count,
                    common=kept,
                    lost=int(missed),
                    wrong_S=int(stored),
                    wrong_M=int(mixed),
                    rate=100 * missed / kept if kept else None,
                    fixed_F=score,
                )
            )

    for i, task in enumerate(order):
        x, clusters, _ = extract(panel, task, grid)
        fixed = np.zeros(x.shape[:2])
        if task in BINARY and i < t - 1:
            require(np.isin(x[:, :, :4], [0, 100]).all(), "Nonbinary question in fixed cohort")
            keep = (x[:, :, 0] == 100).all(axis=1)
            fixed[keep] = 100 - x[keep, :, 1]
            lost = np.count_nonzero(x[keep, :, 1:4] == 0, axis=0)
            trace(task, len(x), int(keep.sum()), lost, fixed.mean(axis=0) / t)
            common += int(keep.sum())
            eligible += len(x)
            losses += lost
        # Retain every original task denominator, including tasks outside this subset.
        components = np.stack([fixed, x[:, :, 4] - fixed], axis=2)
        totals += components.mean(axis=0) / t
        boot += clustered(components, clusters, n=n, seed=SEED * 100 + 10 * t + i) / t
    trace("all", eligible, common, losses, totals[:, 0])
    for (low, high), reason in intervals(grid, peak).items():
        j, k = grid.index(low), grid.index(high)
        change = totals[k] - totals[j]
        distribution = boot[:, k] - boot[:, j]
        draws = {
            "delta_fixed_F": distribution[:, 0],
            "delta_rest_F": distribution[:, 1],
            "delta_F": distribution.sum(1),
        }
        contrasts.append(
            dict(
                method="fisher",
                tag=tag,
                low=low * 1000,
                high=high * 1000,
                reason=reason,
                delta_fixed_F=change[0],
                delta_rest_F=change[1],
                delta_F=change.sum(),
                **qbounds(draws, draws),
            )
        )
    return curve, contrasts


def build(report, *, partial=False):
    summary = []
    selection_counts = []
    fixed = []
    contributions = []
    common = []
    loo = []
    stopped = []
    panels = load_table(report / "observations.csv.gz")
    require_grid(panels, REPORT, partial=partial, publish=report.resolve() == REPORT.resolve())
    peaks = archived_peaks(REPORT)
    for group, panel in sorted(panels.items()):
        a, b = ([], []) if partial else selection(group, panel)
        if not partial and group[0] == "fisher":
            curve, differences = fixed_cohort(group[1], panel, peak=peaks[group])
            fixed.extend(curve)
            contributions.extend(differences)
        summary.extend(a)
        selection_counts.extend(b)
        within, no_length, other = support(group, panel, peak=peaks[group])
        loo.extend(other)
        common.extend(within)
        stopped.extend(no_length)
    write_csv(report / "common-summary.csv", common)
    write_csv(report / "uncapped.csv", stopped)
    write_csv(report / "common-loo.csv", loo)
    if not summary:
        return []
    from .catalog import read_csv

    overall = {
        (r["tag"], int(r["low"]), int(r["high"])): r
        for r in read_csv(report / "contrasts.csv")
        if r["method"] == "fisher"
    }
    for r in contributions:
        other = overall[r["tag"], r["low"], r["high"]]
        require(
            all(abs(float(other[k]) - r[k]) < 1e-8 for k in ("delta_F", "delta_F_lo", "delta_F_hi")),
            "Fixed subset and remainder must recover the all-task contrast",
        )
    write_csv(report / "fixed-cohort.csv", fixed)
    write_csv(report / "fixed-contribution.csv", contributions)
    write_csv(report / "held-out.csv", summary)
    write_csv(report / "selection.csv", selection_counts)
    return summary


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=REPORT)
    cli.add_argument("--preview", action="store_true")
    opts = cli.parse_args()
    print("comparisons", len(build(opts.report, partial=opts.preview)))
