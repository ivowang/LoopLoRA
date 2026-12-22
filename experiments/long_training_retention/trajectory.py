"""Exploratory follow-up on frozen prefixes. Evaluate only intervening, previously seen tasks."""

from argparse import ArgumentParser
from contextlib import nullcontext
import csv
import gzip
import os
from pathlib import Path
from statistics import fmean

from .catalog import TAGS, Run, digest, read_csv, require, sha, tasks
from .combine import REPORT
from .measure import local, write_csv

FOCUS = {
    "ouro-trace": (64000, 256000),
    "inkling-trace": (32000, 256000),
    "ouro-crg": (256000, 512000),
    "inkling-crg": (256000, 512000),
}


def windows():
    # Additional last-budget comparison after seeing the paired Ouro TRACE recovery.
    yield from FOCUS.items()
    yield "ouro-trace", (64000, 512000)


def targets(tag):
    return sorted({b for group, pair in windows() if group == tag for b in pair})


def intermediate(n):
    for k in range(2, n):
        for i in range(1, k):
            yield k, i


def matrix(rows, order):
    values = {}
    for row in rows:
        k, i = int(row["stage"]), int(row["position"])
        score = float(row["score"])
        require(
            1 <= i <= k <= len(order)
            and order[i - 1] == row["task"]
            and 0 <= score <= 100
            and (k, i) not in values,
            "Invalid or repeated trajectory cell",
        )
        values[k, i] = score
    require(len(values) == len(order) * (len(order) + 1) // 2, "Incomplete seen-task trajectory")
    return values


def stage_contrasts(low, high, order):
    """Net loss entering a stage, divided by T for an exact bridge to terminal forgetting."""
    n = len(order)
    flows, by_task = [], []
    for k in range(2, n + 1):
        ctx = dict(stage=k, learned=order[k - 1])
        pairs = []
        for i in range(1, k):
            a, b = (m[k - 1, i] - m[k, i] for m in (low, high))
            pairs.append(dict(**ctx, position=i, task=order[i - 1], low_F=a, high_F=b, delta_F=b - a))
        by_task.extend(pairs)
        flows.append(
            dict(**ctx, **{key: sum(r[key] for r in pairs) / n for key in ("low_F", "high_F", "delta_F")})
        )
    for name, table in [("low_F", low), ("high_F", high)]:
        for i in range(1, n):
            total = sum(r[name] for r in by_task if r["position"] == i)
            require(abs(total - (table[i, i] - table[n, i])) < 1e-8, "Stage loss mismatch")
        require(
            abs(sum(r[name] for r in flows) - fmean(table[i, i] - table[n, i] for i in range(1, n + 1)))
            < 1e-8,
            "Stage contributions do not match the macro gap",
        )
    return flows, by_task


def generate(opts, ev, jobs):
    from experiments.ouro_crg_full_sft.common import lock
    from .native import process

    tag = opts.tag
    n = len(tasks(opts.source, tag))
    cells = [(k, i) for k, i in intermediate(n) if not opts.stages or k in opts.stages]
    require(
        cells and (not opts.stages or set(opts.stages) == {k for k, _ in cells}), "Intervening stages only"
    )
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(gpu in ("0", "1", "2", "3"), "Use one of the first four devices")
    with lock(opts.home / "native" / "devices" / gpu):
        dev = ev.inputs(tag, "dev")
        backend = ev.initialize(tag)
        backend.model.eval()
        if tag == "inkling-trace":
            ev.stage_vocabulary(backend)
        if tag.startswith("ouro"):
            ev.ouro.validate_model(backend)
        with ev.ink.native(backend) if tag.startswith("inkling") else nullcontext():
            for run in jobs:
                process(backend, ev, opts, run, dev, cells)


def audit(opts, ev, jobs):
    dev = ev.inputs(opts.tag, "dev")
    names = tasks(opts.source, opts.tag)
    for run in jobs:
        rows, receipts = [], []
        ref = run.reference(opts.source)
        primary = read_csv(opts.home / "items" / run.slug / "receipts.csv")
        original = {int(r["stage"]): r for r in primary if r["stage"] == r["position"]}
        for k, i in intermediate(len(names)):
            task = names[i - 1]
            info, _, scores = local(opts.output / run.slug, ref, i, k, task, dev[i - 1], digest(ev.code_id()))
            first = original[k]
            require(
                info["projection_sha256"] == first["projection"]
                and info["hardware"] == first["hardware"]
                and info["torch"] == first["torch"]
                and info["runner"] == first["runner"]
                and info["source"]["decoder"] == first["decoder"]
                and info["source"]["history"] == first["history"]
                and info["source"]["ids"] == original[i]["ids"],
                "Different prefix or evaluation protocol",
            )
            base = dict(tag=run.tag, budget=run.budget, stage=k, position=i, task=task)
            receipts.append(
                dict(
                    **base,
                    count=len(scores),
                    score=info["score"] * 100,
                    ids=info["source"]["ids"],
                    projection=info["projection_sha256"],
                    predictions=info["rows_sha256"],
                    runner=info["runner"],
                    selection_code=sha(__file__),
                    elapsed=info["elapsed"],
                    peak=info["peak"],
                )
            )
            for j, v in enumerate(scores):
                rows.append(
                    dict(
                        **base,
                        item=j,
                        cluster=v["cluster"],
                        score=v["value"],
                        length=v["length"],
                        tokens=v["tokens"],
                    )
                )
        folder = opts.home / "path-items" / run.slug
        write_csv(folder / "cells.csv", receipts)
        write_csv(folder / "items.csv.gz", rows)
        print("verified", run.slug, len(receipts), len(rows), flush=True)


def combine(home, report):
    receipts, items = [], []
    for tag in TAGS:
        for b in targets(tag):
            folder = home / "path-items" / Run("fisher", tag, b).slug
            cells = read_csv(folder / "cells.csv")
            with gzip.open(folder / "items.csv.gz", "rt", encoding="utf-8", newline="") as f:
                answers = list(csv.DictReader(f))
            require(
                all(r["tag"] == tag and int(r["budget"]) == b for r in cells + answers), "Wrong trajectory"
            )
            receipts.extend(cells)
            items.extend(answers)
    require(len(receipts) == 249 and len(items) == 62669, "Unexpected intermediate coverage")
    write_csv(report / "intermediate.csv", receipts)
    write_csv(report / "intermediate-items.csv.gz", items)


def per_stage(paths, clusters, *, n, seed):
    import numpy as np
    from .analysis import clustered

    require(
        paths.ndim == 3 and paths.shape[1] == 2 and paths.shape[2] > 1 and np.isfinite(paths).all(),
        "Two paths with at least one later stage required",
    )
    increments = paths[:, :, :-1] - paths[:, :, 1:]
    diff = increments[:, 1] - increments[:, 0]
    return clustered(diff, clusters, n=n, seed=seed)


def complete_flows(mats, order, flows, macro, direct):
    """Insert the first stage and include acquisition of each newly observed task."""
    import numpy as np

    n = len(order)
    result = [dict(stage=1, learned=order[0], low_F=0.0, high_F=0.0, delta_F=0.0)] + list(flows)
    a = direct[:, :, 0]
    f = np.column_stack((np.zeros(len(macro)), macro))
    p = a - f
    require(
        np.allclose(direct[:, :, 2].sum(1), f.sum(1), rtol=0, atol=1e-9)
        and np.allclose(direct[:, :, 1].sum(1), p.sum(1), rtol=0, atol=1e-9),
        "Stage reconstructions diverge on individual paired draws",
    )
    for i, r in enumerate(result):
        k = i + 1
        r["delta_A"] = (mats[1][k, k] - mats[0][k, k]) / n
        r["delta_P"] = r["delta_A"] - r["delta_F"]
        for key, draws in zip(("delta_A", "delta_F", "delta_P"), (a, f, p), strict=True):
            r[key + "_lo"], r[key + "_hi"] = np.quantile(draws[:, i], [0.025, 0.975])
    require(
        abs(sum(r["delta_P"] for r in result) - fmean(mats[1][n, i] - mats[0][n, i] for i in range(1, n + 1)))
        < 1e-8,
        "Terminal mean does not telescope",
    )
    return result


def simultaneous(center, draws):
    """Paired max statistic, scaled by each stage's bootstrap standard deviation."""
    import numpy as np

    require(
        center.ndim == 1
        and draws.ndim == 2
        and draws.shape[1] == len(center) > 0
        and len(draws) > 1
        and np.isfinite(draws).all()
        and np.isfinite(center).all(),
        "Misaligned stage uncertainty",
    )
    se = draws.std(axis=0, ddof=1)
    require((se > 1e-12).all(), "Stage with no sampling variation")
    q = np.quantile(np.max(np.abs(draws - center) / se, axis=1), 0.95)
    return dict(q=q, lo=center - q * se, hi=center + q * se)


def stage_family(stages, blocks):
    """All five windows share the same prompt draw within each benchmark and task."""
    import numpy as np

    selected = [r for r in stages if r["stage"] > 1]
    require(len(selected) == 39, "Expected all nontrivial stages in five contrasts")
    band = simultaneous(np.array([r["delta_F"] for r in selected]), np.column_stack(blocks))
    for r in stages:
        r.update(family_size=len(selected), family_q=band["q"], family_F_lo=None, family_F_hi=None)
    for r, lo, hi in zip(selected, band["lo"], band["hi"], strict=True):
        r.update(family_F_lo=lo, family_F_hi=hi)


def build(report):
    from collections import defaultdict
    import numpy as np
    from .analysis import TRACE, CRG, DRAWS, SEED, extract, load_table, require_grid

    from .analysis import clustered

    panels = load_table(report / "observations.csv.gz")
    require_grid(panels, REPORT)
    base = read_csv(report / "receipts.csv")
    more = read_csv(report / "intermediate.csv")
    with gzip.open(report / "intermediate-items.csv.gz", "rt", encoding="utf8", newline="") as stream:
        by_key = defaultdict(list)
        for row in csv.DictReader(stream):
            by_key[row["tag"], int(row["budget"]), int(row["stage"]), int(row["position"])].append(row)
    contrasts = read_csv(report / "contrasts.csv")
    stages, contributions, table, blocks = [], [], [], []
    used = set()
    recorded = set()
    for tag, pair in windows():
        order = TRACE if tag.endswith("trace") else CRG
        n = len(order)
        series = panels["fisher", tag]
        bounds = [b // 1000 for b in pair]
        ctx = dict(tag=tag, low=pair[0], high=pair[1])
        mats = []
        for b in pair:
            original = [
                r for r in base if r["method"] == "fisher" and r["tag"] == tag and int(r["budget"]) == b
            ]
            diagonal = {int(r["stage"]): r for r in original if r["stage"] == r["position"]}
            added = [r for r in more if r["tag"] == tag and int(r["budget"]) == b]
            require(len(added) == (n - 1) * (n - 2) // 2 and len(original) == 2 * n - 1, "Missing receipts")
            values = matrix(original + added, order)
            for row in original + added:
                k, i = int(row["stage"]), int(row["position"])
                require(
                    row["projection"] == diagonal[k]["projection"]
                    and row["ids"] == diagonal[i]["ids"]
                    and row["runner"] == diagonal[k]["runner"]
                    and row["count"] == diagonal[i]["count"],
                    "Different model, sample or decoder",
                )
            for (k, i), score in sorted(values.items()):
                if (tag, b, k, i) in recorded:
                    continue
                recorded.add((tag, b, k, i))
                table.append(
                    dict(
                        tag=tag,
                        budget=b,
                        stage=k,
                        seen=diagonal[k]["seen"],
                        learned=order[k - 1],
                        position=i,
                        task=order[i - 1],
                        score=score,
                    )
                )
            mats.append(values)
        flows, by_task = stage_contrasts(*mats, order)
        macro = np.zeros((DRAWS, n - 1))
        direct = np.zeros((DRAWS, n, 3))
        for i, task in enumerate(order, 1):
            x, cluster, _ = extract(series, task, bounds)
            path = np.zeros((len(x), 2, n - i + 1))
            for j, b in enumerate(pair):
                for k in range(i, n + 1):
                    if k == i or k == n:
                        scores = x[:, j, 0 if k == i else 1]
                    else:
                        entries = by_key[tag, b, k, i]
                        used.add((tag, b, k, i))
                        require(
                            len(entries) == len(x)
                            and all(
                                int(row["item"]) == z
                                and row["task"] == task
                                and int(row["cluster"]) == cluster[z]
                                and int(row["tokens"]) > 0
                                for z, row in enumerate(entries)
                            ),
                            "Unpaired intermediate evaluation",
                        )
                        scores = np.array([float(row["score"]) for row in entries])
                    require(
                        (scores >= 0).all()
                        and (scores <= 100).all()
                        and abs(scores.mean() - mats[j][k, i]) < 1e-9,
                        "Score changed in trajectory",
                    )
                    path[:, j, k - i] = scores
            direct[:, i - 1] = (
                clustered(
                    (x[:, 1] - x[:, 0])[:, [0, 1, 4]], cluster, n=DRAWS, seed=SEED * 100 + 10 * n + i - 1
                )
                / n
            )
            if i == n:
                continue
            boot = per_stage(path, cluster, n=DRAWS, seed=SEED * 100 + 10 * n + i - 1)
            macro[:, i - 1 :] += boot / n
            for r in by_task:
                if r["position"] == i:
                    r["delta_F_lo"], r["delta_F_hi"] = np.quantile(
                        boot[:, r["stage"] - i - 1], [0.025, 0.975]
                    )
        flows = complete_flows(mats, order, flows, macro, direct)
        blocks.append(macro)
        stages.extend(dict(**ctx, **r) for r in flows)
        contributions.extend(dict(**ctx, **r) for r in by_task)
        (contrast,) = [
            r
            for r in contrasts
            if r["method"] == "fisher"
            and r["tag"] == tag
            and int(r["low"]) == pair[0]
            and int(r["high"]) == pair[1]
        ]
        for index, key in enumerate(("delta_A", "delta_P", "delta_F")):
            require(
                abs(sum(r[key] for r in flows) - float(contrast[key])) < 1e-8
                and np.allclose(
                    np.quantile(direct[:, :, index].sum(axis=1), [0.025, 0.975]),
                    [float(contrast[key + "_lo"]), float(contrast[key + "_hi"])],
                    atol=1e-8,
                    rtol=0,
                ),
                "Path not consistent with primary paired contrasts",
            )
    require(
        used == set(by_key)
        and len(used) == len(more) == 249
        and len(table) == 400
        and len(stages) == 44
        and len(contributions) == 174,
        "Unexpected trajectory coverage",
    )
    stage_family(stages, blocks)
    write_csv(report / "path.csv", table)
    write_csv(report / "stages.csv", stages)
    write_csv(report / "transitions.csv", contributions)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("generate", "audit", "combine", "build"))
    cli.add_argument("--home", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--storage", type=Path)
    cli.add_argument("--tag", choices=TAGS)
    cli.add_argument("--budgets", nargs="+", type=int)
    cli.add_argument("--stages", nargs="+", type=int)
    cli.add_argument("--report", type=Path, default=REPORT)
    opts = cli.parse_args()
    if opts.action == "build":
        build(opts.report)
        return
    require(opts.home is not None, "Specify original evaluation home")
    if opts.action == "combine":
        combine(opts.home, opts.report)
        return
    from experiments.inflora_scaling import evaluate as ev
    from experiments.inflora_scaling.report import decoder

    require(
        opts.source is not None
        and opts.source.resolve() == ev.REPO.resolve()
        and decoder() == digest(ev.code_id()),
        "Native decoder changed",
    )
    require(
        opts.tag in FOCUS and (not opts.budgets or set(opts.budgets) <= set(targets(opts.tag))),
        "Unregistered follow-up",
    )
    opts.storage = opts.storage or opts.home / "remote"
    opts.output = opts.home / "path-native"
    jobs = [Run("fisher", opts.tag, b) for b in (opts.budgets or targets(opts.tag))]
    if opts.action == "generate":
        generate(opts, ev, jobs)
    else:
        require(not opts.stages, "Require all intervening stages for this audit")
        audit(opts, ev, jobs)


if __name__ == "__main__":
    main()
