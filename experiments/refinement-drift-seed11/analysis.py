"""Paired old-task statistics. No new parameter selection or generation."""

import argparse
import csv
from itertools import groupby
import math
from pathlib import Path
from statistics import mean

import numpy as np

from looplora import run
from . import measure, worker
from .protocol import (ABLATIONS, BENCHMARKS, DEPTH, HERE, MAIN, ROOT, archive, digest, jobs, read)

FOCUS = "ours-rank8"
HIGHER = "ours-rank32"
SUBSETS = ("all", "first", "rest", "eos")
DRAWS = 2000
GROUPS = tuple((m, b) for m in DEPTH for b in BENCHMARKS)


def keys(model):
    return (["J", "M", "R", "L2", "L3"] + (["L4", "R24", "R3"] if model == "ouro" else [])
            + ["I_old", "I_new"])


def matched(methods):
    """Align valid examples, including rows without an extra EOS or second token."""
    table = np.stack(methods, axis=1)
    valid = np.isfinite(table[:, 0, 0])
    if not np.all(np.isfinite(table) == valid[:, None, None]):
        raise ValueError("Missingness differs between trajectories or metrics.")
    return table[valid]


def clusters(prompts):
    lookup = {}
    return np.asarray([lookup.setdefault(tuple(ids), len(lookup)) for ids in prompts], dtype=np.int64)


def bootstrap(pairs, *, seed=11, draws=DRAWS, group_ids=None):
    """Tasks of [questions, methods, metrics]. First method minus each, tied draws for every column."""
    rng = np.random.default_rng(seed)
    actual, replicates = [], None
    for i, array in enumerate(pairs):
        if not len(array):
            continue
        if not np.isfinite(array).all():
            raise ValueError("Unexpected null in a matched sample.")
        diff = array[:, :1] - array
        actual.append(diff.mean(0))
        labels = np.arange(len(array)) if group_ids is None else group_ids[i]
        if labels.shape != (len(array),):
            raise ValueError("Unaligned prompt clusters.")
        sizes = np.bincount(labels)
        size = len(sizes)
        if not sizes.all():
            raise ValueError("Empty cluster.")
        totals = np.zeros((size, diff.shape[1] * diff.shape[2]))
        np.add.at(totals, labels, diff.reshape(len(array), -1))
        if replicates is None:
            replicates = np.zeros((draws, *diff.shape[1:]))
        for start in range(0, draws, 250):
            length = min(draws - start, 250)
            indices = rng.integers(size, size=(length, size)) + size * np.arange(length)[:, None]
            counts = np.bincount(indices.ravel(), minlength=length * size).reshape(length, size)
            values = counts @ totals
            replicates[start:start + length] += values.reshape(length, *diff.shape[1:]) / (counts @ sizes)[:, None, None]
    if not actual:
        raise ValueError("No jointly valid tasks.")
    lower, upper = np.quantile(replicates / len(actual), [.025, .975], axis=0)
    return np.mean(actual, axis=0), lower, upper


def signs(rows, terminal):
    def smaller(x):
        return x["R"] < 0
    return dict(total=len(rows), lower=sum(smaller(x) for x in rows),
                marginal_nonlower=sum(smaller(x) and x["M"] >= 0 for x in rows),
                terminal_nonlower=sum(smaller(x) and x[terminal] >= 0 for x in rows))


def rank_corr(x, y):
    def ranks(v):
        r = np.empty(len(v), dtype=np.float64)
        for _, group in groupby(sorted(range(len(v)), key=v.__getitem__), key=v.__getitem__):
            ix = list(group)
            r[ix] = sum(val < v[ix[0]] for val in v) + (len(ix) + 1) / 2
        return r
    if min(len(set(x)), len(set(y))) < 2:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def stage_profile(rows, fields, stages):
    """First average tasks at each stage, then average stages, independently for each subset."""
    profile = {}
    for k in range(2, stages + 1):
        active = [x for x in rows if x["k"] == k and x["count"]]
        if active:
            profile[str(k)] = {key: mean(x[key] for x in active) for key in fields}
    overall = {key: mean(item[key] for item in profile.values()) for key in fields} if profile else {}
    return {"stages": profile, "terminal": profile.get(str(stages), {}), "trajectory": overall}


def behavior(order, record):
    """Behavioral columns retain the original benchmark definitions, reported on 0–100."""
    values = record["metrics"]
    original = values["per_task"]
    matrix = record["matrix"]
    for i, task in enumerate(order, 1):
        scores = original[task]
        if (scores["acquired"] != matrix[str(i)][task]["score"]
                or scores["final"] != matrix[str(len(order))][task]["score"]
                or (i != 1 and scores["before"] != matrix[str(i - 1)][task]["score"])):
            raise ValueError("Inconsistent task acquisition score.")
    old = [original[t] for t in order[:-1]]
    result = dict(A=mean(x["final"] for x in original.values()), I=mean(x["acquired"] for x in original.values()),
                  G=mean(x["acquired"] - x["before"] for x in original.values()),
                  BWT=mean(x["final"] - x["acquired"] for x in old),
                  I_old_tasks=mean(x["acquired"] for x in old),
                  G_old_tasks=mean(x["acquired"] - x["before"] for x in old))
    for short, name in zip(("A", "I", "G", "BWT"), ("average", "immediate", "acquisition", "bwt"), strict=True):
        if not math.isclose(result[short], values[name], abs_tol=1e-10):
            raise ValueError(f"Reconstructed {short} differs from published metrics.")
    return {name: 100 * value for name, value in result.items()}


def validate_arrays(arrays, model, task_meta):
    fields = keys(model)
    depths = list(range(2, DEPTH[model] + 1))
    total = task_meta["count"]
    counts = {"all": total, "first": total, "rest": task_meta["with_rest"], "eos": task_meta["eos"]}
    result = {}
    for sub, n in counts.items():
        data = {field: arrays[f"{sub}_{field}"] for field in fields}
        mask = np.isfinite(data["R"])
        if (mask.shape != (total,) or int(mask.sum()) != n or
                not all(np.array_equal(np.isnan(v), ~mask) and np.isfinite(v[mask]).all() for v in data.values())):
            raise ValueError("Invalid averaging mask or nonfinite measurement.")
        result[sub] = {"count": n}
        if n:
            values = {k: v[mask] for k, v in data.items()}
            measure.validate(values)
            average = np.mean([values[f"L{d}"] for d in depths], 0)
            if (not np.allclose(average, values["J"], rtol=0, atol=1e-10)
                    or max(values["I_old"].max(), values["I_new"].max()) > math.log(len(depths)) + 1e-10):
                raise ValueError("Joint KL or mutual information outside its bounds.")
            result[sub].update({k: float(v.mean()) for k, v in values.items()})
    return result


def read_trajectory(path, inputs, arm, *, record=None):
    """Validate row hashes, paired subsets, information bounds, historical anchors and all task pairs."""
    model, bench = inputs["model"], inputs["bench"]
    order = inputs["order"]
    k_max = len(order)
    archived = archive(model, bench, arm)[1] if record is None else record
    behavior_scores = behavior(order, archived)
    complete = read(path / "complete.json")
    meta = complete["metadata"]
    if (meta["inputs"] != digest(inputs) or meta["arm"] != arm or meta["model"] != model or meta["bench"] != bench
            or meta["depths"] != list(range(2, DEPTH[model] + 1))
            or inputs["runs"][arm]["archive_sha256"] != digest(archived)
            or len(complete["cells"]) != k_max * (k_max - 1) // 2):
        raise ValueError(f"Incorrect trajectory completion record at {path}.")
    result, endpoints, details = [], {}, []
    switched = []
    scores = archived["matrix"]
    for i, task in enumerate(order[:-1], 1):
        task_input = inputs["tasks"][task]
        anchor = None
        initial = None
        for k in range(i + 1, k_max + 1):
            key = dict(job=digest(meta), i=i, k=k, task=task)
            cell = worker.load_cell(path, key)
            if (not cell or digest(cell) != complete["cells"][f"{i}-{k}"]
                    or cell["positions"] != task_input["positions"] + task_input["eos"]):
                raise ValueError("Incomplete or changed stage pair.")
            if anchor is None:
                anchor = cell["anchor_sha256"]
            if (anchor != cell["anchor_sha256"] or cell["checks"]["minimum"] < -1e-10
                    or cell["checks"]["joint"] > 1e-10 or (model == "ouro" and cell["checks"]["groups"] > 1e-10)):
                raise ValueError("Changed anchor or invalid per-token chain rule.")
            with np.load(worker.cell_base(path, key).with_suffix(".npz"), allow_pickle=False) as data:
                arrays = {f: data[f] for f in data.files}
            stats = validate_arrays(arrays, model, task_input)
            if initial is None:
                initial = arrays["all_I_old"]
            if not np.allclose(arrays["all_I_old"], initial, rtol=0, atol=1e-10):
                raise ValueError("Old depth information must be constant across comparisons.")
            if arm == "hide-prompt":
                changed = arrays["switched"]
                if changed.dtype != bool or changed.shape != (task_input["count"],):
                    raise ValueError("Invalid route flags.")
                stats["route_changes"] = int(changed.sum())
                if k == k_max:
                    switched.append({"task": task, "count": len(changed), "switch": int(changed.sum()),
                                     "stable_R": float(arrays["all_R"][~changed].mean()) if (~changed).any() else None,
                                     "switch_R": float(arrays["all_R"][changed].mean()) if changed.any() else None})
            if stats != cell["stats"]:
                raise ValueError("Saved aggregate does not match on-disk values.")
            for sub in SUBSETS:
                old = scores[str(i)][task]["score"]
                later = scores[str(k)][task]["score"]
                scores_full = dict(acquired=100 * old, score=100 * later, forgetting=100 * (old - later))
                result.append(dict(model=model, bench=bench, arm=arm, task=task, i=i, k=k,
                                   subset=sub, **(scores_full if sub == "all" else {}), **stats[sub]))
            if k == k_max:
                endpoints[task] = arrays
            details.append({k: v for k, v in cell.items() if k not in {"stats", "identity"}} | {"i": i, "k": k})
    profile = {sub: stage_profile([r for r in result if r["subset"] == sub], keys(model), k_max) for sub in SUBSETS}
    summary = dict(scores=behavior_scores, profile=profile)
    if switched:
        summary["routes"] = switched
    return result, endpoints, summary, {"metadata": meta, "pairs": details, "runtime": read(path / "runtime.json")}


def paired(model, order, endpoints, group_ids=None, *, reference=FOCUS):
    """Endpoint confidence intervals on the fixed task list, with tasks weighted equally."""
    arms = [reference] + [arm for arm in endpoints if arm != reference]
    fields = keys(model)
    comparisons = {}
    for sub in SUBSETS:
        samples = []
        for task in order[:-1]:
            values = [np.column_stack([endpoints[arm][task][f"{sub}_{key}"] for key in fields]) for arm in arms]
            samples.append(matched(values))
        actual, low, high = bootstrap(samples)
        if sub == "all" and group_ids is not None:
            _, cluster_low, cluster_high = bootstrap(samples, group_ids=group_ids)
        contrasts = {}
        for j, arm in enumerate(arms[1:], 1):
            task_diffs = [dict(zip(fields, (t[:, 0] - t[:, j]).mean(0).tolist(), strict=True))
                          for t in samples if len(t)]
            summary = {field: {"delta": float(actual[j, t]), "lower": float(low[j, t]), "upper": float(high[j, t])}
                       for t, field in enumerate(fields)}
            if sub == "all" and group_ids is not None:
                for t, field in enumerate(fields):
                    summary[field].update(prompt_lower=float(cluster_low[j, t]), prompt_upper=float(cluster_high[j, t]))
            summary["counts"] = signs(task_diffs, f"L{DEPTH[model]}")
            contrasts[arm] = summary
        comparisons[sub] = contrasts
    return comparisons


def comparisons(model, order, endpoints, group_ids):
    """Retain the original r8 contrasts. Use the same paired draws for r32 vs the six baselines."""
    if not set(MAIN).issubset(endpoints):
        raise ValueError("Need both ranks and all six sequential baselines.")
    secondary = {a: endpoints[a] for a in MAIN if a != FOCUS}
    return (paired(model, order, endpoints, group_ids),
            paired(model, order, secondary, group_ids, reference=HIGHER))


def associations(rows, model, order):
    """Descriptive ranks within a fixed task over the eight main methods, and within each method."""
    data = [r for r in rows if r["k"] == len(order) and r["subset"] == "all"]
    fields = ["M", "R", "J", f"L{DEPTH[model]}"]

    def correlate(cells):
        # Subtraction of two stored proportions can turn an exact count tie into a 1e-14 point gap.
        losses = [round(x["forgetting"], 10) for x in cells]
        return {key: rank_corr([x[key] for x in cells], losses) for key in fields}

    tasks = {task: correlate([r for r in data if r["task"] == task and r["arm"] in MAIN]) for task in order[:-1]}
    methods = {arm: correlate([r for r in data if r["arm"] == arm]) for arm in sorted({r["arm"] for r in data})}
    return {"tasks": tasks, "methods": methods}


def group(root, model, bench):
    path = root / f"{model}-{bench}"
    inputs, proof = read(path / "inputs.json"), read(path / "preflight.json")
    order = inputs["order"]
    arms = [a for m, b, a in jobs() if (m, b) == (model, bench)]
    if (proof["inputs"] != digest(inputs) or set(proof["results"]) != set(arms)
            or any(not proof["results"][a]["exact_native"] or not proof["results"][a]["exact_repeat"]
                   for a in ("hide-prompt", "coda-prompt", FOCUS))):
        raise ValueError("Invalid preflight record.")
    rows, endpoints, summaries, records = [], {}, {}, {}
    for arm in arms:
        cells, sample, summary, logs = read_trajectory(path / arm, inputs, arm)
        if logs["metadata"]["code"] != proof["code"]:
            raise ValueError("Source differs between preflight and run.")
        if model == "inkling" and (logs["runtime"]["relative_bias"]["calls"]["fallback"]
                                   or logs["runtime"]["weights"]["checked"] != 693):
            raise ValueError("Unverified single-card Inkling runtime.")
        rows.extend(cells)
        endpoints[arm] = sample
        summaries[arm] = summary
        records[arm] = logs
    if model == "ouro":
        first = [records[a]["pairs"][0]["anchor_sha256"] for a in (FOCUS, *ABLATIONS)]
        if len(set(first)) != 1:
            raise ValueError("Matched first-stage hidden states differ for the rank-8 ablations.")
    study = worker.Study.load(model, bench, root)
    group_ids = [clusters(study.candidates[task]["token_ids"]) for task in order[:-1]]
    contrasts, higher = comparisons(model, order, endpoints, group_ids)
    for ref, blocks in ((FOCUS, contrasts), (HIGHER, higher)):
        for sub, estimates in blocks.items():
            for arm, result in estimates.items():
                for field in keys(model):
                    delta = (summaries[ref]["profile"][sub]["terminal"][field]
                             - summaries[arm]["profile"][sub]["terminal"][field])
                    if not math.isclose(delta, result[field]["delta"], abs_tol=1e-12):
                        raise ValueError("Matched question delta does not agree with stage-level means.")
    summary = {"model": model, "bench": bench, "order": order, "arms": summaries, "paired": contrasts,
               "paired_rank32": higher,
               "association": associations(rows, model, order), "coverage": inputs["tasks"],
               "unique_prompts": {task: len(np.unique(ids)) for task, ids in zip(order[:-1], group_ids, strict=True)}}
    return rows, summary, {"preflight": proof, "inputs": inputs, "runs": records}


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish(root, output, groups=GROUPS):
    all_cells, summary, intervals, audit = [], {}, [], {}
    logs = output.parent / "logs"
    output.mkdir(exist_ok=True, parents=True)
    logs.mkdir(exist_ok=True, parents=True)
    for model, bench in groups:
        key = f"{model}-{bench}"
        rows, report, records = group(root, model, bench)
        all_cells.extend(rows)
        summary[key] = report
        for ref, block in ((FOCUS, "paired"), (HIGHER, "paired_rank32")):
            for sub, estimates in report[block].items():
                for arm, entry in estimates.items():
                    for field in keys(model):
                        intervals.append({"model": model, "bench": bench, "subset": sub,
                                          "reference": ref, "subtract": arm, "metric": field, **entry[field]})
        runs = records["runs"]
        checks = [r for arm in runs.values() for r in arm["pairs"]]
        audit[key] = dict(trajectories=len(runs), checkpoints=len(runs) * len(report["order"]),
                          cells=len(checks), question_pairs=sum(x["count"] for x in rows if x["subset"] == "all"),
                          eos=sum(x["count"] for x in rows if x["subset"] == "eos"),
                          all_positions=sum(x["positions"] for x in checks),
                          wall_seconds_by_cell=sum(x["seconds"] for x in checks),
                          max_error=max(x["checks"]["joint"] for x in checks),
                          max_group_error=max(x["checks"].get("groups", 0.) for x in checks),
                          minimum=min(x["checks"]["minimum"] for x in checks))
        run.write_json(logs / f"{key}.json", records)
        print(f"{key} {audit[key]}", flush=True)
    write_csv(output / "cells.csv", all_cells)
    write_csv(output / "intervals.csv", intervals)
    run.write_json(output / "summary.json", {"groups": summary, "audit": audit, "draws": DRAWS, "seed": 11})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "report")
    parser.add_argument("--only", choices=[f"{m}-{b}" for m, b in GROUPS])
    args = parser.parse_args()
    if args.only is not None and args.output.resolve() == (HERE / "report").resolve():
        parser.error("Select a different output for a partial report.")
    selected = GROUPS if not args.only else [tuple(args.only.split("-"))]
    publish(args.root, args.output, selected)
