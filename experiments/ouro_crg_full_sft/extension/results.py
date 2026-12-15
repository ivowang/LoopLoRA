"""Reconstruct the four-depth numerical reports from the published item-level archives."""

import argparse
from pathlib import Path
import tempfile

from looplora.scoring import TRACE_EXACT_MATCH_TASKS

from ..analysis import SEEDS, percent
from ..audit import require
from ..common import TASKS, log, sha, write
from ..report import table
from ..verify_pilot import verify as check_crg_pilot
from . import crg_records, trace_records
from .compare import aggregate, analyze_seed, check, common_items
from .trace_data import DEPTHS, EXT, ORDER, TEST_N

REPORT = EXT/"report"
ORDERS = {"crg": TASKS, "trace": ORDER}
CHARTS = ("depth", "decomposition", "history", "changes")


def figure_manifest(suites, folder, *, report=REPORT):
    """Bind a set of panels, including order, to the exact input summaries and rendered files."""
    require(suites and len(suites) == len(set(suites)) and all(s in ORDERS for s in suites),
            "Select each benchmark only once")
    panels = [dict(suite=s, summary_sha256=sha(report/s/"summary.json")) for s in suites]
    files = {f"{name}.{suffix}": sha(folder/f"{name}.{suffix}") for name in CHARTS for suffix in ("pdf", "png")}
    return dict(panels=panels, files=files)


def load_seed(suite, seed, data):
    if suite == "crg":
        return crg_records.replay(seed, data)
    cube, logs, proofs = {}, {}, {}
    for d in DEPTHS:
        cube[d], logs[d], proofs[d] = trace_records.replay(seed, d, data)
        for k, points in cube[d].items():
            diagnostic = proofs[d]["science"][k]
            for task, point in points.items():
                # Strict and planned four-task trimming scores stay unchanged.
                adjusted = (diagnostic["adjusted_correct"]/point["count"] if task == "ScienceQA"
                            else point["trimmed"])
                points[task] = point | dict(whitespace5=adjusted)
    require(all(row["layouts"] == proofs[1]["layouts"] for row in proofs.values()),
            "Unpaired test batches across depths")
    return cube, logs, proofs


def validate_training(suite, seed, logs, order):
    count, epochs, updates, tokens, exposures = ((10, 3, 3000, 865647, 48000) if suite == "crg" else
                                                (8, 5, 2220, 2199155, 35235))
    for d in DEPTHS:
        rows = logs[d]
        require(len(rows) == count and tuple(x["task"] for x in rows) == tuple(order)
                and all(x["seed"] == seed and x["depth"] == d and len(x["epochs"]) == epochs for x in rows)
                and sum(x["updates"] for x in rows) == updates
                and sum(x["tokens"] for x in rows) == tokens
                and sum(x["example_exposures"] for x in rows) == exposures, "Unmatched training totals")
    fields = ("stage", "task", "lr", "train_ids_sha256", "train_examples", "shuffle_seed",
              "schedule_sha256", "tokens", "updates", "padded_tokens", "example_exposures")
    for group in zip(*(logs[d] for d in DEPTHS), strict=True):
        require(len({tuple(r[f] for f in fields) for r in group}) == 1, "Mismatched trajectory pairing")


def matrix_rows(seed, cube, order, diagnostic):
    for d, stages in sorted(cube.items()):
        for k, cells in sorted(stages.items()):
            for i, task in enumerate(order, 1):
                point = cells[task]
                row = dict(seed=seed, depth=d, stage=k, learned=order[k-1] if k else "frozen",
                           task_index=i, task=task, count=point["count"], score_pct=100*point["score"],
                           nll=point["nll"], tokens=point["tokens"], cap=point["cap"],
                           generated_tokens=point["generated_tokens"], ids_sha256=point["ids_sha256"])
                if "trimmed" in point:
                    row.update(trimmed_pct=100*point["trimmed"], whitespace5_pct=100*point["whitespace5"],
                               capped=point["capped"], empty=point["empty"],
                               trailing_newline=point["trailing_newline"], layout_sha256=diagnostic[d]["layouts"][task])
                else:
                    row.update(correct=point["correct"], format_valid=point["format_valid"],
                               capped=point["lengths"], predictions_sha256=point["predictions_sha256"])
                yield row


def training_rows(logs):
    for d in DEPTHS:
        for r in logs[d]:
            fields = ("seed", "depth", "stage", "task", "lr", "train_examples", "example_exposures",
                      "updates", "tokens", "padded_tokens", "clipped_steps", "seconds", "peak_bytes",
                      "train_ids_sha256", "schedule_sha256", "sha256", "master_sha256", "parent_sha256")
            yield {k: r[k] for k in fields} | dict(epochs=len(r["epochs"]), first_loss=r["epochs"][0]["loss"],
                                                   last_loss=r["epochs"][-1]["loss"])


def shared_rows(seed, diagnostic):
    for subset in ("common", "common_new"):
        for task, group in diagnostic[subset]["tasks"].items():
            size = group["count"]
            for d in DEPTHS:
                lost = group["lost"][d]
                yield dict(seed=seed, subset=subset, task=task, depth=d, count=size, lost=lost,
                           retained=size-lost, lost_pct=percent(lost, size))


def ending_format(cube):
    """Pool the four exact-match tasks for inspecting output changes before and after the final task."""
    exact = [t for t in ORDER if t.casefold() in TRACE_EXACT_MATCH_TASKS]
    result = {}
    for d in DEPTHS:
        result[d] = {}
        for k in (len(ORDER)-1, len(ORDER)):
            cells = [cube[d][k][t] for t in exact]
            counts = {field: sum(x[field] for x in cells) for field in ("count", "trailing_newline", "empty")}
            hits = {key: sum(round(x["count"]*x[key]) for x in cells) for key in ("score", "trimmed")}
            require(len(exact) == 4 and counts["count"] == 2902 and
                    0 <= hits["score"] <= hits["trimmed"] <= counts["count"], "Inconsistent format diagnostic")
            result[d][k] = counts | dict(correct=hits["score"], recovered=hits["trimmed"]-hits["score"])
    return result


def append_rows(report, tables):
    for run in report["runs"]:
        start = dict(seed=run["seed"], scoring=run["field"])
        for d, values in run["depths"].items():
            common = start | dict(depth=d)
            tables["metrics"].append(common | values["metrics"])
            for task, row in values["tasks"].items():
                tables["tasks"].append(common | dict(task=task) | row)
            for k, row in values["trajectory"].items():
                tables["trajectory"].append(common | dict(stage=k, learned=report["order"][k-1]) | row)
                for t, drop in values["changes"][k].items():
                    tables["changes"].append(common | dict(stage=k, learned=report["order"][k-1],
                                                          old_task=t, drop=drop,
                                                          contribution=drop/(len(report["order"])-1)))
        for key, row in run["contrasts"].items():
            tables["contrasts"].append(start | dict(pair=key) | row["metrics"])
            for task, effect in row["per_task"].items():
                tables["leave_one_out"].append(start | dict(pair=key, task=task, task_difference=effect,
                                                            omitted_difference=row["leave_one_out"][task]))


def collect(suite, data=None):
    order = ORDERS[suite]
    if suite == "crg":
        check_crg_pilot(data)
    tables = {n: [] for n in ("matrix", "training", "metrics", "tasks", "trajectory", "contrasts",
                              "leave_one_out", "shared_items", "changes")}
    runs, secondary, exploratory, diagnostics, baselines = [], [], [], {}, {}
    if suite == "trace":
        tables["scienceqa"] = []
    for seed in SEEDS:
        cube, logs, diagnostic = load_seed(suite, seed, data)
        validate_training(suite, seed, logs, order)
        tables["training"].extend(training_rows(logs))
        tables["matrix"].extend(matrix_rows(seed, cube, order, diagnostic))
        runs.append(analyze_seed(cube, seed, order, diagnostic=diagnostic if suite == "crg" else None))
        if suite == "trace":
            secondary.append(analyze_seed(cube, seed, order, "trimmed"))
            exploratory.append(analyze_seed(cube, seed, order, "whitespace5"))
            hits = {d: diagnostic[d]["hits"] for d in DEPTHS}
            science = {d: diagnostic[d]["science"] for d in DEPTHS}
            for d in DEPTHS:
                tables["scienceqa"].extend(dict(seed=seed, depth=d, stage=k) | row
                                           for k, row in sorted(science[d].items()))
                start, end = science[d][order.index("ScienceQA")+1], science[d][len(order)]
                shift = percent(start["extra_correct"], start["count"])-percent(end["extra_correct"], end["count"])
                check(exploratory[-1]["depths"][d]["metrics"]["forgetting"] -
                      secondary[-1]["depths"][d]["metrics"]["forgetting"], shift/(len(order)-1),
                      "Exploratory score change must be explained by ScienceQA at acquisition and at the end")
            diagnostics[seed] = dict(ending_format=ending_format(cube), common=common_items(hits, order),
                                     common_new=common_items(hits, order, new_only=True), science=science)
        else:
            diagnostics[seed] = diagnostic
        tables["shared_items"].extend(shared_rows(seed, diagnostics[seed]))
        for d in DEPTHS:
            frozen = ({t: cube[d][0][t]["predictions_sha256"] for t in order} if suite == "crg"
                      else diagnostic[d]["frozen"])
            baselines.setdefault(d, []).append(frozen)
    main = aggregate(runs, order)
    append_rows(main, tables)
    conditions = len(SEEDS)*len(DEPTHS)
    stages = conditions*(len(order)+1)
    counts = dict(trajectories=conditions, evaluations=stages, tasks=len(order),
                  cells=len(tables["matrix"]), generations=sum(r["count"] for r in tables["matrix"]),
                  checkpoints=len(tables["training"]), updates=sum(r["updates"] for r in tables["training"]),
                  tokens=sum(r["tokens"] for r in tables["training"]))
    require(counts["cells"] == stages*len(order) and counts["checkpoints"] == conditions*len(order)
            and counts["generations"] == stages*(TEST_N if suite == "trace" else 4000),
            "Incomplete formal generation or training matrix")
    require(len({r["lr"] for r in tables["training"]}) == 1, "Different learning rates")
    # Hash the gzip payloads including generated text, ID, stop metadata and per-answer teacher loss.
    repeated = {d: all(entry == rows[0] for entry in rows) for d, rows in baselines.items()}
    result = dict(suite=suite, counts=counts, lr=tables["training"][0]["lr"], primary=main,
                  frozen_byte_identical=repeated, frozen_hashes=baselines)
    result["diagnostics"] = diagnostics
    if secondary:
        result["trimmed"] = aggregate(secondary, order)
        append_rows(result["trimmed"], tables)
        result["whitespace5"] = aggregate(exploratory, order)
        append_rows(result["whitespace5"], tables)
    return result, tables


def render(suite, dest, data=None):
    from .tables import narrative
    summary, tables = collect(suite, data)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest/"summary.json", summary)
    for name, rows in tables.items():
        table(dest/(name+".csv"), rows)
    (dest/"summary.md").write_text(narrative(summary), encoding="utf-8")
    names = ["summary.json", "summary.md", *(name+".csv" for name in tables)]
    write(dest/"tables-sha256.json", {n: sha(dest/n) for n in names})
    log("rebuilt_tables", suite=suite, **summary["counts"], frozen=summary["frozen_byte_identical"],
        forgetting=[summary["primary"]["depths"][d]["metrics"]["forgetting"]["mean"] for d in DEPTHS])
    return [*names, "tables-sha256.json"]


def verify(suite, data=None):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for name in render(suite, dest, data):
            require(sha(dest/name) == sha(REPORT/suite/name), f"Published {suite}/{name} changed")
    log("verified_tables", suite=suite, rescore=data is not None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "verify"))
    cli.add_argument("--suite", choices=ORDERS, nargs="+", default=list(ORDERS))
    cli.add_argument("--data", type=Path, help="Parent of crg/ and trace/ for rescoring")
    args = cli.parse_args()
    for suite in args.suite:
        if args.action == "build":
            render(suite, REPORT/suite, args.data)
        else:
            verify(suite, args.data)
