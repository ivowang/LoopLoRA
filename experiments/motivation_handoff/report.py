"""Compare archived, locally decoded and independently retrained native endpoints."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean

from .archive import DOCS, TAGS, emit_csv, history
from .compare import changes, digest, replay_binding, reply_dir
from .prepare import STUDY
from .training import RUNS, base, compare_repeat, paired, read, require, sha, trajectory
from .verified import assert_checked


def raw(folder, task):
    meta = read(folder / f"{task}.json")
    file = folder / f"{task}.jsonl.gz"
    require(sha(file) == meta["sha256"], f"Compressed output changed for {task}")
    with gzip.open(file, "rt") as f:
        rows = [json.loads(r) for r in f]
    require(meta["source"]["task"] == task and len(rows) == meta["rows"] and
            digest(rows) == meta["rows_sha256"] and
            digest([x["prediction"] for x in rows]) == meta["texts"], f"Changed responses for {task}")
    return meta, rows


def choice_counts(rows):
    counts = {x: sum(item["prediction"] == x for item in rows) for x in "ABCD"}
    return dict(**counts, other=len(rows)-sum(counts.values()))


def choice_diagnostic(work):
    """Post hoc check of the largest 1k Ouro TRACE InfLoRA task gap. No score replacement."""
    tag = "ouro-trace"
    fixed_dir = work / f"recheck/{tag}/inflora/1000"
    samples = []
    for name, new in (("historical", False), ("trained", True)):
        home = base(work, tag, "inflora", new)
        earliest = home.parents[2] / "diagonal" / tag / "1000/eval/000009/replay"
        samples.extend([(name, "immediate", earliest), (name, "final", home / "eval/000064/replay")])
    samples.insert(2, ("fixed", "final", fixed_dir))
    ids = None
    for name, phase, folder in samples:
        meta, rows = raw(folder, "C-STANCE")
        key = digest([r["id"] for r in rows])
        require(len(rows) == 256 and (ids is None or ids == key), "Different diagnostic set")
        ids = key
        yield dict(tag=tag, arm="inflora", budget=1000, task="C-STANCE", run=name, phase=phase,
                   rows=len(rows), **choice_counts(rows), score=100*meta["score"], responses=digest(rows))


def answers(folder, item):
    pair = []
    for kind in ("primary", "replay"):
        meta, rows = raw(folder / kind, item["task"])
        require(meta["source"]["kind"] == kind and meta["source"]["model"] == item["model"]
                and (kind not in item or digest(meta) == item[kind]) and item["rows"] == len(rows)
                and digest([r["id"] for r in rows]) == item["ids"] and item["texts"] == meta["texts"]
                and item["responses"] == meta["rows_sha256"] and item["score"] == 100 * meta["score"],
                f"Unmatched score for {item['task']} {kind}")
        pair.append(rows)
    require(pair[0] == pair[1], "Primary/replay mismatch")
    return pair[0]


def aggregate(tasks):
    tag, arm, n = (tasks[0][k] for k in ("tag", "arm", "budget"))
    require(all((r["tag"], r["arm"], r["budget"]) == (tag, arm, n) for r in tasks) and
            len({r["task"] for r in tasks}) == len(tasks), "Mixed or duplicate task panel")
    out = dict(tag=tag, arm=arm, budget=n, tasks=len(tasks))

    def reduce(field, fn):
        selected = [r[field] for r in tasks if r[field] is not None]
        require(len(selected) in (0, len(tasks)), f"Missing cells in {field}")
        return fn(selected) if selected else None

    for key in ("historical", "fixed", "trained", "historical_i", "trained_i"):
        out[key] = reduce(key, fmean)
    for key, x, y in (("fixed_gap", "fixed", "historical"), ("trained_gap", "trained", "fixed"),
                      ("total_gap", "trained", "historical"), ("immediate_gap", "trained_i", "historical_i")):
        out[key] = out[x] - out[y] if out[x] is not None else None
    out["rows"] = reduce("rows", sum)
    for prefix in ("fixed", "trained"):
        for suffix in ("token", "text", "stop"):
            key = f"{prefix}_{suffix}_rows"
            out[key] = reduce(key, sum)
    return out


def check_last(immediate, final):
    require(final.keys() <= immediate.keys() and all(immediate[k] == v for k, v in final.items()),
            "Last immediate task must be the identical terminal observation")


def serial(work, tag, arm, new):
    source = work / ("reproduction" if new else "reference") / STUDY
    if arm == "inflora":
        record = read(source / f"evidence/{tag}/inflora-1000-{TAGS[tag]:02}.json")
        diag = read(source / f"diagonal/evidence/{tag}/1000.json")
        require(diag["terminal"] == record["model"] and diag["training"] == record["training"]
                and diag["decoder"] == record["decoder"], "Mixed training histories")
        immediate = diag["scores"]
    else:
        data = read(source / "plain/evidence/1000.json")
        record = data["stages"][-1]
        immediate = [stage["scores"][0] for stage in data["stages"][:-1]] + [record["scores"][-1]]
    home = base(work, tag, arm, new)
    run = trajectory(work, tag, arm, new)
    require(record["model"] == run["model"] and record["record"] == run["links"][-1] and
            [x["task"] for x in immediate] == [x["task"] for x in record["scores"]], "Wrong terminal cut")
    check_last(immediate[-1], record["scores"][-1])
    for i, (item, unit) in enumerate(zip(immediate, run["units"], strict=True), 1):
        require(item["step"] == unit[1] and item.get("k", i) == i and
                item.get("record", run["links"][i-1]) == run["links"][i-1], "Wrong immediate cut")
        if i < TAGS[tag]:
            path = home if arm == "plain" else home.parents[2] / "diagonal" / tag / "1000"
            answers(path / "eval" / f"{unit[1]:06}", item)
    return immediate, record


def trained(work, tag, arm):
    root = base(work, tag, arm, True)
    if arm == "mixed":
        record = read(root / "evidence.json")
        immediate = [None] * TAGS[tag]
        _, run = paired(work, tag, arm)
        require(record["step"] == len(run) and record["record"] ==
                trajectory(work, tag, arm, True)["links"][-1], "Mixed record")
    else:
        immediate, record = serial(work, tag, arm, True)
    folder = root / f"eval/{record['step']:06}"
    if arm == "mixed" and tag != "ouro-crg":
        folder = root / f"original/eval/{tag}/mixed/1000"
    out = {}
    for x, i in zip(record["scores"], immediate, strict=True):
        require(x["model"] == record["model"] and x["step"] == record["step"] and
                x["budget"] == 1000 and x["tag"] == tag, "Unpaired endpoint")
        out[x["task"]] = (x, i, answers(folder, x))
    require(len(out) == len(record["scores"]) == TAGS[tag], "Missing fresh task")
    return out


def fixed(work, tag, arm, n):
    folder = work / "recheck" / tag / arm / str(n)
    rec = read(folder / "summary.json")
    assert_checked(folder, rec)
    spec = rec["spec"]
    require((spec["tag"], spec["arm"], spec["budget"]) == (tag, arm, n), "Wrong static checkpoint")
    sig, same = replay_binding(spec, rec["merged"], rec["runtime"])
    require(same is rec["same_projection"] and (same is None) == (arm == "mixed"), "Projection comparison")
    for name, key in (("checkpoint.py", "reader"), ("compare.py", "comparison")):
        require(sha(Path(__file__).with_name(name)) == spec[key], "Changed audit program")
    result = {}
    for t in rec["tasks"]:
        task = t["task"]
        meta, rows = raw(reply_dir(folder, tag, arm, n), task)
        require(meta["source"]["binding"] == sig and meta["source"]["model"] == spec["model"]
                and meta["projection_sha256"] == rec["merged"] and t["local_rows"] == digest(rows)
                and t["rows"] == len(rows) and t["local"] == 100 * meta["score"], "Checkpoint binding")
        result[task] = (t, rows)
    require(len(result) == len(rec["tasks"]) == TAGS[tag], "Missing fixed task")
    if tag == "inkling-trace":
        require(rec["placement"]["rows"] == 1683 and rec["placement"]["batches"] == 41 and
                rec["placement"]["model_sha256"] == spec["model"], "Missing staged vocabulary proof")
    return rec, result


def panel(work, tag, arm, n, archived):
    subset = [x for x in archived if x["tag"] == tag and int(x["budget"]) == n]
    rec, checkpoint = fixed(work, tag, arm, n)
    fresh = trained(work, tag, arm) if n == 1000 else {}
    tasks = [x["task"] for x in subset]
    require(tasks == list(checkpoint) and (n != 1000 or tasks == list(fresh)), "Different task order")
    values = []
    source_key = "mixed" if arm == "mixed" else f"{arm}_final"
    if n == 1000:
        train, _ = paired(work, tag, arm)
        require(rec["spec"]["model"] == train["source_model"] and
                fresh[tasks[0]][0]["model"] == train["local_model"], "Different factor hashes")
    for ref in subset:
        task = ref["task"]
        entry, rows = checkpoint[task]
        historical = float(ref[source_key])
        require(math.isclose(historical, entry["source"], abs_tol=1e-10, rel_tol=0)
                and int(ref["rows"]) == entry["rows"] and ref["metric"] == entry["metric"], "Historical score")
        old_i = now_i = now = diff = None
        if n == 1000:
            score, item, local = fresh[task]
            now = score["score"]
            diff = changes(rows, local)
            if item is not None:
                old_i = float(ref[f"{arm}_immediate"])
                now_i = item["score"]
        v = dict(tag=tag, arm=arm, budget=n, task=task, metric=entry["metric"], rows=entry["rows"],
                 historical=historical, fixed=entry["local"], trained=now, historical_i=old_i, trained_i=now_i)
        for field in ("token", "text", "stop"):
            key = "changed_tokens" if field == "token" else f"changed_{field}"
            v[f"fixed_{field}_rows"] = entry[key]
            v[f"trained_{field}_rows"] = diff[key] if diff else None
        values.append(v)
    overall = aggregate(values)
    overall.update(same_projection=rec["same_projection"], model=rec["spec"]["model"],
                   projection=rec["merged"], decoder=rec["spec"]["decoder"],
                   source_evidence=rec["spec"]["proof"], response_hash=digest(rec["tasks"]))
    return overall, values


def report(work, check):
    archived = history()["tasks"]
    results, tasks, logs = [], [], []
    for tag, arm in RUNS:
        logs.append(paired(work, tag, arm)[0])
        for n in (1000, 256000):
            result, detail = panel(work, tag, arm, n, archived)
            results.append(result)
            tasks.extend(detail)
    repeats = []
    for tag in TAGS:
        run = compare_repeat(trajectory(work, tag, "inflora", True), trajectory(work, tag, "inflora", "repeat"))
        repeats.append(dict(tag=tag, **run))
    require(len(tasks) == 164 and sum(x["rows"] for x in tasks) == 39064 and
            sum(x["trained"] is not None for x in tasks) == 82 and
            sum(x["trained_i"] is not None for x in tasks) == 46, "Missing measurements")
    for name, rows in (("endpoints", results), ("tasks", tasks), ("training", logs), ("repeat", repeats),
                       ("choices", list(choice_diagnostic(work)))):
        emit_csv(DOCS / "replication" / f"{name}.csv", rows, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--work", type=Path, default=Path(os.environ.get("WORK", Path.home() / "looplm-scaling")))
    args = cli.parse_args()
    report(args.work, args.check)
