"""Verify the complete frozen cohort and join numeric scores without exposing text."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from .catalog import Run, TAGS, read_csv, require, sha
from .measure import write_csv

REPORT = Path(__file__).resolve().parent / "report"


def manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        ref = json.loads(line)
        run = Run(ref["method"], ref["tag"], ref["budget"])
        require(run.slug not in entries, "Duplicate archived trajectory")
        require(
            run.tag in TAGS
            and run.method in ("fisher", "inflora")
            and len(ref["steps"]) == len(ref["hashes"]) == (8 if run.tag.endswith("trace") else 10)
            and ref["steps"] == sorted(set(ref["steps"]))
            and ref["path"] == run.path(ref["steps"][-1]),
            f"Unexpected trajectory {run.slug}",
        )
        entries[run.slug] = ref
    require(entries, "Empty cohort")
    return entries


def verify_identity(ref, row):
    require(all(str(row[key]) == str(ref[key]) for key in ("method", "tag", "budget")), "Wrong trajectory")


def verify_cells(ref, receipts, split):
    n = len(split)
    expected = {(i, i) for i in range(1, n)} | {(n, i) for i in range(1, n + 1)}
    keys = {(int(r["stage"]), int(r["position"])) for r in receipts}
    require(keys == expected and len(receipts) == len(keys), "Missing or duplicate stage evaluations")
    projection = {}
    for r in receipts:
        verify_identity(ref, r)
        k, i = int(r["stage"]), int(r["position"])
        entry = split[i - 1]
        require(
            r["model"] == ref["model"]
            and r["history"] == ref["hashes"][k - 1]
            and r["task"] == entry["task"]
            and int(r["count"]) == int(entry["dev_rows"])
            and r["ids"] == entry["dev_ids_sha256"]
            and projection.setdefault(k, r["projection"]) == r["projection"]
            and float(r["elapsed"]) > 0
            and int(r["peak"]) > 0,
            "Inconsistent stage receipt",
        )


def verify_scores(ref, items, split, clusters, controls):
    benchmark = ref["tag"].split("-")[-1]
    start = 0
    for i, spec in enumerate(split, 1):
        count = int(spec["dev_rows"])
        data = items[start : start + count]
        require(len(data) == count, "Truncated numeric evidence")
        membership = tuple(int(r["cluster"]) for r in data)
        slot = (benchmark, i)
        require(
            len(set(membership)) == int(spec["unique_normalized_dev_prompts"])
            and clusters.setdefault(slot, membership) == membership,
            "Prompt alignment across runs",
        )
        control = tuple((float(r["M"]), float(r["trim_M"])) for r in data)
        key = ref["tag"], ref["budget"], i
        require(controls.setdefault(key, control) == control, "Mixed endpoint changed between methods")
        for j, r in enumerate(data):
            verify_identity(ref, r)
            require(
                r["task"] == spec["task"] and int(r["position"]) == i and int(r["item"]) == j,
                "Missing or reordered answers",
            )
            require(
                all(0 <= float(r[prefix + x]) <= 100 for prefix in ("", "trim_") for x in "APSM")
                and all(int(r["tokens_" + x]) > 0 for x in "AP"),
                "Invalid item",
            )
            if i == len(split):
                require(
                    all(
                        float(r[k + "A"]) == float(r[k + "P"])
                        for k in ("", "trim_", "length_", "tokens_", "valid_")
                    ),
                    "Last stage must be shared",
                )
        start += count
    require(start == len(items), "Unexpected extra answers")


def match_scores(rows, receipts, n):
    from statistics import fmean

    archived = set()
    for receipt in receipts:
        k, i = int(receipt["stage"]), int(receipt["position"])
        key = "P" if k == n else "A"
        value = fmean(float(r[key]) for r in rows if int(r["position"]) == i)
        require(abs(value - float(receipt["score"])) < 1e-9, "Unmatched stage score")
        if receipt["method"] == "inflora" and k == n:
            require(receipt["archived_projection"], "Missing archived projection")
            archived.add(receipt["archived_projection"])
    require(len(archived) <= 1, "Inconsistent archived projections")


def archive(items, report):
    """Freeze all original endpoints before looking at acquisition scores."""
    from statistics import fmean

    entries = manifest(REPORT / "weights.jsonl")
    splits = read_csv(REPORT / "splits.csv")
    out = []
    for slug, ref in entries.items():
        rows = read_csv(items / slug / "archived.csv")
        names = [(r["task"], int(r["dev_rows"])) for r in splits if ref["tag"].endswith(r["benchmark"])]
        require(len(rows) == 2 * len(names), "Incomplete archive pair")
        for row in rows:
            verify_identity(ref, row)
        summary = {k: ref[k] for k in ("method", "tag", "budget")}
        for flag, key in enumerate(("S", "M")):
            part = [r for r in rows if int(r["mixed"]) == flag]
            require([(r["task"], int(r["n"])) for r in part] == names, "Archive split identity")
            summary[key] = fmean(float(r["score"]) for r in part)
        out.append(summary)
    write_csv(report / "archived.csv", out)


def archived_peaks(report):
    scores = {}
    registered = set(manifest(REPORT / "weights.jsonl"))
    for row in read_csv(report / "archived.csv"):
        method, tag, budget = row["method"], row["tag"], int(row["budget"])
        slug = Run(method, tag, budget).slug
        require(slug in registered, "Unknown or duplicate original measurement")
        registered.remove(slug)
        scores.setdefault((method, tag), {})[budget // 1000] = float(row["S"])
    require(not registered, "Missing archived endpoints")
    return {group: max(sorted(series), key=series.get) for group, series in scores.items()}


def combine(items, report, registry=REPORT / "weights.jsonl"):
    splits = read_csv(REPORT / "splits.csv")
    cells, observations = [], []
    clusters, controls = {}, {}
    for slug, ref in manifest(registry).items():
        split = [r for r in splits if ref["tag"].endswith(r["benchmark"])]
        folder = items / slug
        receipts = read_csv(folder / "receipts.csv")
        verify_cells(ref, receipts, split)
        with gzip.open(folder / "observations.csv.gz", "rt", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        verify_scores(ref, rows, split, clusters, controls)
        match_scores(rows, receipts, len(split))
        cells.extend(receipts)
        observations.extend(rows)
    require(
        {r["runner"] for r in cells} == {sha(Path(__file__).with_name("native.py"))}, "Decoder runner changed"
    )
    for key in ("hardware", "torch", "decoder"):
        require(len({r[key] for r in cells}) == 1, f"Inconsistent sessions: {key}")
    write_csv(report / "receipts.csv", cells)
    write_csv(report / "observations.csv.gz", observations)
    return len(cells), len(observations), sum(int(r["count"]) for r in cells)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--items", type=Path, required=True)
    cli.add_argument("--report", type=Path, default=REPORT)
    cli.add_argument("--archive-only", action="store_true")
    args = cli.parse_args()
    if args.archive_only:
        archive(args.items, args.report)
        print(archived_peaks(args.report))
    else:
        print("cells, paired questions, generated answers", combine(args.items, args.report))
