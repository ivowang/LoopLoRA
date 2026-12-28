"""Offline aggregation. The additive reference always acts on the entire vocabulary."""
import argparse
from collections import defaultdict
import csv
import math
from statistics import fmean

from . import evidence, factorial, generate, measure, third
from .evidence import check


TOP = ("correct", "same", "other", "tie")
SUBSETS = ("all", "both", "both_stable_wrong3")
STATES = ("nn", "on", "no", "oo", "add")
FIELDS = {kind + "_" + name for kind in ("gap", "fixed") for name in STATES}


def validate(obs, controls):
    check(obs["top"] in TOP and all(math.isfinite(obs[k]) for k in FIELDS), "Invalid score")
    check([obs["gap_" + name] for name in STATES[:4]] == list(controls), "Changed factual margin")
    check(all(obs["gap_" + name] <= obs["fixed_" + name] for name in STATES)
          and obs["fixed_nn"] == obs["gap_nn"] < 0 < obs["gap_oo"], "Inconsistent rival")
    fixed = obs["fixed_add"]
    check(abs(fixed - (obs["fixed_on"] + obs["fixed_no"] - obs["fixed_oo"])) <= 1.e-10,
          "Wrong fixed-word contrast")
    gap = obs["gap_add"]
    check({"correct": gap > 0, "same": gap == fixed < 0, "other": gap < 0 and gap < fixed,
           "tie": gap <= 0}[obs["top"]], "Unmatched additive winner")


def counts(rows):
    out = dict(n=len(rows))
    for label in TOP:
        out[label] = sum(x["top"] == label for x in rows)
    out.update(fixed_positive=sum(x["fixed_add"] > 0 for x in rows),
               fixed_tie=sum(x["fixed_add"] == 0 for x in rows),
               fixed_negative=sum(x["fixed_add"] < 0 for x in rows))
    for k in STATES:
        out["mean_fixed_" + k] = fmean(x["fixed_" + k] for x in rows) if rows else None
    out["mean_interaction"] = fmean(x["fixed_nn"] - x["fixed_add"] for x in rows) if rows else None
    return out


def analyze(arm, doc, folder=evidence.RECORDS):
    src = evidence.read(folder / f"{arm}-probe.json")
    sw = evidence.read(folder / f"{arm}-calls.json")
    check(doc["arm"] == arm and doc["driver"] == src["driver"] and doc["source"] == src["files"]["dev"]
          and doc["program"] == evidence.sha(generate.HERE / "addition.py")
          and doc["factorial"] == evidence.sha(generate.HERE / "factorial.py"), "Changed sources")
    with (folder / third.SOURCE).open() as fp:
        states = {(int(r["i"]), int(r["k"]), int(r["q"])): (int(r["pos"]),
                  third.classify(float(r["gap"]), r["tie"] == "1", r["same"] == "1"))
                  for r in csv.DictReader(fp) if r["arm"] == arm}
    panels, _ = evidence.load(arm, "dev", False, folder)
    cases = {(i, k, q): c for i, d in panels.items() for (k, q), c in factorial.cases(d, i).items()}
    check(cases.keys() == states.keys(), "Misaligned third-call analysis")
    pooled = defaultdict(list)
    for r in doc["rows"]:
        check(set(r) == FIELDS | {"i", "k", "q", "pos", "top"}, "Unexpected evidence fields")
        i, k, q = r["i"], r["k"], r["q"]
        check((i, k, q) in cases, "Invalid or duplicated case")
        c = cases.pop((i, k, q))
        pos, label = states[i, k, q]
        check(c["pos"] == r["pos"] == pos, "Different position")
        validate(r, c["checks"])
        subsets = ["all"]
        if r["gap_on"] > 0 and r["gap_no"] > 0:
            subsets.append("both")
            if c["stable"] and label in ("same", "different"):
                subsets.append("both_stable_wrong3")
        for when in ("first", "final"):
            if c[when]:
                for subset in subsets:
                    for task in (0, i):
                        pooled[when, subset, task].append(r)
    check(not cases and [s["i"] for s in doc["steps"]] == list(range(1, 10)), "Incomplete collection")
    for s, ref in zip(doc["steps"], sw["steps"], strict=True):
        check(s["i"] == ref["i"] and s["pairs"] == ref["pairs"] and s["last"] == ref["batches"]*2
              and s["last_rows"] == ref["rows"]*2 and ref["batches"] <= s["full"] <= s["last"]
              and ref["rows"] <= s["full_rows"] <= s["last_rows"], "Wrong timing denominator")
    timing = dict(arm=arm, elapsed=doc["elapsed"], peak=doc["peak"])
    for key in ("pairs", "full", "full_rows", "last", "last_rows"):
        timing[key] = sum(s[key] for s in doc["steps"])
    check(timing["pairs"] == len(doc["rows"]), "Missing measured rows")
    rows = [dict(arm=arm, when=when, subset=subset, i=i or None, **counts(pooled[when, subset, i]))
            for when in ("first", "final") for subset in SUBSETS for i in range(10)]
    return rows, timing


def run(out=measure.REPORT, folder=evidence.RECORDS):
    data, costs = [], []
    for arm in generate.ARMS:
        rows, timing = analyze(arm, evidence.read(folder / f"{arm}-addition.json"), folder)
        data.extend(rows)
        costs.append(timing)
    measure.save(out / "summary" / "addition.csv", data)
    measure.save(out / "summary" / "addition-cost.csv", costs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", choices=generate.ARMS)
    a = cli.parse_args().pack
    if a:
        obs = evidence.read(generate.root() / "addition" / a / "complete.json")
        _, cost = analyze(a, obs)
        evidence.write(evidence.RECORDS / f"{a}-addition.json", obs)
        print(cost)
    else:
        run()
