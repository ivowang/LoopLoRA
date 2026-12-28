"""Reconstruct from scratch and independently cross-check the stage and item arithmetic."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from experiments.long_training_retention.catalog import read_csv, require, sha
from . import bridge, policy as p, records as rec, report, rank_report

KEYS = ("summary", "paired", "depths", "stages", "gaps", "events", "strata", "cells", "endpoints", "prefixes", "boundary", "switches", "formats", "terminal", "support")


def check(row, **expected):
    for key, value in expected.items():
        require(math.isclose(float(row[key]), value, abs_tol=1e-8, rel_tol=0),
                f"Disagreement in {key} at {row.get('label', '')} {row.get('k', '')}")


def check_boundary(row, base):
    """Dual check: lowest supporting line of the five reference points at this A."""
    def xy(s):
        return tuple(Fraction(str(base[s][m])) for m in ("A", "R"))
    points = {s: xy(s) for s in ("OOOO", "U25", "U50", "U75", "NNNN")}
    a, r = xy(row["label"])
    check(row, A=a, R=r)
    dominant = {s for s,(x,y) in points.items() if x >= a and y >= r and (x,y) != (a,r)}
    require(set(row["dominated_by"].split()) == dominant, "Wrong non-dominated set")
    coords = list(points.values())
    if not min(coords)[0] <= a <= max(coords)[0]:
        require(all(row[k] in (None,"") for k in ("left","right","right_probability","height","excess")),
                "Extrapolated static reference")
        return
    slopes = {(y-v)/(x-u) for x,y in coords for u,v in coords if x != u} | {Fraction(0)}
    optimum = min(max(y + m*(a-x) for x,y in coords) for m in slopes)
    check(row, height=optimum, excess=r-optimum)
    x, y = points[row["left"]], points[row["right"]]
    w = float(row["right_probability"])
    require(0 <= w <= 1, "Extrapolated static weight")
    check(row, A=(1-w)*x[0]+w*y[0], height=(1-w)*x[1]+w*y[1])


def audit(data, lookup):
    def cell(label, k, i):
        return lookup[k, label if k > 1 else "NNNN"]["cells"][i-1]["pass"]
    def percentage(label, k, i):
        return sum(cell(label, k, i)) * 100/256
    for row in data["cells"]:
        check(row, correct=sum(cell(row["label"], int(row["k"]), int(row["i"]))))
    require(len(data["stages"]) == 171 and len(data["cells"]) == 1720 and len(data["events"]) == 1026,
            "Wrong panel coverage")
    stages = {(r["label"], int(r["k"])): r for r in data["stages"]}
    trios = {(r["label"], int(r["k"]), int(r["i"])): r for r in data["events"]}
    base = {r["label"]: r for r in data["summary"]}
    bins = {(r["label"], r["scope"]): r for r in data["strata"]}
    for label in p.POLICIES:
        new, retention, prior, older = [], [], [], []
        tasks = {name: Counter() for name in ("new","old","earlier","previous","terminal")}
        for k in range(2, 11):
            seen = [percentage(label, k, i) for i in range(1,k+1)]
            new.append(seen[-1])
            retention.append(fmean(seen[:-1]))
            prior.append(seen[-2])
            if k > 2:
                older.append(fmean(seen[:-2]))
            check(stages[label,k], A=seen[-1], R=fmean(seen[:-1]), previous=seen[-2], seen=fmean(seen))
            for i in range(1,k+1):
                items = zip(cell("OOOO", k, i), cell("NNNN", k, i), cell(label, k, i),
                            cell("NNNN", i, i), strict=True)
                u = Counter()
                for o, n, x, e in items:
                    u[f"n{o}{n}{x}"] += 1
                    u["total"] += 1
                    u["net"] += x-n
                    u["lost_recent"] += bool(e and o and not n)
                    u["lost_past"] += bool(e and not o and not n)
                    u["recovered_recent"] += bool(e and o and not n and x)
                    u["recovered_past"] += bool(e and not o and not n and x)
                    u["exit_intact"] += e*n
                    u["exit_broken"] += bool(e and n and not x)
                for j in range(8):
                    u[f"n{j:03b}"] += 0
                check(trios[label,k,i], **u)
                if i == k:
                    tasks["new"].update(u)
                else:
                    tasks["old"].update(u)
                    tasks["previous" if i+1 == k else "earlier"].update(u)
                    if k == 10:
                        tasks["terminal"].update(u)
        for scope, v in tasks.items():
            check(bins[label,scope], **v)
        check(base[label], A=fmean(new), R=fmean(retention), previous=fmean(prior), earlier=fmean(older),
              immediate=fmean([percentage(label,1,1)] + new), final=fmean(seen), final_old=retention[-1])
    for r in data["paired"]:
        for key in ("A","R","final","final_old","previous","earlier"):
            check(r, **{key: float(base[r["label"]][key])-float(base[r["against"]][key])})
            require(float(r[key+"_lo"]) <= float(r[key+"_hi"]), "Invalid paired interval")
    for row in data["depths"]:
        for key in ("A","R","previous","earlier","final","final_old"):
            def average(char):
                return fmean(float(base[s][key]) for s in p.BINARY if s[int(row["depth"])-1] == char)
            check(row, **{key: average("N") - average("O")})
    n = sum(sum(cell(p.CURRENT,10,i)) for i in range(1,11))
    for r in data["terminal"]:
        old = bins[r["label"], "terminal"]
        check(r, old_won=int(old["n101"])+int(old["n001"]), old_lost=int(old["n010"])+int(old["n110"]),
              old_net=int(old["net"]), exit_won=int(old["recovered_recent"])+int(old["recovered_past"]),
              exit_lost=int(old["exit_broken"]), total=n+int(r["old_net"])+int(r["new_net"]))
    for r in data["formats"]:
        code = "n010" if r["scope"] == "new" else "n101"
        check(r, n=int(bins[r["label"],r["scope"]][code]),
              valid_not_capped=int(r["n"])-int(r["invalid"])-int(r["cap"])+int(r["invalid_cap"]))
    for r in data["switches"]:
        require(sum(int(r[v]) for v in ("one","two","three","four")) == int(r["n"]),
                "Switch counts do not close")
        if not int(r["i"]):
            for bit in range(4):
                label = "N"*bit+"O"+"N"*(3-bit)
                row = bins[label,r["subset"]]
                check(r, **{f"d{bit+1}":int(row["n010" if r["subset"] == "new" else "n101"])})
    for r in data["boundary"]:
        check_boundary(r, base)
    for r in data["gaps"]:
        lag = int(r["gap"])
        def gap(label):
            return fmean(percentage(label, k, k-lag) for k in range(lag+1,11))
        current = gap(r["label"])
        check(r, score=current, delta=current-gap("NNNN"))
    for r in data["support"]:
        i, previous = int(r["i"]), int(r["previous"])
        lost = {(j,q) for j in range(1,10) if not i or i == j for q in range(256)
                if cell("NNNN",j,j)[q] and not cell("NNNN",10,j)[q] and cell("NNNN",9,j)[q] == previous}
        def touch(labels):
            return {(j,q) for j,q in lost if any(cell(label,10,j)[q] for label in labels)}
        hard = touch([s for s in p.POLICIES if "O" in s and "N" in s])
        uniform = touch(["U25","U50","U75"])
        check(r, losses=len(lost), hard=len(hard), uniform=len(uniform),
              either=len(hard|uniform), neither=len(lost-hard-uniform))


def proof(root=report.OUT):
    data = {k: read_csv(root / f"{k}.csv") for k in KEYS}
    _, table, prefix = rec.load()
    audit(data, table)
    require([{k: "" if v is None else str(v) for k, v in r.items()} for r in bridge.summarize(prefix, table)]
            == data["prefixes"], "Wrong first-deviation comparison")
    counts = {k: len(x) for k, x in data.items()}
    require(counts == dict(summary=19, paired=35, depths=4, stages=171, gaps=171, events=1026, strata=95,
                           cells=1720, endpoints=280, prefixes=19, boundary=14, switches=14, formats=38, terminal=19,
                           support=20), "Wrong table lengths")
    figures = ["tradeoff","transitions","positions","answers","prefix","marginal","coverage"]
    assets = {f"figures/{k}.{ext}" for k in figures for ext in ("png","pdf")}
    require({str(x.relative_to(root)) for x in (root/"figures").iterdir() if x.is_file()} == assets,
            "Missing or additional figures")
    lookup = [r for r in data["endpoints"] if r["compared"] == "archive"]
    require(len(lookup) == 190, "Wrong endpoint panel")
    with TemporaryDirectory() as scratch:
        fresh = Path(scratch)
        report.run(fresh)
        def files_at(path):
            return {str(f.relative_to(path)): sha(f) for f in path.rglob("*") if f.is_file()
                    and f.suffix in (".md",".csv")}
        require(files_at(fresh) == files_at(root), "Rebuilt report differs")
    paths = [str(x.relative_to(p.HERE)) for x in root.rglob("*") if x.is_file() and x.name != "verified.json"]
    for path in (rec.FILE, rank_report.FILE, p.HERE/"records"/"singular.csv"):
        paths.append(str(path.relative_to(p.HERE)))
    supplementary = read_csv(root/"rank"/"cells.csv")
    require(len(supplementary) == 90 and sum(int(r["changes"]) for r in supplementary) ==
            int(read_csv(root/"rank"/"paired.csv")[0]["all_flips"]), "Inconsistent rank sensitivity")
    earlier = p.HERE.parent/"loop_continuation"/"records"
    original_anchors = {name: sha(earlier/(p.ARM+"-"+name)) for name in
                        ("probe.json","dev-probe.npz","calls.json","calls.npz")}
    return dict(algorithm=p.ARM, reference=p.ORIGINAL, seed=101, n_answers=440320, n_bootstrap=10000,
                qv_matched=len(table), tables=counts, endpoint_cells=len(lookup), earlier=original_anchors,
                rank8_cells=len(supplementary), rank8_answers=256*len(supplementary),
                same_rows=sum(int(x["same_rows"]) for x in lookup),
                changed_answers=sum(int(x["flips"]) for x in lookup),
                sha256={name: sha(p.HERE / name) for name in sorted(paths)})


def run(seal=False):
    result = proof()
    path = report.OUT / "verified.json"
    if seal:
        path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    require(json.loads(path.read_bytes()) == result, "Unsealed report")
    print({k: v for k, v in result.items() if k != "sha256"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    run(**vars(parser.parse_args()))
