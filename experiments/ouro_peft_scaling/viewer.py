"""Portable linked figure. Embed scores without any remote assets or scripts."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

from .figure import COLORS
from .protocol import GRID, HERE, MIX, STEPS, TASKS, jobs, require
from .report import LABELS, NAMES, read_series


def html(folder):
    data = read_series(folder)
    hits = [[[int(data[m][b][t]*256/100) for b in GRID] for t in TASKS] for m in (MIX, "cl")]
    csv_text = (folder/"scores.csv").read_text(encoding="utf-8")
    points = list(csv.DictReader(csv_text.splitlines()))
    expected = {(a, b) for a, b, _ in jobs()}
    seen = set()
    for item in points:
        b, task = int(item["examples"]), item["task"]
        arm = item["arm"]
        mode = MIX if arm == MIX else "cl"
        correct = int(item["correct"])
        require((arm, b) in expected and int(item["updates"]) == STEPS[b]
                and item["method"] == NAMES[mode] and int(item["count"]) == 256
                and correct*100/256 == float(item["pass1_pct"]) == data[mode][b][task],
                "CSV and figure disagree")
        seen.add((arm, b, task))
    require(len(seen) == len(points) == 2*len(GRID)*len(TASKS), "Missing or duplicated task score")
    payload = dict(grid=GRID, labels=LABELS, steps=[STEPS[b] for b in GRID], colors=COLORS, hits=hits,
                   csv=csv_text)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (HERE/"viewer.html").read_text(encoding="utf-8").replace("@@DATA@@", encoded)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(html(args.folder), encoding="utf-8")
