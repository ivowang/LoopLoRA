"""Portable linked figure. Embed scores without any remote assets or scripts."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .figure import COLORS
from .protocol import GRID, HERE, MIX, STEPS, TASKS
from .report import LABELS, read_series


def html(folder):
    data = read_series(folder)
    hits = [[[int(data[m][b][t]*256/100) for b in GRID] for t in TASKS] for m in (MIX, "cl")]
    payload = dict(grid=GRID, labels=LABELS, steps=[STEPS[b] for b in GRID], colors=COLORS, hits=hits,
                   csv=(folder/"scores.csv").read_text(encoding="utf-8"))
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (HERE/"viewer.html").read_text(encoding="utf-8").replace("@@DATA@@", encoded)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(html(args.folder), encoding="utf-8")
