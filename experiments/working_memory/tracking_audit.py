"""Read back the scalar series from the private project. Does not open a logging session."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
from urllib.parse import urlparse

from .tracking import ROOT, points, read

check_series = import_module("experiments.mixed-lora-seed11.tracking").check_series
Point = import_module("experiments.swanlab_tracking").Point
TAGS = tuple(f"{m}-{b}-{a}" for m in ("ouro", "inkling") for b in ("trace", "crg")
             for a in ("wm", "wm-lora", "wm-inflora"))


def point_list(data, count):
    if len(data) != count:
        raise ValueError("Journal length differs from tracking receipt.")
    events = []
    for key, values in data.items():
        stream, step = key.split("-")
        events.append(Point(stream, int(step), values))
    return events


def verify(api, tag):
    model, bench, arm = tag.split("-", maxsplit=2)
    directory = ROOT / model / bench / arm
    receipt = read(ROOT / "swanlab" / tag / "complete.json")
    url = urlparse(receipt["url"])
    user, project, kind, identifier = url.path.strip("/").split("/")
    if (url.hostname != "swanlab.cn" or receipt["project"] != "loora" or receipt["name"] != tag
            or (project, kind, identifier) != ("loora", "runs", receipt["id"])):
        raise ValueError("Wrong experiment receipt.")
    data, finished = points(directory, read(directory / "config.json"))
    if not finished:
        raise ValueError("Incomplete training or evaluation.")
    online_run = api.run(f"{user.lstrip('@')}/{project}/{identifier}")
    metrics, n = check_series(online_run, point_list(data, receipt["points"]))
    return {"model": model, "benchmark": bench, "arm": arm, "state": online_run.state,
            "metrics": metrics, "scalar_points": n, "url": receipt["url"]}


def main():
    import swanlab
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=TAGS, help="Read one completed run. The default checks all 12.")
    args = parser.parse_args()
    api = swanlab.Api()
    rows = []
    for tag in ((args.run,) if args.run else TAGS):
        row = verify(api, tag)
        print(json.dumps(row), flush=True)
        rows.append(row)
    if not args.run:
        path = Path(__file__).parent / "report/swanlab.csv"
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
