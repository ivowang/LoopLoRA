"""Validate and publish the complete development-only TRACE selection before formal training."""

import argparse
from pathlib import Path
import shutil

from ..audit import require
from ..common import RATES, log, pilot_dir, read, sha, stage_file, write
from .trace_data import DEPTHS, PILOT_TASKS
from . import trace_items
from .trace_layout import verify
from .trace_pilot import choose
from .trace_records import PILOT, check_peak, score_invariants


def files(root):
    yield Path("trace-inputs.json")
    for d in DEPTHS:
        yield Path(f"checks/d{d}.json")
        for lr in RATES:
            folder = pilot_dir(Path(), d, lr)
            yield folder/"pilot.json"
            completed = len(read(root/folder/"pilot.json")["stages"])
            for i, t in enumerate(PILOT_TASKS[:completed], 1):
                yield stage_file(folder, i)
                yield folder/f"dev-{t}.jsonl.gz"
    yield Path("checks/peak.json")
    yield Path("selection.json")


def freeze(root):
    choose(root, verify=True, data=root)
    lock = read(root/"selection.json")
    check_peak(root, lock["identity"])
    verify()
    for candidate in lock["candidates"]:
        if candidate["stable"]:
            require(len(candidate["cells"]) == 12, "Expected all twelve cells for an eligible rate")
        for point in candidate["cells"]:
            score_invariants(point["task"], point)
    for relative in files(root):
        dest = PILOT/relative
        if dest.exists():
            require(sha(dest) == sha(root/relative), f"Preflight lock differs at {relative}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root/relative, dest)
    choose(PILOT, verify=True)
    trace_items.freeze(root)
    names = (*files(PILOT), Path("trace-layout.json.gz"), Path(trace_items.FILE.name))
    hashes = {str(f): sha(PILOT/f) for f in names}
    index = PILOT/"sha256.json"
    if index.exists():
        require(read(index) == hashes, "Changed published preflight")
    else:
        write(index, hashes)
    log("trace_preflight_published", lr=lock["lr"], cells=sum(len(c["cells"]) for c in lock["candidates"]),
        answers=sum(p["count"] for row in lock["candidates"] for p in row["cells"]),
        artifacts=len(hashes), index=sha(index))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    freeze(cli.parse_args().root)
