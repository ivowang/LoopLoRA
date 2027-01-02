"""Upload only scalar series for a verified logical trajectory to private project loora."""

import argparse
from experiments.posttraining.common import digest
from experiments.posttraining.tracking import read, series, publish
from .design import Run, path, out


def metrics(run, rows):
    if len(rows) != run.steps:
        raise ValueError("Incomplete series")
    stream = series(rows)
    for i, v in enumerate(stream.values(), 1):
        v["schedule/shared"] = int(i <= run.shared)
    return stream


def scope(replica):
    if (out().name == "technical-repeat") != replica:
        raise ValueError("Tracking scope does not match output root")
    return "ouro-order-repeat" if replica else "ouro-order-scale"


def send(run, verify, replica=False):
    prefix = scope(replica)
    folder = run.folder
    if any((folder / "replay-variance").glob("*.json")):
        raise ValueError("Reward replay mismatch")
    cfg = read(folder / "config.json")
    proof = read(folder / "audit.json")
    end = read(folder / "complete.json")
    rows = [read(path(run, s)) for s in range(1, run.steps + 1)]
    if not (
        digest(rows) == proof["trajectory"] == end["steps"]
        and cfg == end["signature"]
        and proof["signature"] == digest(cfg)
        and cfg["arm"] == run.key == proof["arm"]
    ):
        raise ValueError("Unverified trajectory")
    publish(
        run.key,
        verify,
        metrics(run, rows),
        f"{prefix}-{run.key}",
        cfg,
        out() / "swanlab" / run.key,
        prefix + "-" + run.objective,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Run.parse)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--replica", action="store_true")
    args = p.parse_args()
    for run in args.runs:
        send(run, args.verify, args.replica)
