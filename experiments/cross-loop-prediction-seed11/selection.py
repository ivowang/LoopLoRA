"""Portable, standard-library replay of the complete old-only fold calibration paths."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
DISK = Path("/data0/ziyi/looplora") / ROOT.name
TARGET = 0.01
COARSE = [0.0, 1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 1.0, 2.0]
FINE = [0.0, *[2.0**j for j in (-32, -28, -24, -20, -18, -16, -14, -12, -10, -8, -6)], *COARSE[1:]]


def replay(grid, curve, trials):
    """Return selected point and any strictly closer excluded grid point."""
    if (
        not grid
        or len(grid) != len(curve)
        or grid[0] != 0
        or curve[0] != 0
        or sorted(set(grid)) != grid
        or any(not isfinite(v) or v < 0 for v in [*grid, *curve, *[v for t in trials for v in t]])
    ):
        raise ValueError("Invalid dose grid or costs.")
    if max(curve) < TARGET:
        if trials:
            raise ValueError("A trial requires an upward crossing.")
        return None, None, None
    j = next(i for i, x in enumerate(curve) if x >= TARGET)
    a, b = grid[j - 1 : j + 1]
    lo, hi = curve[j - 1 : j + 1]
    x = a + (TARGET - lo) / (hi - lo) * (b - a)
    it = iter(trials)
    for _ in range(5):
        trial = next(it, None)
        if trial is None or trial[0] != x:
            raise ValueError("Incorrect trial count or bisection point.")
        if abs(trial[1] - TARGET) <= 0.025 * TARGET:
            break
        if trial[1] > TARGET:
            b = x
        else:
            a = x
        x = (a + b) / 2
    if next(it, None) is not None:
        raise ValueError("Continued after the stopping rule.")

    def error(row):
        return abs(row[1] - TARGET)

    best = min([*trials, (grid[j - 1], lo), (grid[j], hi)], key=error)
    any_grid = min(zip(grid, curve, strict=True), key=error)
    return best[0], best[1], any_grid if error(any_grid) < error(best) else None


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return row["group"], int(row["i"]), row["arm"]


def archive_rows(base, extra):
    index = {key(r): r for r in csv_rows(base / ("measurements.csv" if extra else "timing.csv"))}
    for name in sorted({key(r) for r in csv_rows(base / "folds.csv")}):
        group, i, arm = name
        directory = DISK / ("resolution" if extra else "measurements") / group / f"{i:02d}"
        file = directory / f"tf-{arm}.json"
        raw = file.read_bytes()
        if sha256(raw).hexdigest() != index[name]["receipt" if extra else "sha256"]:
            raise ValueError("Different source curve.")
        record = json.loads(raw)
        if (
            record["name"] != arm
            or record["grid"] != (FINE if extra else COARSE)
            or len(record["matches"]) != 4
        ):
            raise ValueError("Incorrect grid, fold count or arm.")
        for m in record["matches"]:
            yield dict(group=group, i=i, arm=arm, fold=m["fold"], curve=m["curve"], trials=m["trials"])


def pack(base, extra):
    with (
        (base / "selection.jsonl.gz").open("wb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z,
    ):
        for row in archive_rows(base, extra):
            z.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


def check(base, extra):
    folds = csv_rows(base / "folds.csv")
    pending = {(*key(r), int(r["fold"])): r for r in folds}
    if len(pending) != len(folds) or len(folds) != (96 if extra else 768):
        raise ValueError("Incorrect calibration universe.")
    ntrials = zeros = absent = 0
    outside = []
    with gzip.open(base / "selection.jsonl.gz", "rt") as f:
        for line in f:
            item = json.loads(line)
            slot = (*key(item), int(item["fold"]))
            expected = pending.pop(slot)
            grid = FINE if extra and int(expected["trigger"]) else COARSE
            curve = item["curve"]
            alpha, value, closer = replay(grid, curve, item["trials"])
            measured = [float(expected[k]) if expected[k] else None for k in ["alpha", "calibrated"]]
            if (
                [alpha, value] != measured
                or int(expected["trials"]) != len(item["trials"])
                or bool(int(expected["nonmonotone"])) != any(a > b for a, b in zip(curve, curve[1:]))
            ):
                raise ValueError(f"Different outcome on {slot}.")
            ntrials += len(item["trials"])
            zeros += alpha == 0
            absent += alpha is None
            if closer is not None:
                outside.append((slot, alpha, value, closer))
    if pending:
        raise ValueError("Missing calibration paths.")
    print(
        "Folds",
        len(folds),
        "trials",
        ntrials,
        "zero",
        zeros,
        "unreachable",
        absent,
        "closer beyond first bracket",
        len(outside),
    )
    for slot, a, y, excluded in outside:
        print(slot, "selected", a, y, "excluded", *excluded)
    return outside


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pack", action="store_true")
    cli.add_argument("--supplement", action="store_true")
    args = cli.parse_args()
    base = REPORT / "resolution" if args.supplement else REPORT
    if args.pack:
        pack(base, args.supplement)
    check(base, args.supplement)
