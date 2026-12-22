"""Rebuild the released numeric tables in a temporary folder without checkpoints or a GPU."""

import csv
import gzip
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import analysis, diagnostics, tables, trajectory
from .catalog import read_csv, require
from .combine import REPORT
from .inflora_archive import BUDGETS, compare
from .measure import write_csv


def check_csv(expected, rebuilt):
    left, right = read_csv(expected), read_csv(rebuilt)
    require(left and len(left) == len(right), f"{expected.name}: row count")
    for line, (a, b) in enumerate(zip(left, right, strict=True), 2):
        require(list(a) == list(b) and None not in a, f"{expected.name}: header or extra column")
        for key, x in a.items():
            y = b[key]
            where = f"{expected.name}:{line}: {key}"
            require(x is not None and y is not None, f"{where}: missing column")
            if x == y:
                continue
            try:
                matches = math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-8)
            except ValueError:
                matches = False
            require(matches, f"{where}: {x} differs from {y}")
    print(f"checked {expected.name} ({len(left)} rows)")


def check_archive(folder, out):
    records = {}
    with gzip.open(folder / "observations.csv.gz", "rt", encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            values, labels = records.setdefault((int(row["budget"]), row["task"]), ([], []))
            require(int(row["item"]) == len(values), "Changed item order in the original-machine archive")
            values.append([float(row[k]) for k in "APM"])
            labels.append(int(row["cluster"]))
    require(set(records) == {(b, t) for b in BUDGETS for t in analysis.CRG}, "Archive grid")
    require(all(len(values) == 256 for values, _ in records.values()), "Archive task size")
    panel = {key: (np.asarray(v), labels) for key, (v, labels) in records.items()}
    budgets, changes = compare(panel, analysis.CRG)
    for name, rows in (("budgets.csv", budgets), ("contrast.csv", [changes])):
        write_csv(out / name, rows)
        check_csv(folder / name, out / name)


def main():
    inputs = {"observations.csv.gz", "receipts.csv", "intermediate-items.csv.gz", "intermediate.csv"}
    with TemporaryDirectory() as scratch:
        out = Path(scratch)
        for name in inputs:
            shutil.copyfile(REPORT / name, out / name)
        analysis.build(out / "observations.csv.gz", out)
        diagnostics.build(out)
        trajectory.build(out)
        tables.build(out)
        # The original scores, split sizes and receipts were inputs to the study.
        expected = {p.name for p in REPORT.glob("*.csv")} - {"archived.csv", "splits.csv"}
        require({p.name for p in out.glob("*.csv")} == expected, "Incomplete numerical tables")
        for name in sorted(expected - inputs):
            check_csv(REPORT / name, out / name)
        pages = {p.name for p in REPORT.glob("*.md")}
        require(len(pages) == 9 and pages == {p.name for p in out.glob("*.md")}, "Incomplete pages")
        for name in sorted(pages):
            require((REPORT / name).read_bytes() == (out / name).read_bytes(), f"Changed page: {name}")
        check_archive(REPORT / "inflora-ouro-crg", out)
        print("Verified 56 trajectories, nine report pages and the two additional InfLoRA budgets.")


if __name__ == "__main__":
    main()
