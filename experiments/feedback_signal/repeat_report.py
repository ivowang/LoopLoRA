"""Recompute within-draw, disjoint-half and cross-training comparisons from counts."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from experiments.posttraining.common import atomic
from .schema import DOC
from .metrics import require
from .repeated import summarize, DRAW_COLS, CROSS_COLS

ROOT = DOC / "replication"
FIELDS = (("paired-draws", DRAW_COLS), ("paired-seeds", CROSS_COLS))


def read_counts(folder):
    tables = []
    for name, cols in FIELDS:
        with (folder / "counts" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
            table = csv.DictReader(stream)
            require(table.fieldnames == list(cols), "Unexpected count header")
            records = []
            for row in table:
                require(None not in row and None not in row.values(), "Incomplete counts")
                records.append({k: int(v) if k in cols[2:] else v for k, v in row.items()})
            tables.append(records)
    return tuple(tables)


def csv_bytes(rows):
    def formatted(v):
        if v is None:
            return ""
        return f"{v:.9f}" if isinstance(v, float) else v

    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: formatted(v) for k, v in row.items()})
    return text.getvalue().encode("utf-8")


def put(file, body, check):
    if check:
        require(file.read_bytes() == body, f"Different data in {file.name}")
    else:
        with atomic(file) as tmp:
            tmp.write_bytes(body)


def publish(data, folder, check):
    results = summarize(*data)
    for (key, cols), rows in zip(FIELDS, data, strict=True):
        require(all(tuple(row) == cols for row in rows), "Wrong count schema")
        put(folder / "counts" / (key + ".csv"), csv_bytes(rows), check)
    for name, records in results.items():
        put(folder / "tables" / (name + ".csv"), csv_bytes(records), check)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--from-files", action="store_true", help="Verify full private training records"
    )
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.from_files:
        from .repeat_source import extract

        value = extract()
    else:
        value = read_counts(args.folder)
    table = publish(value, args.folder, args.check)
    print("checked" if args.check else "published", {k: len(v) for k, v in table.items()})
