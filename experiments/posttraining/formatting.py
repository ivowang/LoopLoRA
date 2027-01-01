"""Access and format the public aggregate tables used for figures and paper tables."""

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from .common import atomic

ROOT = Path(__file__).resolve().parents[2] / "docs" / "empirical_study" / "ouro-pilot"


def write_csv(path, records):
    if not records:
        return
    keys = list(dict.fromkeys(k for record in records for k in record))
    with atomic(path) as tmp:
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({k: (round(v, 8) if type(v) is float else v) for k, v in row.items()})


def table(name):
    with (ROOT / "tables" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def pick(rows, **where):
    return [x for x in rows if all(str(x[k]) == str(v) for k, v in where.items())]


def one(rows, **where):
    hits = pick(rows, **where)
    if len(hits) != 1:
        raise ValueError((where, len(hits)))
    return hits[0]


def pct(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def signed(x):
    v = pct(abs(float(x)))
    return v if v == "0.00" else ("+" if float(x) > 0 else "−") + v
