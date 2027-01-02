"""Reconstruct transition graphs from anonymous letter counts alone."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from .bound import counts, summarize

DOC = Path(__file__).resolve().parents[2] / "docs/empirical_study/loop-readout"
FOLDER = DOC / "tables"


def record(z, mode, scope, obj, k):
    return [
        dict(
            readout=mode,
            scope=scope,
            comparison=obj,
            k=k,
            old=i,
            new=j,
            neither=int(z[i, j, 0]),
            old_only=int(z[i, j, 2]),
            new_only=int(z[i, j, 1]),
            both=int(z[i, j, 3]),
        )
        for i in range(k)
        for j in range(k)
        if z[i, j].any()
    ]


def table_pilot():
    from .pilot import saved
    from .inputs import selected
    from .design import N_CAL, N_TEST
    from experiments.posttraining.fixed_decode import ENDS

    raw, rank = selected()
    data = saved()
    g = np.array([x["answer_index"] for x in raw])
    n = np.array([len(x["options"]) for x in raw])
    if not np.array_equal(data["original"], data["cyclic"][:, :, 0]):
        raise ValueError("Inconsistent rotations")
    out = []
    for scope in ("all", "matched10"):
        keep = (
            np.ones(len(raw), bool)
            if scope == "all"
            else np.isin(np.arange(len(raw)), rank[N_CAL : N_CAL + N_TEST])
        )
        for k in sorted(set(n[keep])):
            rows = np.flatnonzero(keep & (n == k))

            def add(mode, name, p, q):
                if p.shape != q.shape or len(p) != len(rows):
                    raise ValueError("Misaligned decisions")
                truth = g[rows]
                if p.ndim == 2:
                    truth = ((truth[:, None] + np.arange(k)) % k).ravel()
                    p, q = p[:, :k].ravel(), q[:, :k].ravel()
                out.extend(record(counts(k, p, q, truth), mode, scope, name, k))

            for mode, sel in data.items():
                for obj in ("rl", "sft"):
                    a, b = (ENDS.index(f"{arm}-{obj}-192") for arm in ("mixed", "seq"))
                    add(mode, obj, sel[a, rows], sel[b, rows])
            for i, key in enumerate(ENDS):
                add("layout", key, data["fixed"][i, rows], data["original"][i, rows])
    return out


def tables(rows, require_pilot=False):
    blocks = {}
    seen = set()
    for row in rows:
        mode, scope, obj = [row[k] for k in ("readout", "scope", "comparison")]
        n, i, j = [int(row[k]) for k in ("k", "old", "new")]
        key = (mode, scope, obj, n)
        if (key, i, j) in seen or i not in range(n) or j not in range(n):
            raise ValueError("Invalid edge")
        if key not in blocks:
            blocks[key] = np.zeros((n, n, 4), dtype=np.int64)
        blocks[key][i, j] = [
            int(row[k]) for k in ("neither", "new_only", "old_only", "both")
        ]
        seen.add((key, i, j))
    totals = defaultdict(list)
    by_k = []
    for key, block in sorted(blocks.items()):
        k = key[-1]
        mode, scope, obj = key[:-1]
        s = summarize(block)
        totals[key[:-1]].append(s)
        by_k.append(dict(readout=mode, scope=scope, comparison=obj, k=k, **s))
    result = []
    for (mode, scope, obj), parts in totals.items():
        summary = {
            k: sum(s[k] for s in parts)
            for k in parts[0]
            if k not in ("order", "flip_order", "binary_order")
        }
        if require_pilot:
            n = (
                1536 * (10 if mode == "cyclic" else 1)
                if scope == "matched10"
                else (113990 if mode == "cyclic" else 12032)
            )
            if summary["total"] != n:
                raise ValueError("Incomplete pilot")
        result.append(dict(readout=mode, scope=scope, comparison=obj, **summary))
    if require_pilot and len(result) != 26:
        raise ValueError("Missing comparison")
    return result, by_k


def directions(items):
    categories = ("to_A", "from_A", "between_non_A")
    groups = {}
    for r in items:
        key = tuple(r[k] for k in ("readout", "scope", "comparison"))
        if key not in groups:
            groups[key] = {name: [0, 0, 0] for name in categories}
        a, b = int(r["old"]), int(r["new"])
        if a == b:
            continue
        group = categories[0 if b == 0 else 1 if a == 0 else 2]
        for i, k in enumerate(("old_only", "new_only", "neither")):
            groups[key][group][i] += int(r[k])
    return [
        dict(
            readout=r,
            scope=s,
            comparison=c,
            type=t,
            old_only=x,
            new_only=y,
            neither=z,
            changed=x + y + z,
            net=y - x,
        )
        for (r, s, c), counts in sorted(groups.items())
        for t, (x, y, z) in counts.items()
    ]


def contents(items):
    import io

    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return f.getvalue()


def emit(path, items, check):
    text = contents(items)
    if check:
        if path.read_bytes() != text.encode():
            raise ValueError(f"Stale file {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    f = FOLDER / "pilot-letter-counts.csv"
    if args.source:
        emit(f, table_pilot(), args.check)
    with f.open() as data:
        rows = list(csv.DictReader(data))
    result, by_k = tables(rows, True)
    emit(FOLDER / "pilot-directions.csv", directions(rows), args.check)
    emit(FOLDER / "pilot-letter-bound.csv", result, args.check)
    emit(FOLDER / "pilot-letter-by-k.csv", by_k, args.check)
    for item in result:
        if item["scope"] == "all" and item["comparison"] == "rl":
            print(item)


if __name__ == "__main__":
    main()
