"""Compare two changes on the same questions, using a matched mixed model at each k."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product

from .schema import DOC, FULL, METHODS, TASKS, MOTIVATION, ARCHIVE, indexed, require
from .report import emit

KEYS = ("method", "budget", "task", "serial", "mixed", "count")


def describe(freq):
    c = Counter()
    for (s, m, f, g), n in freq.items():
        c["questions"] += n
        c["serial_first"] += s * n
        c["mixed_first"] += m * n
        c["serial_last"] += f * n
        c["mixed_last"] += g * n
        c["serial_up"] += (f > s) * n
        c["serial_down"] += (f < s) * n
        c["mixed_up"] += (g > m) * n
        c["mixed_down"] += (g < m) * n
        c["first_disputes"] += (s != m) * n
        c["created"] += (s == m and f != g) * n
        c["resolved"] += (s != m and f == g) * n
        if s == m:
            c["agreed"] += n
            c["serial_on_agreed"] += (f != s) * n
            c["mixed_on_agreed"] += (g != m) * n
            c["both_on_agreed"] += (f != s and g != m) * n
        if f != g:
            side = "serial" if f else "mixed"
            if s != f and m != g:
                change = "both"
            elif s != f:
                change = "serial"
            elif m != g:
                change = "mixed"
            else:
                change = "stable"
            c[f"{side}_via_{change}"] += n
            c[f"via_{change}"] += n
            c[f"{side}_only"] += n
            c["disputes"] += n
    keys = (
        "questions",
        "serial_first",
        "mixed_first",
        "serial_last",
        "mixed_last",
        "serial_up",
        "serial_down",
        "mixed_up",
        "mixed_down",
        "first_disputes",
        "agreed",
        "serial_on_agreed",
        "mixed_on_agreed",
        "both_on_agreed",
        "created",
        "resolved",
        "disputes",
        "serial_only",
        "mixed_only",
        *(
            name
            for change in ("stable", "serial", "mixed", "both")
            for name in (f"via_{change}", f"serial_via_{change}", f"mixed_via_{change}")
        ),
    )
    d = {key: c[key] for key in keys}
    require(
        c["agreed"] + c["first_disputes"] == c["questions"]
        and c["via_serial"] == c["serial_on_agreed"] - c["both_on_agreed"]
        and c["via_mixed"] == c["mixed_on_agreed"] - c["both_on_agreed"],
        "Incorrect common zero or one stratum",
    )
    d.update(
        first_gap=c["serial_first"] - c["mixed_first"],
        serial_change=c["serial_last"] - c["serial_first"],
        mixed_change=c["mixed_last"] - c["mixed_first"],
        final_gap=c["serial_last"] - c["mixed_last"],
        apparent_first_gap=c["serial_first"] - c["mixed_last"],
        created_mixed_pct=100 * c["via_mixed"] / c["created"] if c["created"] else None,
    )
    require(
        d["final_gap"]
        == d["first_gap"] + d["serial_change"] - d["mixed_change"]
        == d["serial_only"] - d["mixed_only"]
        and c["disputes"]
        == c["first_disputes"] + c["created"] - c["resolved"]
        == c["serial_only"] + c["mixed_only"]
        and c["created"] == c["via_serial"] + c["via_mixed"]
        and c["disputes"] == c["created"] + c["via_both"] + c["via_stable"],
        "Inconsistent two-side accounting",
    )
    return d


def summarize_paths(freq, index):
    out = Counter()
    for (serial, mixed), n in freq.items():
        out[int(serial[0]), int(mixed[0]), int(serial[index]), int(mixed[index])] += n
    return out


def validate_paths(rows):
    data = defaultdict(Counter)
    for r in rows:
        require(
            tuple(r) == KEYS
            and type(r["count"]) is int
            and r["count"] > 0
            and r["task"] in TASKS,
            "Unexpected row",
        )
        key = r["method"], r["budget"], r["task"]
        n = 10 - TASKS.index(r["task"])
        paths = r["serial"], r["mixed"]
        require(
            paths not in data[key] and all(len(s) == n and set(s) <= {"0", "1"} for s in paths),
            "Invalid path",
        )
        if n == 10 and r["method"] == "plain":
            require(paths[0][0] == paths[1][0], "Single-task LoRA mismatch")
        data[key][paths] = r["count"]
    require(
        data.keys() == set(product(METHODS, FULL, TASKS))
        and all(sum(f.values()) == 256 for f in data.values()),
        "Incomplete trajectories",
    )
    for b, t in product(FULL, TASKS):
        marginals = []
        for arm in METHODS:
            h = Counter()
            for (s, m), n in data[arm, b, t].items():
                h[m] += n
            marginals.append(h)
        require(marginals[0] == marginals[1], "Mixed comparator changed")
    return data


def verify_published(data):
    old = Counter()
    with (DOC / "tables" / "paths.csv").open() as f:
        for row in csv.DictReader(f):
            old[row["method"], int(row["budget"]), row["task"], row["path"], row["mixed"]] += (
                int(row["count"])
            )
    serial = Counter()
    published = indexed(
        MOTIVATION / "tasks.csv",
        lambda r: (int(r["budget"]), int(r["k"]), r["task"]),
        lambda r: int(r["budget"]) in FULL and r["seen"] == "1",
    )
    archive = indexed(
        ARCHIVE / "prefix-tasks.csv",
        lambda r: (int(r["budget"]), int(r["k"]), r["task"]),
        lambda r: r["tag"] == "ouro-crg",
    )
    for (arm, b, t), freq in data.items():
        for (s, m), n in freq.items():
            serial[arm, b, t, s, m[-1]] += n
        start = TASKS.index(t) + 1
        for k in range(start, 11):
            summary = describe(summarize_paths(freq, k - start))
            current = published[b, k, t]
            original = archive[b, k, t]
            for method, field in ((arm, "serial_last"), ("mixed", "mixed_last")):
                require(
                    100 * summary[field] / 256
                    == float(current[method])
                    == float(original[method if method == "mixed" else method + "_current"]),
                    "Stage scores disagree with handoff",
                )
    require(serial == old, "Archived serial histories or final mixed decisions disagree")


def unanimous(h, initial):
    ends = Counter()
    for (a, b, c, x, y, z), n in h.items():
        if a == b == c == initial:
            ends[x, y, z] += n
    row = dict(questions=sum(ends.values()))
    for j, method in enumerate(("plain", "inflora", "mixed")):
        row[method + "_change"] = sum(v for state, v in ends.items() if state[j] != initial)
        row[method + "_alone"] = sum(
            v for state, v in ends.items() if state[j] != initial and state.count(initial) == 2
        )
        if j < 2:
            row[method + "_disputes"] = sum(
                v for state, v in ends.items() if state[j] != state[2]
            )
    row.update({f"final_{x}{y}{z}": ends[x, y, z] for x, y, z in product((0, 1), repeat=3)})
    return row


def agreement(rows, paths):
    keys = (
        "plain_first",
        "inflora_first",
        "mixed_first",
        "plain_last",
        "inflora_last",
        "mixed_last",
    )
    values = defaultdict(Counter)
    for row in rows:
        key = row["budget"], row["task"]
        state = tuple(row[k] for k in keys)
        require(
            tuple(row) == ("budget", "task", *keys, "count")
            and all(type(x) is int and x in (0, 1) for x in state)
            and type(row["count"]) is int
            and row["count"] > 0
            and state not in values[key],
            "Invalid joint history",
        )
        values[key][state] = row["count"]
    require(values.keys() == set(product(FULL, TASKS)), "Missing task joint histories")
    old = Counter()
    with (DOC / "tables" / "joint.csv").open() as f:
        for row in csv.DictReader(f):
            b = int(row["budget"])
            if b in FULL:
                old[
                    b,
                    row["task"],
                    int(row["plain_immediate"]),
                    int(row["inflora_immediate"]),
                    int(row["plain_final"]),
                    int(row["inflora_final"]),
                    int(row["mixed"]),
                ] += int(row["count"])
    current = Counter()
    results = []
    for b in FULL:
        for t in TASKS:
            for (a, h, _, x, y, z), n in values[b, t].items():
                current[b, t, a, h, x, y, z] += n
            for j, method in enumerate(METHODS):
                paired = Counter()
                for state, n in values[b, t].items():
                    paired[state[j], state[2], state[3 + j], state[5]] += n
                require(
                    paired == summarize_paths(paths[method, b, t], -1),
                    "Inconsistent joint and pairwise table",
                )
        for name in (*TASKS, "first9", "all10"):
            tasks = TASKS[:9] if name == "first9" else TASKS if name == "all10" else (name,)
            freq = sum((values[b, t] for t in tasks), Counter())
            for initial in (1, 0):
                results.append(
                    dict(budget=b, task=name, initial=initial, **unanimous(freq, initial))
                )
    require(current == old, "Earlier joint endpoints do not agree")
    return results


def build(histories):
    rows, triples = histories
    data = validate_paths(rows)
    verify_published(data)
    tables = {
        "prefix-paths": rows,
        "prefix-gap": [],
        "prefix-cells": [],
        "prefix-stages": [],
        "prefix-omissions": [],
    }
    for arm, b in product(METHODS, FULL):

        def aggregate(tasks, k):
            total = Counter()
            for t in tasks:
                i = TASKS.index(t) + 1
                total.update(summarize_paths(data[arm, b, t], k - i))
            return total

        tags = dict(method=arm, budget=b)
        for task in (*TASKS, "first9", "all10"):
            subset = TASKS[:9] if task == "first9" else TASKS if task == "all10" else [task]
            h = aggregate(subset, 10)
            tables["prefix-gap"].append(dict(**tags, task=task, **describe(h)))
            for state in product((0, 1), repeat=4):
                tables["prefix-cells"].append(
                    dict(
                        **tags,
                        task=task,
                        serial_first=state[0],
                        mixed_first=state[1],
                        serial_last=state[2],
                        mixed_last=state[3],
                        count=h[state],
                    )
                )
        for k in range(1, 11):
            for tasks in (TASKS[:k], TASKS[: k - 1]):
                if tasks:
                    tables["prefix-stages"].append(
                        dict(
                            **tags,
                            stage=k,
                            scope="seen" if len(tasks) == k else "older",
                            **describe(aggregate(tasks, k)),
                        )
                    )
        for excluded in TASKS[:-1]:
            tables["prefix-omissions"].append(
                dict(
                    **tags,
                    omitted=excluded,
                    **describe(aggregate([t for t in TASKS[:-1] if t != excluded], 10)),
                )
            )
    tables["prefix-triples"] = triples
    tables["prefix-agreement"] = agreement(triples, data)
    return tables


def existing():
    with (DOC / "tables" / "prefix-paths.csv").open() as stream:
        rows = [
            dict(row, budget=int(row["budget"]), count=int(row["count"]))
            for row in csv.DictReader(stream)
        ]
    with (DOC / "tables" / "prefix-triples.csv").open() as stream:
        return rows, [
            {k: v if k == "task" else int(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-files", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.from_files:
        from .prefix_source import histories

        rows = histories()
    else:
        rows = existing()
    tables = build(rows)
    emit(DOC / "tables", tables, args.check)
    print({name: len(table) for name, table in tables.items()})
