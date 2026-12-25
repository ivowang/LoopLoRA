"""Which CRG answers were ever observed after each task? CPU-only paired histories."""

import csv
import gzip
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from .analysis import CRG, REPORT, load_table, extract
from .catalog import read_csv, require
from .measure import write_csv


def _binary(mixed, path):
    require(
        path.ndim == 2
        and path.size
        and mixed.shape == (len(path),)
        and np.isin(mixed, (0, 100)).all()
        and np.isin(path, (0, 100)).all(),
        "Expected binary CRG endpoints and at least one aligned stage",
    )
    return mixed > 0, path > 0


def _sizes(**masks):
    return {name: int(mask.sum()) for name, mask in masks.items()}


def counts(mixed, path):
    """Every row begins with the first readout upon completion, never a pre-task score."""
    m, hits = _binary(mixed, path)
    a, p = hits[:, 0], hits[:, -1]
    k = hits.any(axis=1)
    middle = k & ~a & ~p
    repeated = hits.sum(axis=1) > 1
    adjacent = (hits[:, 1:] & hits[:, :-1]).any(axis=1)
    out = _sizes(
        mixed=m,
        acquired=a,
        final=p,
        ever=k,
        lost=a & ~p,
        gained=p & ~a,
        middle=middle,
        once=middle & ~repeated,
        spaced=middle & repeated & ~adjacent,
        consecutive=middle & adjacent,
        mixed_only=m & ~p,
        old=m & a & ~p,
        later=m & middle,
        later_consecutive=m & middle & adjacent,
        never=m & ~k,
        final_only=p & ~m,
        ever_only=k & ~m,
    )
    require(
        out["mixed_only"] == out["old"] + out["later"] + out["never"]
        and out["middle"] == out["once"] + out["spaced"] + out["consecutive"]
        and out["ever"] == out["final"] + out["lost"] + out["middle"]
        and out["mixed"] - out["ever"] == out["never"] - out["ever_only"],
        "Incorrect history partition",
    )
    return out


def joint(mixed, inflora, fisher):
    """Partition the mixed successes by which methods ever answered those exact questions."""
    require(inflora.shape == fisher.shape, "Unmatched histories")
    m, x = _binary(mixed, inflora)
    _, y = _binary(mixed, fisher)
    a, b = x.any(axis=1), y.any(axis=1)
    return _sizes(
        mixed=m,
        neither=m & ~a & ~b,
        inflora_only=m & a & ~b,
        fisher_only=m & ~a & b,
        both=m & a & b,
        both_final_miss=m & ~x[:, -1] & ~y[:, -1],
        both_without_mixed=~m & a & b,
        both_final_without_mixed=~m & x[:, -1] & y[:, -1],
    )


OUTPUT = REPORT / "learning-gaps"
INNER = OUTPUT / "crg-inflora-intermediate.csv.gz"
STATIC = {"ouro-crg": (64000, 128000, 256000), "inkling-crg": (128000, 256000)}
FISHER = (256000, 512000)


def assemble(task, ids, a, p, groups):
    columns = [a]
    for entries in groups:
        require(
            len(entries) == len(ids)
            and all(
                int(r["item"]) == i and int(r["cluster"]) == ids[i] and r["task"] == task
                for i, r in enumerate(entries)
            ),
            "Missing, reordered or mismatched intermediate responses",
        )
        columns.append([float(r["score"]) for r in entries])
    return np.column_stack([*columns, p])


def _zipped(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def archive():
    from .paired_history import STUDY, groups, records, verify

    dev = groups("crg")
    require(tuple(dev) == CRG, "Changed task order")
    for tag, budgets in STATIC.items():
        stages = records(f"{STUDY}/report/{tag}/serial.csv")
        for b in budgets:
            print("regrading", tag, b, flush=True)
            selection = [r for r in stages if int(r["budget"]) == b]
            require([int(r["k"]) for r in selection] == list(range(1, 11)), "Incomplete trajectory")
            values, ids, _ = verify(tag, b, selection, dev)
            for i, task in enumerate(CRG, 1):
                for k in range(i + 1, len(CRG)):
                    for j, score in enumerate(values[k][task]):
                        yield dict(
                            tag=tag,
                            budget=b,
                            position=i,
                            task=task,
                            stage=k,
                            item=j,
                            cluster=ids[task][j],
                            score=score,
                        )


def _group(rows, by_stage=False):
    index = defaultdict(list)
    for r in rows:
        tag, b = r["tag"], int(r["budget"])
        if tag not in STATIC:
            continue
        i = int(r["position"])
        require(1 <= i <= len(CRG) and r["task"] == CRG[i - 1], "Wrong CRG position")
        index[tag, b, i, int(r["stage"]) if by_stage else 0].append(r)
    return index


def build():
    panel = load_table(REPORT / "observations.csv.gz")
    static = _group(_zipped(REPORT / "inflora-budgets/items.csv.gz"))
    mid = {
        "inflora": _group(_zipped(INNER), True),
        "fisher": _group(_zipped(REPORT / "intermediate-items.csv.gz"), True),
    }
    stages = {}
    for method, file, label in (
        ("inflora", "inflora-budgets/stages.csv", "mean"),
        ("fisher", "intermediate.csv", "score"),
    ):
        stages[method] = {
            (r["tag"], int(r["budget"]), int(r["position"]), int(r["stage"])): float(r[label])
            for r in read_csv(REPORT / file)
        }
    detail, paired = [], []
    for tag, budgets in STATIC.items():
        for b in sorted(set(budgets) | set(FISHER)):
            for i, task in enumerate(CRG, 1):
                ref, ids, _ = extract(panel["fisher", tag], task, [b // 1000])
                m = ref[:, 0, 3]
                key = dict(tag=tag, budget=b, position=i, task=task, n=len(ids), stages=len(CRG) + 1 - i)
                paths = {}
                for method, options in (("inflora", budgets), ("fisher", FISHER)):
                    if b not in options:
                        continue
                    if method == "inflora":
                        rows = static.pop((tag, b, i, 0))
                        require(
                            len(rows) == len(ids)
                            and all(
                                int(r["item"]) == j and int(r["cluster"]) == ids[j] and float(r["M"]) == m[j]
                                for j, r in enumerate(rows)
                            ),
                            "Mixed endpoints or prompts differ",
                        )
                        a, p = np.array([[float(r["A"]), float(r["P"])] for r in rows]).T
                    else:
                        a, p = ref[:, 0, :2].T
                    keys = [(tag, b, i, k) for k in range(i + 1, len(CRG))]
                    entries = [mid[method].pop(idx) for idx in keys]
                    path = assemble(task, ids, a, p, entries)
                    if i == len(CRG):
                        require(np.array_equal(a, p), "Final task has different readouts")
                        path = path[:, :1]
                    require(
                        path.shape == (len(m), key["stages"])
                        and all(path[:, k].mean() == stages[method][idx] for k, idx in enumerate(keys, 1)),
                        "Changed stage score",
                    )
                    if method == "inflora":
                        require(
                            np.array_equal(path.max(axis=1), [float(r["best_after_A"]) for r in rows]),
                            "Previously published best score differs",
                        )
                    paths[method] = path
                    detail.append(key | dict(method=method) | counts(m, path))
                if len(paths) == 2:
                    paired.append(key | joint(m, **paths))
    require(
        not static and not any(mid.values()) and (len(detail), len(paired)) == (90, 20),
        "Unexpected CRG coverage",
    )
    return detail, paired


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-archive", action="store_true", help="Regrade the original InfLoRA archives first"
    )
    if parser.parse_args().from_archive:
        rows = list(archive())
        require(len(rows) == 46080, "Unexpected numbers of intervening answers")
        write_csv(INNER, rows)
    detail, paired = build()
    write_csv(OUTPUT / "crg-histories.csv", detail)
    write_csv(OUTPUT / "crg-overlap.csv", paired)


if __name__ == "__main__":
    main()
