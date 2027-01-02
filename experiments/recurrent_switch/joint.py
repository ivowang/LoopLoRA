"""Does a changed greedy answer coincide with a change in conditional token probability?"""

import argparse
import os
from pathlib import Path

import numpy as np
from experiments.order_scale.panels import emit, read_csv
from . import MASKS, TASKS, MATRICES, BUDGETS, ROWS
from .evidence import TABLES, audit, files, expand
from .effects import rounded

PAIRS = {"0000-1111": (0, 15), "0011-1100": (3, 12)}
CLASSES = {"loss": (1, 0), "gain": (0, 1), "both_right": (1, 1), "both_wrong": (0, 0)}


def summarize(logp, d):
    z = np.asarray(logp, dtype=np.float64)
    hit = d["correct"]
    valid = d["format_valid"]
    if (
        z.shape != (ROWS, 16)
        or z.shape != hit.shape
        or valid.shape != z.shape
        or not np.isfinite(z).all()
        or (hit & ~valid).any()
    ):
        raise ValueError("Unsupported paired panel")
    data = []
    for pair, (i, j) in PAIRS.items():
        for group, (a, b) in CLASSES.items():
            keep = (hit[:, i] == a) & (hit[:, j] == b)
            v = z[keep, j] - z[keep, i]
            ok = valid[keep, j]
            row = dict(
                pair=pair,
                group=group,
                n=len(v),
                lower=int((v < 0).sum()),
                same=int((v == 0).sum()),
                higher=int((v > 0).sum()),
                delta=rounded(v.mean()) if len(v) else "",
                invalid=int((~ok).sum()),
                one="",
                several="",
            )
            if "n_elements" in d:
                errors = d["n_elements"][keep][ok] - d["element_correct"][keep, j][ok]
                if (errors < 0).any() or not np.array_equal(
                    errors == 0, hit[keep, j][ok]
                ):
                    raise ValueError("Matrix scoring mismatch")
                row.update(
                    one=int((errors == 1).sum()), several=int((errors > 1).sum())
                )
            data.append(row)
    return data


def validate(task, rows, raw, means, answers=None):
    index = {(r["pair"], r["group"]): r for r in rows}
    if len(rows) != 8 or set(index) != {(p, k) for p in PAIRS for k in CLASSES}:
        raise ValueError("Incomplete paired table")
    for pair, (i, j) in PAIRS.items():
        count = left = right = invalid = 0
        delta = 0.0
        for group, (a, b) in CLASSES.items():
            r = index[pair, group]
            n = int(r["n"])
            if not 0 <= n <= ROWS or not 0 <= int(r["invalid"]) <= n * (1 - b):
                raise ValueError("Invalid error counts")
            if answers is not None and n != np.sum(
                (answers[:, i] == a) & (answers[:, j] == b)
            ):
                raise ValueError("Inconsistent transition")
            signs = [int(r[k]) for k in ("lower", "same", "higher")]
            if sum(signs) != n or min(signs) < 0 or (r["delta"] == "") != (n == 0):
                raise ValueError("Inconsistent likelihood directions")
            if task in MATRICES:
                m, h = map(int, (r["one"], r["several"]))
                if min(m, h) < 0 or m + h + int(r["invalid"]) != n * (1 - b):
                    raise ValueError("Inconsistent matrix losses")
            elif r["one"] != "" or r["several"] != "":
                raise ValueError("Not a matrix task")
            count += n
            left += n * a
            right += n * b
            invalid += int(r["invalid"])
            if n:
                delta += n * float(r["delta"])
        if (count, left, right, invalid) != (
            ROWS,
            int(raw[MASKS[i]]["success"]),
            int(raw[MASKS[j]]["success"]),
            ROWS - int(raw[MASKS[j]]["valid"]),
        ):
            raise ValueError("Unbalanced paired outputs")
        if not np.isclose(delta / ROWS, means[j] - means[i], rtol=0, atol=2e-8):
            raise ValueError("Unbalanced conditional means")


def run(folder, local, check, *, local_device=False):
    audit(folder, True)
    proofs = {(r["budget"], r["task"]): r for r in read_csv(folder, "proofs")}
    f = read_csv(folder, "free")
    pats = read_csv(folder, "patterns")
    t = read_csv(folder, "all-masks")
    out = [] if local else read_csv(folder, "joint")
    for task in TASKS:
        for n in BUDGETS:

            def select(table):
                return [r for r in table if r["task"] == task and int(r["budget"]) == n]

            if local:
                d, g, proof = files(n, task, True, local_device=local_device)
                if {k: str(v) for k, v in proof.items()} != proofs[str(n), task]:
                    raise ValueError("Cannot pair data from a different intervention")
                out.extend(
                    dict(budget=n, task=task, **x)
                    for x in summarize(d["answer_logp"], g)
                )
            raw = {v["mask"]: v for v in select(f)}
            sub = next(v for v in select(t) if v["metric"] == "answer_logp")
            y = expand([x for x in select(pats) if x["metric"] == "success_pct"])
            validate(
                task,
                select(out),
                raw,
                np.array([float(sub["m" + s]) for s in MASKS]),
                y,
            )
    if len(out) != len(TASKS) * len(BUDGETS) * 8:
        raise ValueError("Unexpected coverage")
    if local:
        emit(folder, "joint", out, check)
    print("verified", len(out), "conditional comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--local-device", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    run(a.folder, a.from_files, a.check, local_device=a.local_device)
