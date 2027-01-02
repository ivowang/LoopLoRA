"""Extract moments, paired contrasts and anonymous binary histories for a frozen panel."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from experiments.order_scale.panels import emit, read_csv
from experiments.ouro_crg_full_sft.common import digest, read, sha
from . import BUDGETS, TASKS, MASKS, ROWS, MATRICES
from . import results, free_results, local_controls
from .effects import by_mask, contrasts, digit_comparison, rounded

DOC = Path(__file__).resolve().parents[2] / "docs/empirical_study/recurrent-switch"
TABLES = DOC / "tables"


def paths(z):
    values = np.asarray(z)
    if values.shape != (ROWS, 16) or not np.isin(values, [0, 1]).all():
        raise ValueError("Binary results only")
    cnt = Counter("".join(map(str, row)) for row in values.astype(int))
    return [dict(bits=k, n=v) for k, v in sorted(cnt.items())]


def expand(rows):
    if (
        len({r["bits"] for r in rows}) != len(rows)
        or sum(int(r["n"]) for r in rows) != ROWS
        or any(
            len(r["bits"]) != 16 or set(r["bits"]) - set("01") or int(r["n"]) <= 0
            for r in rows
        )
    ):
        raise ValueError("Incomplete panel")
    return np.array(
        [
            [int(c) for c in r["bits"]]
            for r in sorted(rows, key=lambda r: r["bits"])
            for _ in range(int(r["n"]))
        ],
        int,
    )


def moments(d, f=None):
    values = {k: v for k, v in d.items() if k.endswith("_logp") or k == "margin"}
    for k in ("choice_correct", "choice_tie"):
        if k in d:
            values[k + "_pct"] = d[k].astype(float) * 100
    if f is not None:
        for name, k in (
            ("success_pct", "correct"),
            ("valid_pct", "format_valid"),
            ("stopped_pct", "stop"),
        ):
            values[name] = f[k].astype(float) * 100
    return values


def readout(z, meta):
    m = np.mean(z, axis=0)
    return dict(meta, **contrasts(z)), dict(
        meta, **{"m" + k: rounded(v) for k, v in zip(MASKS, m, strict=True)}
    )


def table_check(effects, means):
    v = np.array([float(means["m" + k]) for k in MASKS])
    x = contrasts(v[None, :])
    fields = (
        "change",
        "interaction",
        "early_late",
        "before",
        "early",
        "late",
        "after",
        "high",
        "low",
        "two_mean",
        "first_half",
        "second_half",
    )
    for k in (
        *fields,
        *[k + str(d) for k in ("shapley", "only", "last") for d in range(1, 5)],
    ):
        if abs(float(effects[k]) - x[k]) > 1e-7:
            raise ValueError(f"Nonadditive summary for {k}")
    if int(effects["n"]) != ROWS:
        raise ValueError("Missing items")
    if any(effects[k] != means[k] for k in ("budget", "task", "metric")):
        raise ValueError("Unpaired cell")


def files(n, task, include_free, *, local_device=False):
    base = Path(os.environ["OS_ROOT"])
    d = base / "switch" / str(n) / task
    t = results.read_cell(d)
    rec = [read(d / f"chunk-{i}.json") for i in range(4)]
    for i, r in enumerate(rec):
        with np.load(d / f"chunk-{i}.npz", allow_pickle=False) as part:
            expected = int(part["n_answer"].sum() + 64)
        if (
            r["stats"]["target_tokens"] != expected
            or r["stats"]["forwards"] != 38
            or r["stats"]["padded_tokens"] < expected
            or r["stats"]["seconds"] <= 0
        ):
            raise ValueError("Incorrect runtime counts")
    proof = dict(
        budget=n,
        task=task,
        teacher_spec=digest(rec[0]["spec"]),
        teacher_receipts=digest([sha(d / f"chunk-{i}.json") for i in range(4)]),
        tokens=sum(r["stats"]["target_tokens"] for r in rec),
        seconds=round(sum(r["stats"]["seconds"] for r in rec), 4),
    )
    f = None
    if include_free:
        g = (
            local_controls.location(base, "later", n, task)
            if local_device
            else base / "switch-generation" / str(n) / task
        )
        f = free_results.read_cell(g)
        spec = read(g / "mask-0000.json")["spec"]
        if local_device:
            if spec["phase"] != "later":
                raise ValueError("Wrong role")
            local_controls.audit(g, spec)
            for m in MASKS:
                local_controls.check_device(
                    spec, read(g / f"mask-{m}.json")["report"]["stats"]
                )
            paired = dict(spec, checkpoints=local_controls.historical(spec))
        else:
            if "protocol" in spec or "historical_checkpoints" in spec:
                raise ValueError("Different generation experiment")
            paired = spec
        keys = (
            "task",
            "budget",
            "ids_sha256",
            "checkpoints",
            "base",
            "tokenizer_and_model",
            "torch",
            "transformers",
        )
        if any(rec[0]["spec"][k] != paired[k] for k in keys) or not np.array_equal(
            t["index"], f["index"]
        ):
            raise ValueError("Different ground truth or checkpoints")
        proof.update(
            endpoints="local_A800" if local_device else "archived_5090",
            free_spec=digest(spec),
            free_receipts=digest([sha(g / f"mask-{m}.json") for m in MASKS]),
        )
    return t, f, proof


def reduce(folder, include_free, check, *, local_device=False):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Reverify on CPU")
    if local_device and not include_free:
        raise ValueError("Device control applies to generation only")
    jobs = [("run",)]
    if include_free:
        jobs.append(("local_run", "later") if local_device else ("free_run",))
    for job, *args in jobs:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                f"experiments.recurrent_switch.{job}",
                *args,
                "--verify",
            ],
            check=True,
        )
    output = {"contrasts": [], "all-masks": [], "proofs": []}
    if include_free:
        output.update({"free": [], "cells": [], "patterns": []})
    for task in TASKS:
        for budget in BUDGETS:
            d, f, proof = files(budget, task, include_free, local_device=local_device)
            output["proofs"].append(proof)
            meta = dict(budget=budget, task=task)
            for k, z in moments(d, f).items():
                common = dict(meta, metric=k)
                if k in ("success_pct", "valid_pct", "stopped_pct"):
                    hist = paths(z / 100)
                    output["patterns"].extend(dict(common, **r) for r in hist)
                    # Sort the joint 16-bit histories. Each mask and all contrasts
                    # for a metric keep exactly the same bootstrap sample of items.
                    z = 100 * expand(hist)
                a, b = readout(z, common)
                table_check(a, b)
                output["contrasts"].append(a)
                output["all-masks"].append(b)
            if include_free:
                output["free"].extend(dict(meta, **row) for row in by_mask(task, f))
                if task in MATRICES:
                    output["cells"].append(dict(meta, **digit_comparison(f)))
    for name, rows in output.items():
        emit(folder, name, rows, check)
    audit(folder, include_free)


def audit(folder, include_free):
    tables = {k: read_csv(folder, k) for k in ("contrasts", "all-masks", "proofs")}
    cells = {(str(n), task) for task in TASKS for n in BUDGETS}
    proof = tables["proofs"]
    if len(proof) != len(cells) or {(r["budget"], r["task"]) for r in proof} != cells:
        raise ValueError("Incomplete provenance")
    if include_free and {r.get("endpoints") for r in proof} not in (
        {"local_A800"},
        {"archived_5090"},
    ):
        raise ValueError("Missing or mixed endpoint populations")
    expected = set()
    seen = set()
    for n, t in cells:
        names = {"answer_logp", "target_logp", "eos_logp"}
        if t in MATRICES:
            names.update(["digit_logp", "syntax_logp"])
        if t == "isomorphic_strings":
            names.update(["margin", "choice_correct_pct", "choice_tie_pct"])
        if include_free:
            names.update(["success_pct", "valid_pct", "stopped_pct"])
        expected.update((n, t, name) for name in names)
    groups = {}
    for v, w in zip(tables["contrasts"], tables["all-masks"], strict=True):
        table_check(v, w)
        key = (v["budget"], v["task"], v["metric"])
        if key in seen:
            raise ValueError("Repeated metric")
        seen.add(key)
        groups[key] = (v, w)
    if expected != seen:
        raise ValueError("Missing metrics")
    if include_free:
        patt = read_csv(folder, "patterns")
        raw = read_csv(folder, "free")
        if len(raw) != len(cells) * len(MASKS):
            raise ValueError("Missing masks")
        fields = dict(success_pct="success", valid_pct="valid", stopped_pct="stopped")
        for n, t in cells:
            r = {x["mask"]: x for x in raw if x["task"] == t and x["budget"] == n}
            if set(r) != set(MASKS):
                raise ValueError("Insufficient patterns")
            for name, field in fields.items():
                g = groups[n, t, name]
                dist = [
                    x
                    for x in patt
                    if (x["budget"], x["task"], x["metric"]) == (n, t, name)
                ]
                z = expand(dist)
                if [int(r[m][field]) for m in MASKS] != z.sum(0).tolist():
                    raise ValueError("Changed successes")
                same = contrasts(z * 100)
                if any(str(value) != g[0][k] for k, value in same.items()):
                    raise ValueError("Inconsistent effect or uncertainty")
    print("validated", len(cells), "panels", len(expected), "metrics")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--teacher-only", action="store_true")
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--local-device", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.teacher_only and a.folder.resolve() == TABLES.resolve():
        raise ValueError("Use an independent folder for the partial result")
    if a.from_files:
        reduce(a.folder, not a.teacher_only, a.check, local_device=a.local_device)
    else:
        audit(a.folder, not a.teacher_only)
