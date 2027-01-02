"""Publish the path split and matched per-component uncertainty. No hidden states leave the host."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys
import subprocess
import numpy as np
from experiments.order_scale.panels import emit, read_csv
from experiments.ouro_crg_full_sft.common import sha, read
from . import TASKS, BUDGETS, ROWS, MATRICES
from .evidence import TABLES
from .roles import PHASES, select, expect
from .path_metrics import MASKS, COLUMNS, summary, verify_summary


def fields(task):
    return ("answer", "digit", "syntax") if task in MATRICES else ("answer",)


def collect(folder, check):
    expect(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run on CPU")
    out = []
    proofs = []
    for phase in PHASES:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "experiments.recurrent_switch.path_probe",
                phase,
                "--verify",
            ],
            check=True,
        )
        for task in TASKS:
            for n in BUDGETS:
                meta = dict(task=task, budget=n, phase=phase)
                d = Path(os.environ["OS_ROOT"]) / "switch-path" / phase / str(n) / task
                r = read(d / "receipt.json")
                spec = r["meta"]
                expect(
                    r["array"] == sha(d / "values.npz")
                    and spec["columns"] == list(COLUMNS)
                    and spec["masks"] == list(MASKS)
                    and meta.items() <= spec.items(),
                    "Stale reference",
                )
                proofs.append(
                    dict(
                        **meta,
                        teacher_spec=spec["teacher"],
                        teacher_receipts=spec["receipts"],
                        path_spec=spec["code"],
                        receipt=sha(d / "receipt.json"),
                        seconds=round(r["seconds"], 4),
                    )
                )
                with np.load(d / "values.npz", allow_pickle=False) as panel:
                    for field in fields(task):
                        out.append(dict(**meta, field=field, **summary(panel[field])))
    for key, rows in (("path-proofs", proofs), ("path", out)):
        emit(folder, key, rows, check)
    validate(folder)


def validate(folder):
    roles = read_csv(folder, "role-proofs")
    controls = read_csv(folder, "roles")
    old = read_csv(folder, "contrasts")
    proofs = read_csv(folder, "path-proofs")
    results = read_csv(folder, "path")
    count = len(BUDGETS) * len(PHASES)
    expect(
        len(results) == count * sum(len(fields(t)) for t in TASKS)
        and len(proofs) == count * len(TASKS),
        "Wrong path coverage",
    )
    for phase in PHASES:
        for task in TASKS:
            for n in BUDGETS:
                meta = dict(task=task, budget=n, phase=phase)
                prior = select(roles, **meta)
                audit = select(proofs, **meta)
                expect(
                    all(
                        prior[k] == audit[k]
                        for k in ("teacher_spec", "teacher_receipts")
                    )
                    and float(audit["seconds"]) > 0,
                    "Other teacher scores",
                )
                for field in fields(task):
                    row = select(results, **meta, field=field)
                    verify_summary(row)
                    expect(int(row["n"]) == ROWS, "Missing questions")
                    if field == "answer":
                        original = select(controls, **meta, metric="answer_logp")
                    elif phase == "later":
                        original = select(
                            old, task=task, budget=n, metric=field + "_logp"
                        )
                    else:
                        continue
                    for k in (
                        "before",
                        "early",
                        "late",
                        "after",
                        "change",
                        "interaction",
                        "interaction_lo",
                        "interaction_hi",
                    ):
                        expect(
                            abs(float(row[k]) - float(original[k])) < 2e-8,
                            "Failed reference " + k,
                        )
    print(
        "validated",
        len(results),
        "measurements over",
        len(proofs),
        "interaction panels",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files:
        collect(a.folder, a.check)
    else:
        validate(a.folder)
