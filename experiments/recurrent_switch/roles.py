"""Same-item acquisition and subsequent-update comparisons on a frozen device."""

from collections import Counter
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from experiments.order_scale.inference import matrix_ci
from experiments.order_scale.panels import emit, read_csv
from experiments.ouro_crg_full_sft.common import read, sha, digest
from . import TASKS, BUDGETS, ROWS, results, free_results, local_controls as ctrl
from .evidence import TABLES, readout, table_check, audit as verify_previous, files
from .effects import rounded

KEY = ("0000", "1100", "0011", "1111")
NAMES = ("before", "early", "late", "after")
PHASES = ("acquisition", "later")
METRICS = ("answer_logp", "success_pct")


def expect(condition, label):
    if not condition:
        raise ValueError(label)


def four(x):
    expect(x.shape == (ROWS, 16), "Need every teacher mask")
    return np.asarray(x[:, [int(k, 2) for k in KEY]], float)


def compare(a, b):
    values = []
    for x in (a, b):
        x = np.asarray(x, dtype=np.float64)
        expect(
            x.shape == (ROWS, 4) and np.isfinite(x).all(), "Expected full row alignment"
        )
        old, early, late, new = x.T
        values.append(
            np.column_stack(
                [
                    old,
                    early,
                    late,
                    new,
                    new - old,
                    late - early,
                    early - old,
                    late - old,
                    new - early - late + old,
                ]
            )
        )
    # Draw the 256-item resampling vector once per bootstrap replicate and reuse
    # it across both roles. A difference of endpoints gets its own paired CI.
    keys = (*NAMES, "change", "placement", "early_change", "late_change", "interaction")
    values.append(values[0] - values[1])
    results = []
    triplets = matrix_ci(np.hstack(values))
    for i in range(3):
        row = dict(n=ROWS)
        for j, key in enumerate(keys):
            for suffix, col in zip(("", "_lo", "_hi"), triplets, strict=True):
                row[key + suffix] = rounded(col[i * len(keys) + j])
        check_phase(row)
        results.append(row)
    return results


def check_phase(row):
    v = [float(row[k]) for k in NAMES]
    o, e, late, n = v
    for k, m in zip(
        (*NAMES, "change", "placement", "early_change", "late_change", "interaction"),
        (*v, n - o, late - e, e - o, late - o, n - e - late + o),
        strict=True,
    ):
        expect(
            np.isclose(m, float(row[k]), rtol=0, atol=4e-8)
            and np.isfinite([float(row[k + "_lo"]), float(row[k + "_hi"])]).all()
            and float(row[k + "_hi"]) >= float(row[k + "_lo"]),
            "Inconsistent paired effect " + k,
        )
    expect(int(row["n"]) == ROWS, "Wrong denominator")


def paths8(a, b):
    v = np.hstack([a, b])
    expect(
        v.shape == (ROWS, 8) and np.isin(v, [0, 100]).all(),
        "Expected two panels of binary percentage scores",
    )
    cnt = Counter("".join(map(str, r)) for r in (v / 100).astype(int))
    return [dict(bits=bits, n=num) for bits, num in sorted(cnt.items())]


def expand8(rows):
    expect(
        len({r["bits"] for r in rows}) == len(rows)
        and sum(int(r["n"]) for r in rows) == ROWS
        and all(
            len(r["bits"]) == 8 and set(r["bits"]) <= {"0", "1"} and int(r["n"]) > 0
            for r in rows
        ),
        "Changed joint role frequencies",
    )
    v = np.array(
        [
            [int(z) * 100.0 for z in r["bits"]]
            for r in sorted(rows, key=lambda r: r["bits"])
            for _ in range(int(r["n"]))
        ]
    )
    return v[:, :4], v[:, 4:]


def paired_signs(a, b):
    def sign(x):
        return np.sign(x[:, 2] - x[:, 1])

    first, second = sign(a), sign(b)
    names = {-1: "down", 0: "tie", 1: "up"}
    return {
        f"own_{names[j]}_later_{names[k]}": int(((first == j) & (second == k)).sum())
        for j in names
        for k in names
    }


def binary(early, late):
    expect(
        early.shape == late.shape and np.isin([early, late], [0, 100]).all(),
        "Expected binary observations",
    )
    return dict(
        n=len(early),
        late_minus_early=rounded((late - early).mean()) if len(early) else "",
        late_only=int((late > early).sum()),
        early_only=int((early > late).sum()),
        both=int(((early == 100) & (late == 100)).sum()),
        neither=int(((early == 0) & (late == 0)).sum()),
    )


def conditional(x, indices):
    ix = np.asarray(indices)
    expect(
        x.shape == (ROWS, 4)
        and ix.ndim == 1
        and (
            not len(ix)
            or (
                ix.dtype.kind in "iu"
                and len(ix) == len(np.unique(ix))
                and 0 <= ix.min() <= ix.max() < ROWS
            )
        ),
        "Wrong question subset",
    )
    y = x[ix.astype(int)]
    return binary(y[:, 1], y[:, 2])


def identity(stage):
    # Deliberately omit answer and prompt hashes. The same update can be
    # evaluated on *different* tasks, never paired by their question index.
    return digest(
        {k: stage[k] for k in ("k", "step", "training_record", "projection", "model")}
    )


def cross_checks(proofs):
    sides = {}
    for r in proofs:
        n = int(r["budget"])
        first = int(r["pre"])
        t = r["task"]
        w = TASKS[t][0] - 1 if r["phase"] == "acquisition" else TASKS[t][1]
        expect(
            n in BUDGETS
            and r["phase"] in PHASES
            and first == w
            and int(r["post"]) == first + 1,
            "Wrong stage",
        )
        for i, key in enumerate(("first", "second")):
            expect(
                sides.setdefault((n, first + i), r[key]) == r[key],
                "The same checkpoint differs between tasks",
            )


def compare_specs(own, later):
    for k in (
        "task",
        "budget",
        "ids_sha256",
        "tokens_sha256",
        "base",
        "tokenizer_and_model",
        "torch",
        "transformers",
    ):
        expect(own[k] == later[k], "Different teacher panel " + k)
    expect(
        own["phase"] == "acquisition" and "phase" not in later, "Unexpected role spec"
    )
    checks = []
    for name, s in zip(PHASES, (own, later), strict=True):
        u, v = s["checkpoints"]
        n = s["budget"]
        expect(all(c["step"] == c["k"] * n // 160 for c in (u, v)), "Wrong update step")
        checks.append(
            dict(
                task=s["task"],
                budget=n,
                phase=name,
                pre=u["k"],
                post=v["k"],
                first=identity(u),
                second=identity(v),
            )
        )
    cross_checks(checks)
    return checks


def masks_on_device(root, phase, n, task, teacher):
    d = ctrl.location(root, phase, n, task)
    spec = read(d / "mask-0000.json")["spec"]
    expect(
        spec["phase"] == phase
        and ctrl.historical(spec) == teacher["checkpoints"]
        and all(
            spec[k] == teacher[k]
            for k in (
                "task",
                "budget",
                "ids_sha256",
                "base",
                "tokenizer_and_model",
                "torch",
                "transformers",
            )
        ),
        "Different local controls",
    )
    audit = ctrl.audit(d, spec)
    cols = {}
    for mask in KEY:
        array, rec = free_results.load_mask(d, mask, spec)
        ctrl.check_device(spec, rec["report"]["stats"])
        expect(
            np.array_equal(array["index"], np.arange(ROWS)), "Question order differs"
        )
        cols[mask] = array["correct"]
    scores = 100.0 * np.column_stack([cols[k] for k in KEY])
    flat = {
        s + "_" + k: v
        for s, m, j in [("before", "0000", 0), ("after", "1111", 3)]
        for k, v in audit[m].items()
    }
    expect(
        int(cols["0000"].sum()) == flat["before_local"]
        and int(cols["1111"].sum()) == flat["after_local"],
        "Control and routed pass counts differ",
    )
    subset = conditional(scores, audit["indices"])
    all_rows = conditional(scores, np.arange(ROWS))
    proof = dict(
        free_spec=digest(spec),
        four_receipts=digest([sha(d / f"mask-{m}.json") for m in KEY]),
    )
    return (
        scores,
        spec,
        dict(
            **flat,
            **{"same_" + k: v for k, v in subset.items()},
            **{"all_" + k: v for k, v in all_rows.items()},
        ),
        proof,
    )


def paired(root, n, task):
    own = root / "acquisition" / "switch" / str(n) / task
    old = root / "switch" / str(n) / task
    t = results.read_cell(own)
    other, full, _ = files(n, task, True, local_device=True)
    specs = [read(d / "chunk-0.json")["spec"] for d in (own, old)]
    checks = compare_specs(*specs)
    expect(
        np.array_equal(t["index"], other["index"])
        and np.array_equal(t["n_answer"], other["n_answer"]),
        "Question identity or token counts differ",
    )
    obs = []
    generated = []
    conditions = []
    for i, (phase, d, spec) in enumerate(zip(PHASES, (own, old), specs, strict=True)):
        y, z, row, receipt = masks_on_device(root, phase, n, task, spec)
        obs.append(y)
        generated.append(z)
        conditions.append(row)
        checks[i].update(
            teacher_spec=digest(spec),
            teacher_receipts=digest([sha(d / f"chunk-{j}.json") for j in range(4)]),
            **receipt,
        )
    expect(np.array_equal(obs[1], four(full["correct"]) * 100), "Failed to align masks")
    expect(
        all(
            generated[0][k] == generated[1][k]
            for k in ("prompts", "batch", "cache", "cap", "code", "device_uuid")
        ),
        "Acquisition and subsequent generation differ in presentation or device",
    )
    for i, p in enumerate(specs[0]["checkpoints"]):
        for j, q in enumerate(specs[1]["checkpoints"]):
            if identity(p) == identity(q):
                expect(
                    p == q
                    and np.array_equal(
                        t["answer_logp"][:, 15 * i], other["answer_logp"][:, 15 * j]
                    )
                    and generated[0]["checkpoints"][i] == generated[1]["checkpoints"][j]
                    and np.array_equal(obs[0][:, 3 * i], obs[1][:, 3 * j]),
                    "Common endpoint does not repeat",
                )
    return t["answer_logp"], other["answer_logp"], obs, conditions, checks


def reduce(folder, check):
    expect(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    for job in (
        ("run",),
        ("local_run", "later"),
        ("acquire", "teacher"),
        ("local_run", "acquisition"),
    ):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                f"experiments.recurrent_switch.{job[0]}",
                *job[1:],
                "--verify",
            ],
            check=True,
        )
    root = Path(os.environ["OS_ROOT"])
    out = {
        k: []
        for k in (
            "roles",
            "paired-roles",
            "role-signs",
            "role-patterns",
            "device",
            "role-proofs",
            "acquisition-mean",
            "acquisition-contrast",
        )
    }
    for task in TASKS:
        for n in BUDGETS:
            meta = dict(budget=n, task=task)
            own, later, free, device, proof = paired(root, n, task)
            out["role-proofs"].extend(proof)
            for phase, d in zip(PHASES, device, strict=True):
                out["device"].append(dict(**meta, phase=phase, **d))
            ca, ma = readout(own, dict(**meta, metric="answer_logp"))
            table_check(ca, ma)
            out["acquisition-mean"].append(ma)
            out["acquisition-contrast"].append(ca)
            patterns = paths8(*free)
            out["role-patterns"].extend(dict(**meta, **r) for r in patterns)
            for metric, (x, y) in zip(
                METRICS, [(four(own), four(later)), expand8(patterns)], strict=True
            ):
                common = dict(**meta, metric=metric)
                a, b, c = compare(x, y)
                out["roles"].extend(
                    [
                        dict(**common, phase=key, **s)
                        for key, s in zip(PHASES, (a, b), strict=True)
                    ]
                )
                out["paired-roles"].append(dict(**common, **c))
                out["role-signs"].append(dict(**common, **paired_signs(x, y)))
    cross_checks(out["role-proofs"])
    for key, rows in out.items():
        emit(folder, key, rows, check)
    validate(folder)


def select(rows, **kw):
    matches = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    expect(len(matches) == 1, "Unexpected coverage " + str(kw))
    return matches[0]


def check_device_table(d, y):
    for prefix, j in (("before", 0), ("after", 3)):
        changes, orig, local, lost, gained = [
            int(d[prefix + "_" + k])
            for k in ("changes", "original", "local", "lost", "gained")
        ]
        expect(
            0 <= min(lost, gained)
            and 0 <= orig - lost <= ROWS - lost - gained
            and lost + gained <= changes <= ROWS
            and orig + gained - lost == local == int((y[:, j] == 100).sum()),
            "Impossible cross-device transitions",
        )
    subset = int(d["same_n"])
    before = int(d["before_changes"])
    after = int(d["after_changes"])
    expect(
        max(0, ROWS - before - after) <= subset <= ROWS - max(before, after),
        "Impossible stable coverage",
    )
    total = conditional(y, np.arange(ROWS))
    for k, v in total.items():
        expect(str(v) == d["all_" + k], "Changed full-panel column " + k)
    counts = {
        k: int(d["same_" + k]) for k in ("late_only", "early_only", "both", "neither")
    }
    expect(
        all(0 <= v <= total[k] for k, v in counts.items())
        and sum(counts.values()) == subset,
        "Impossible stable subset",
    )
    diff = (
        rounded(100 * (counts["late_only"] - counts["early_only"]) / subset)
        if subset
        else ""
    )
    expect(
        str(diff) == d["same_late_minus_early"], "Incorrect stable subset difference"
    )


def validate(folder):
    verify_previous(folder, True)
    k = len(TASKS) * len(BUDGETS)
    tables = {}
    for table, num in (
        ("roles", 4),
        ("paired-roles", 2),
        ("role-signs", 2),
        ("device", 2),
        ("role-proofs", 2),
        ("acquisition-mean", 1),
        ("acquisition-contrast", 1),
        ("proofs", 1),
    ):
        tables[table] = read_csv(folder, table)
        expect(len(tables[table]) == num * k, "Unexpected row count for " + table)
    cross_checks(tables["role-proofs"])
    patterns = read_csv(folder, "role-patterns")
    expect(sum(int(r["n"]) for r in patterns) == k * ROWS, "Incomplete histories")
    prev = read_csv(folder, "contrasts")
    for task in TASKS:
        for n in BUDGETS:
            meta = dict(task=task, budget=n)
            x, y = expand8(
                [r for r in patterns if r["task"] == task and int(r["budget"]) == n]
            )
            teacher = select(tables["acquisition-contrast"], **meta)
            table_check(teacher, select(tables["acquisition-mean"], **meta))
            for phase, z in zip(PHASES, (x, y), strict=True):
                p = select(tables["role-proofs"], **meta, phase=phase)
                if phase == "later":
                    original = select(tables["proofs"], **meta)
                    expect(
                        original["endpoints"] == "local_A800"
                        and all(
                            original[word] == p[word]
                            for word in (
                                "teacher_spec",
                                "teacher_receipts",
                                "free_spec",
                            )
                        ),
                        "Unmatched endpoint or intervention",
                    )
                check_device_table(select(tables["device"], **meta, phase=phase), z)
            for metric in METRICS:
                common = dict(**meta, metric=metric)
                raw = [
                    select(tables["roles"], **common, phase=phase) for phase in PHASES
                ]
                diff = select(tables["paired-roles"], **common)
                for row in [*raw, diff]:
                    check_phase(row)
                for word in (
                    *NAMES,
                    "change",
                    "placement",
                    "interaction",
                    "early_change",
                    "late_change",
                ):
                    expect(
                        abs(
                            float(raw[0][word])
                            - float(raw[1][word])
                            - float(diff[word])
                        )
                        < 5e-8,
                        "Invalid difference",
                    )
                for word in NAMES:
                    expect(
                        raw[1][word] == select(prev, **common)[word],
                        "Different old result",
                    )
                    if metric == "answer_logp":
                        expect(raw[0][word] == teacher[word], "Different acquisition")
                observed = select(tables["role-signs"], **common)
                counts = {
                    label: int(value)
                    for label, value in observed.items()
                    if label.startswith("own_")
                }
                expect(
                    len(counts) == 9
                    and min(counts.values()) >= 0
                    and sum(counts.values()) == ROWS,
                    "Invalid sign totals",
                )
                if metric == "success_pct":
                    expect(counts == paired_signs(x, y), "Role signs differ")
                    for row, c in zip([*raw, diff], compare(x, y), strict=True):
                        expect(
                            all(row[word] == str(val) for word, val in c.items()),
                            "Paired intervals do not replicate",
                        )
    print("verified", k, "matched tasks and budgets", k * ROWS, "paired item rows")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--folder", type=Path, default=TABLES)
    a = p.parse_args()
    if a.from_files:
        reduce(a.folder, a.check)
    else:
        validate(a.folder)
