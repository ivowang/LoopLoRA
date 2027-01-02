"""Publish frequencies and regenerate every matched-update comparison without GPUs."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from experiments.order_scale.panels import emit, read_csv
from experiments.ouro_crg_full_sft.common import digest, read, sha
from . import (
    BUDGETS,
    ROWS,
    MASKS,
    local_controls as ctrl,
    free_results,
    roles,
    evidence,
)
from .frontier_math import (
    ALL,
    PAIR,
    U,
    GRID,
    bounds,
    certificate,
    panel,
    width,
    encode,
    decode,
)

LABELS = ("old", "new")


def rnd(x):
    return round(float(x), 8) if abs(x) > 1.0e-10 else 0.0


def tables(y):
    scores = []
    points = []
    best = []
    h = width(y)
    for n, answers in zip(BUDGETS, panel(y).transpose(1, 0, 2, 3), strict=True):
        # Rows are policies, columns are old and new. Never pair items across tasks.
        raw = answers.sum(axis=1).T
        v = raw * 100.0 / ROWS
        ref = v[U]
        for i, k in enumerate(ALL):
            count = k.count("1") if i < 16 else int(k[1]) / 2
            scores.append(
                dict(
                    budget=n,
                    policy=k,
                    fraction=count / 4,
                    old=int(raw[i, 0]),
                    new=int(raw[i, 1]),
                    old_pct=v[i, 0],
                    new_pct=v[i, 1],
                    mean=v[i].mean(),
                )
            )
        block = []
        for i, k in enumerate(MASKS):
            old = v[i]
            g, w, a, b, r = certificate(old, ref)
            fixed = U.index(i) if i in U else None
            _, lo, hi = bounds(old, ref, h, fixed)
            endpoint = ref[[0, -1]]
            g0, lo0, hi0 = bounds(old, endpoint, h, {0: 0, 15: 1}.get(i))
            equal = old.mean() - ref.mean(1).max()
            j = 2 * k.count("1")
            row = dict(
                budget=n,
                mask=k,
                switched=j // 2,
                uniform=GRID[j],
                gap=rnd(g),
                low=rnd(lo),
                high=rnd(hi),
                weight_old=rnd(w),
                mix_a=GRID[a],
                mix_b=GRID[b],
                probability_a=rnd(r),
                equal_gap=rnd(equal),
                endpoint_gap=rnd(g0),
                endpoint_low=rnd(lo0),
                endpoint_high=rnd(hi0),
                simultaneous_radius=h,
            )
            for name, task in zip(LABELS, answers, strict=True):
                d = task[:, i] - task[:, U[j]]
                row[name + "_gain"] = int((d == 1).sum())
                row[name + "_loss"] = int((d == -1).sum())
                row[name + "_difference"] = rnd(d.mean() * 100)
                half = 0 if fixed is not None else h
                row[name + "_low"] = rnd(max(-100.0, d.mean() * 100 - half))
                row[name + "_high"] = rnd(min(100.0, d.mean() * 100 + half))
            block.append(row)

        def peak(key):
            value = max(r[key] for r in block[1:15])
            return value, "|".join(r["mask"] for r in block[1:15] if r[key] == value)

        max_g, gs = peak("gap")
        top_eq, eq = peak("equal_gap")
        top_end, ends = peak("endpoint_gap")
        best.append(
            dict(
                budget=n,
                top_positions=gs,
                top_gap=max_g,
                top_low=peak("low")[0],
                top_high=peak("high")[0],
                top_equal_positions=eq,
                top_equal_gap=top_eq,
                top_endpoint_positions=ends,
                top_endpoint_gap=top_end,
                both_full=sum(bool((p >= [v[0, 0], v[15, 1]]).all()) for p in v[1:15]),
                both_vs_fraction=sum(
                    r["old_difference"] > 0 and r["new_difference"] > 0
                    for r in block[1:15]
                ),
                positive=sum(r["gap"] > 0 for r in block[1:15]),
                above=sum(r["low"] > 0 for r in block[1:15]),
                below=sum(r["high"] < 0 for r in block[1:15]),
            )
        )
        points.extend(block)
    return scores, points, best


def write_tables(folder, y, check):
    rows = encode(y)
    emit(folder, "frontier-patterns", rows, check)
    # Compute the resampling distribution in a canonical (anonymous) order.
    ranked = decode(rows)
    for name, group in zip(("scores", "masks", "best"), tables(ranked), strict=True):
        emit(folder, "frontier-" + name, group, check)


def private(folder, check):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "experiments.recurrent_switch.frontier",
            "--verify",
        ],
        check=True,
    )
    from . import frontier

    if frontier.ALL != ALL or frontier.PAIR != PAIR:
        raise ValueError("Different control order")
    root = Path(os.environ["OS_ROOT"])
    meta = {}
    proof = []
    outcomes = []
    for task in PAIR:
        group = []
        phase = "later" if task == PAIR[0] else "acquisition"
        for n in BUDGETS:
            d = ctrl.location(root, phase, n, task)
            parent = read(d / "mask-0000.json")["spec"]
            ctrl.audit(d, parent)
            files = []
            values = []
            for k in ALL:
                loc = d
                mask = k
                if k in frontier.extras(task):
                    mask = frontier.route(k)[0]
                    loc = root / "frontier" / str(n) / task / k
                p = loc / f"mask-{mask}.json"
                spec = read(p)["spec"]
                if d != loc:
                    new = spec["frontier"]
                    if (
                        new["parent"] != digest(parent)
                        or new["policy"] != k
                        or new["grid"] != meta.setdefault(n, new["grid"])
                    ):
                        raise ValueError("Policy not matched to original transition")
                elif spec != parent:
                    raise ValueError("Changed panel")
                scores, rec = free_results.load_mask(loc, mask, spec)
                ctrl.check_device(spec, rec["report"]["stats"])
                if values and any(
                    not np.array_equal(scores[f], values[0][f])
                    for f in free_results.STATIC
                    if f in scores
                ):
                    raise ValueError("Unmatched dev samples")
                values.append(scores)
                files.append(sha(p))
            group.append(np.column_stack([x["correct"] for x in values]))
            proof.append(
                dict(
                    task=task,
                    budget=n,
                    phase=phase,
                    ids=parent["ids_sha256"],
                    free_spec=digest(parent),
                    four_receipts=digest([files[ALL.index(k)] for k in roles.KEY]),
                    full_receipts=digest(files),
                    grid=digest(meta[n]),
                    first=roles.identity(parent["checkpoints"][0]),
                    second=roles.identity(parent["checkpoints"][1]),
                )
            )
        outcomes.append(group)
    projections = [dict(budget=n, **r) for n in BUDGETS for r in meta[n]]
    emit(folder, "frontier-projections", projections, check)
    emit(folder, "frontier-proofs", proof, check)
    write_tables(folder, panel(outcomes), check)


def public(folder):
    """Check joint bit counts, the four frozen pairs, and all older-item results."""
    y = decode(read_csv(folder, "frontier-patterns"))
    original = read_csv(folder, "role-proofs")
    proofs = read_csv(folder, "frontier-proofs")
    grids = read_csv(folder, "frontier-projections")
    old = read_csv(folder, "patterns")
    both = read_csv(folder, "role-patterns")
    if len(proofs) != 6 or len(grids) != 27:
        raise ValueError("Missing transition evidence")

    def at(rows, n, task):
        return [r for r in rows if int(r["budget"]) == n and r["task"] == task]

    for t, task in enumerate(PAIR):
        ids = set()
        for i, n in enumerate(BUDGETS):
            phase = "later" if not t else "acquisition"
            (proof,) = at(proofs, n, task)
            ids.add(proof["ids"])
            (frozen,) = [r for r in at(original, n, task) if r["phase"] == phase]
            if any(
                proof[k] != frozen[k]
                for k in ("phase", "free_spec", "four_receipts", "first", "second")
            ):
                raise ValueError("Different snapshot")
            grid = [
                dict(
                    t=int(r["t"]),
                    projection=r["projection"],
                    **{
                        k: float(r[k])
                        for k in ("projected", "off_axis", "relative_norm")
                    },
                )
                for r in grids
                if int(r["budget"]) == n
            ]
            if (
                digest(grid) != proof["grid"]
                or [r["t"] for r in grid] != list(range(9))
                or len({r["projection"] for r in grid}) != 9
            ):
                raise ValueError("Inconsistent grid")
            bits = y[t, i]
            frozen4 = roles.expand8(at(both, n, task))[1 - t]

            def as_tuples(z):
                return sorted(map(tuple, z.tolist()))

            if as_tuples(frozen4) != as_tuples(
                100 * bits[:, [ALL.index(k) for k in roles.KEY]]
            ):
                raise ValueError("Different acquisition history")
            if t == 0:
                frozen16 = evidence.expand(
                    [r for r in at(old, n, task) if r["metric"] == "success_pct"]
                )
                if as_tuples(bits[:, :16]) != as_tuples(frozen16):
                    raise ValueError("Different retention history")
        if len(ids) != 1:
            raise ValueError("Question order changed across budgets")
    write_tables(folder, y, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--folder", type=Path, default=evidence.TABLES)
    args = p.parse_args()
    if args.from_files:
        private(args.folder, args.check)
    public(args.folder)
    print("Verified 2 tasks x 3 budgets x 23 policies x 256 questions")


if __name__ == "__main__":
    main()
