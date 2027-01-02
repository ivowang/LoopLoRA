"""Recovery after the first domain and split reversals across counterbalanced suffixes."""

import argparse
from pathlib import Path
from itertools import product

import numpy as np

from .design import DOMAINS, ORDERS, SEEDS
from .inference import point_ci, percent, clusters
from .panels import stage, ARC, MMLU, registry, recover, PUBLIC, emit
from .compare import Study, pct, GROUP


def joint(z):
    """Order is X, XY, XZ, XYZ, XZY. Keep all cells, including 00000."""
    a = np.asarray(z)
    if a.ndim != 2 or a.shape[0] != 5 or a.shape[1] < 1 or not np.isin(a, (0, 1)).all():
        raise ValueError("Need five binary measurements")
    idx = np.ravel_multi_index(a.astype(int), (2,) * 5)
    return np.bincount(idx, minlength=32).reshape((2,) * 5)


def paths(c, start):
    """Counts for a fixed X outcome. Each question contributes two continuations."""
    if (
        start not in (0, 1, None)
        or c.shape != (2,) * 4
        or c.dtype.kind not in "iu"
        or np.any(c < 0)
    ):
        raise ValueError("Incomplete path table")
    n = int(c.sum())
    a, b, d, e = np.indices(c.shape)

    def count(test):
        return int(c[test].sum())

    both = count((a != b) & (d != e))
    u, v = a - b, d - e
    out = dict(
        n=n,
        n_paths=2 * n,
        middle_split=count(u != 0),
        end_split=count(v != 0),
        persistent_splits=both,
        reverse=count(u * v < 0),
        persist=count(u * v > 0),
        closed_both_hit=count((u != 0) & (d == 1) & (e == 1)),
        closed_both_miss=count((u != 0) & (d == 0) & (e == 0)),
        new_split=count((u == 0) & (v != 0)),
    )
    for name, mid, final in (
        ("mid1_final1", 1, 1),
        ("mid0_final1", 0, 1),
        ("mid1_final0", 1, 0),
        ("mid0_final0", 0, 0),
    ):
        out[name] = count((a == mid) & (d == final)) + count((b == mid) & (e == final))
        out[name + "_left"] = count((a == mid) & (d == final))
        out[name + "_right"] = count((b == mid) & (e == final))
    lost = out["mid0_final0"] + out["mid0_final1"]
    out.update(
        lost=lost if start == 1 else "",
        recovered=out["mid0_final1"] if start == 1 else "",
        recover_pct_lost=pct(out["mid0_final1"] / lost) if start == 1 and lost else "",
        recover_pct_all=pct(out["mid0_final1"] / (2 * n)) if start == 1 and n else "",
    )
    if (
        out["reverse"] + out["persist"] != both
        or out["end_split"] != both + out["new_split"]
        or out["middle_split"]
        != both + out["closed_both_miss"] + out["closed_both_hit"]
        or 2 * n != out["mid1_final0"] + out["mid1_final1"] + lost
    ):
        raise ValueError("Inconsistent trajectory counts")
    return out


def pair_stats(u, v, ids=None):
    """Compute products before averaging IDs, seeds and readout domains."""
    if (
        u.shape != v.shape
        or u.ndim not in (2, 3)
        or len(u) != 3
        or not u.size
        or not all(np.isin(a, (-1, 0, 1)).all() for a in (u, v))
        or (ids is not None and u.ndim != 2)
    ):
        raise ValueError("Need three seeds and paired ternary directions")

    def group(z):
        return z if ids is None else clusters(z, ids)

    u, v = u.astype(float), v.astype(float)
    U, V = group(u), group(v)
    result = []
    entries = {}
    for i, j in product(range(3), repeat=2):
        entries[i, j] = dict(
            net=group(-u[i] * v[j]),
            align_middle=group(u[i] * u[j]),
            align_final=group(v[i] * v[j]),
            means=-U[i].mean(-1) * V[j].mean(-1),
            reverse=group((u[i] * v[j] < 0).astype(float)),
            persist=group((u[i] * v[j] > 0).astype(float)),
        )

    def calc(pairs, select):
        m = {
            k: np.mean([entries[ix][k] for ix in select], axis=0) for k in entries[0, 0]
        }
        row = dict(
            pairs=pairs,
            n=U[0].size,
            **{k: pct(z.mean()) for k, z in m.items()},
            cross_item=pct(m["net"].mean() - m["means"].mean()),
            lo="",
            hi="",
        )
        if len(select) > 1:
            center, lo, hi = percent(point_ci(m["net"]))
            if abs(center - row["net"]) > 1.5e-6:
                raise ValueError("Wrong item weighting")
            row.update(lo=lo, hi=hi)
        if abs(row["net"] - row["reverse"] + row["persist"]) > 2e-6:
            raise ValueError("Split identity")
        result.append(row)

    for i, j in entries:
        calc(f"{SEEDS[i]}-{SEEDS[j]}", [(i, j)])
    for name, eq in (("same", True), ("cross", False)):
        calc(name, [(i, j) for i, j in entries if (i == j) == eq])
    return result


def tables(s):
    if tuple(s.seeds) != SEEDS:
        raise ValueError("Need all three training seeds")
    cells, history, direction = [], [], []
    for obj in s.targets:
        core = []
        for first, task in DOMAINS.items():
            left, right = [o for o in ORDERS if o[0] == first]
            meta = dict(objective=obj, first=first, left=left, right=right)
            ids = []
            for seed in s.seeds:

                def idx(name, t):
                    return s.id[stage(seed, obj, name, t)]

                if idx(left, 64) != idx(right, 64):
                    raise ValueError("No shared starting point")
                ids.append(
                    [
                        idx(left, 64),
                        idx(left, 128),
                        idx(right, 128),
                        idx(left, 192),
                        idx(right, 192),
                    ]
                )
            ids = np.array(ids)
            cubes = np.stack([joint(z) for z in s.Y[task][ids]])
            for seed, cube in zip(
                (*s.seeds, "pooled"), (*cubes, cubes.sum(0)), strict=True
            ):
                for x in (0, 1):
                    p = dict(**meta, seed=seed, start=x)
                    history.append(dict(**p, **paths(cube[x], x)))
                    if seed != "pooled":
                        for label in np.ndindex(cube[x].shape):
                            cells.append(
                                dict(
                                    **p,
                                    mid_l=label[0],
                                    mid_r=label[1],
                                    final_l=label[2],
                                    final_r=label[3],
                                    n=int(cube[x][label]),
                                )
                            )
            for name in (task, ARC, MMLU, GROUP):
                k = MMLU if name == GROUP else name
                lump = s.panels[MMLU].ids if name == GROUP else None
                for what in ("score",) if name == task else ("score", "A"):
                    z = (s.Y[k] if what == "score" else s.panels[k].aux.astype(float))[
                        ids
                    ]
                    a, b = z[:, 1] - z[:, 2], z[:, 3] - z[:, 4]
                    if name == task:
                        core.append((a, b))
                    stats = pair_stats(a, b, lump)
                    if name == task:
                        for j, c in enumerate(cubes):
                            p = paths(c.sum(0), None)
                            if (
                                abs(
                                    stats[4 * j]["net"]
                                    - pct((p["reverse"] - p["persist"]) / p["n"])
                                )
                                > 1e-6
                            ):
                                raise ValueError("Wrong trajectory pairing")
                    direction.extend(
                        dict(**meta, task=name, readout=what, **r) for r in stats
                    )
        macro = pair_stats(*(np.stack(y, axis=1) for y in zip(*core, strict=True)))
        direction.extend(
            dict(
                objective=obj,
                first="all",
                left="",
                right="",
                task="mean",
                readout="score",
                **r,
            )
            for r in macro
        )
    return cells, history, direction


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=PUBLIC)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    keys = registry()
    s = Study(keys, recover(args.folder, keys))
    for name, table in zip(
        ("branch-cells", "branch-history", "branch-directions"), tables(s), strict=True
    ):
        emit(args.folder, name, table, args.check)
        print("verified", name, len(table))
