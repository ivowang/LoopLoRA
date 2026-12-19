"""Match expected greedy score gains by randomized mixtures of two measured checkpoints."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import aggregate as a, facts, score_packet, tables
from . import statistics as s

MAIN = (*a.HEAD, *(d + ".r" for d in a.DIRECTIONS))
LABELS = (*MAIN, *(name for d in a.DIRECTIONS for name in a.members(d + ".r")))
FOLDS = 4
TOL = 1.0e-10


def ref(cell):
    return dict(i=cell.i, k=cell.k, old_task=cell.tasks[0], new_task=cell.tasks[1])


def curve(cell, label):
    """Score each model before averaging. Rotations use one common uniform draw per model."""
    rotations = []
    for member in a.members(label):
        names = ["zero", *(f"{member}@{dose}" for dose in (25, 50, 75)), member]
        old = 100 * (np.column_stack([cell.before[n] for n in names]) - cell.before["zero"][:, None])
        new = 100 * (np.column_stack([cell.after[n] for n in names]) - cell.after["zero"][:, None])
        rotations.append(
            dict(new=new, old=old, loss=np.maximum(-old, 0), L=np.column_stack([cell.kl[n] for n in names]))
        )
    return {k: np.mean([z[k] for z in rotations], axis=0) for k in rotations[0]}


def fit(scores, raw, fraction):
    y = np.asarray(scores, dtype=float)
    if (
        y.shape != (5,)
        or y[0] != 0
        or not np.isfinite(y).all()
        or not np.isfinite(raw)
        or fraction not in s.GOALS
    ):
        raise ValueError("Invalid greedy score profile.")
    target = float(raw * fraction)
    result = dict(
        raw=float(raw),
        target=target,
        maximum=float(y.max()),
        reversals=int(np.sum(np.diff(y) < -TOL)),
        crossings=0,
        a=None,
        weight=None,
        alpha=None,
    )
    if raw <= TOL:
        return result | dict(reason="nonpositive")
    near = y.copy()
    near[np.abs(near - target) <= min(TOL, target / 2)] = target
    which = np.flatnonzero((near[:-1] < target) & (near[1:] >= target))
    if not len(which):
        return result | dict(reason="unreached")
    i = int(which[0])
    w = float((target - near[i]) / (near[i + 1] - near[i]))
    return result | dict(reason="matched", crossings=len(which), a=i, weight=w, alpha=(i + w) * 0.25)


def observe(matrix, mixture):
    i, w = mixture["a"], mixture["weight"]
    if i not in range(4) or w is None or not 0 <= w <= 1 or matrix.ndim != 2 or matrix.shape[1] != 5:
        raise ValueError("Invalid mixture or extrapolation.")
    return (1 - w) * matrix[:, i] + w * matrix[:, i + 1]


def partition(size, fold):
    # Both backbones and both roles use the original, common SHA-256 order for each task.
    if size < FOLDS:
        raise ValueError("Insufficient questions for cross-fitting.")
    if fold is None:
        take = np.ones(size, dtype=bool)
        return take, take
    if fold not in range(FOLDS):
        raise ValueError("Unknown fold.")
    test = np.arange(size) % FOLDS == fold
    return ~test, test


def evaluate(path, raw, fraction, fold=None):
    training, new = partition(len(raw), fold)
    _, old = partition(len(path["old"]), fold)
    choice = fit(path["new"][training].mean(0), raw[training].mean(), fraction)
    result = dict(fit=choice)
    if choice["reason"] != "matched":
        return result
    result.update({k: observe(v, choice)[new if k == "new" else old] for k, v in path.items()})
    result["gap"] = result["new"] - fraction * raw[new]
    if fold is None and abs(result["gap"].mean()) > 2 * TOL:
        raise ValueError("Selected mean does not attain the requested score gain.")
    return result


def compare(cells, ests, x, y, indices, *, greedy=True):
    paired = [i for i in indices if all(ests[tag][i]["fit"]["reason"] == "matched" for tag in (x, y))]
    result = dict(n=len(paired), switches=" ".join(str(cells[i].i) for i in paired))
    rows = []
    for k in ("L", "old", "loss", "new"):
        info = result | dict(metric=k)
        if paired:
            left = [ests[x][i][k] for i in paired]
            right = [ests[y][i][k] for i in paired]
            diffs = [u - v for u, v in zip(left, right, strict=True)]
            stats = a.paired([cells[i] for i in paired], diffs, int(k == "new"))
            if greedy and k == "new":
                if any(abs(z.mean()) > 4 * TOL for z in diffs):
                    raise ValueError("Unmatched fitted score gain.")
                # The mean equality is a constraint. Do not count machine epsilon as a loss.
                # Preserve per-question variation and the conditional bootstrap quantiles.
                stats.update(
                    mean=0.0,
                    avg=0.0,
                    negative=0,
                    min=0.0 if len(diffs) > 1 else None,
                    max=0.0 if len(diffs) > 1 else None,
                )
            info.update(
                stats,
                left_value=float(np.mean([u.mean() for u in left])),
                right_value=float(np.mean([u.mean() for u in right])),
            )
        rows.append(info)
    return rows


def crossfit(cells, folds, x, y):
    """Keep all successful fits, even if held-out raw gains are negative. Pool only within switch."""
    rows = []
    for i, cell in enumerate(cells):
        valid = [
            (z[x][i], z[y][i])
            for z in folds
            if all(z[arm][i]["fit"]["reason"] == "matched" for arm in (x, y))
        ]
        info = ref(cell) | dict(folds=len(valid))
        if valid:
            for key in ("new", "old", "L", "loss"):
                diffs = [left[key] - right[key] for left, right in valid]
                info[key] = float(np.concatenate(diffs).mean())
                info[f"n_{key}"] = sum(map(len, diffs))
            # Error on the held-out means, with the number of held-out new questions as weight.
            for label, values in (
                ("gap_left", [u["gap"] for u, _ in valid]),
                ("gap_right", [v["gap"] for _, v in valid]),
                ("gap_between", [u["new"] - v["new"] for u, v in valid]),
            ):
                info[label] = float(
                    np.average([abs(z.mean()) for z in values], weights=[len(z) for z in values])
                )
        rows.append(info)
    keep = [z for z in rows if z["folds"]]
    complete = [z for z in rows if z["folds"] == FOLDS]
    aggregate = dict(n=len(keep), complete=len(complete), folds=sum(z["folds"] for z in keep))
    for group, prefix in [(keep, ""), (complete, "complete_")]:
        if group:
            for key in ("new", "old", "L", "loss", "gap_left", "gap_right", "gap_between"):
                aggregate[prefix + key] = float(np.mean([z[key] for z in group]))
    return rows, aggregate


def validate_curves(cells, paths):
    rows = []
    for name, series in paths.items():
        for c, path in zip(cells, series, strict=True):
            for j, level in enumerate(s.LEVELS):
                row = ref(c) | dict(label=name, alpha=float(level))
                row.update({k: float(v[:, j].mean()) for k, v in path.items()})
                if not (
                    0 <= row["loss"] <= 100 + TOL
                    and -TOL <= row["old"] + row["loss"] <= 100 + TOL
                    and row["L"] >= -TOL
                    and -100 - TOL <= row["new"] <= 100 + TOL
                ):
                    raise ValueError("Invalid scoring curve.")
                rows.append(row)
    return rows


def at_nll(cell, path, label, goal):
    value = a.match(cell, label, goal)
    if value["L"] is None:
        return dict(fit=dict(reason="unreached"))
    out = {key: a.at_alpha(arr, value["alpha"]) for key, arr in path.items()}
    if not np.allclose(out["L"], value["L"], rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("Different NLL doses for greedy and forced outcomes.")
    return out | dict(fit=dict(reason="matched"))


def collect(cells):
    paths = {name: [curve(c, name) for c in cells] for name in LABELS}
    scores = [v["new"][:, -1] for v in paths["raw"]]
    hits, paired, heldout, cv = [], [], [], []
    all_indices = list(range(len(cells)))
    for goal in s.GOALS:
        nll = {
            name: [at_nll(c, path, name, goal) for c, path in zip(cells, paths[name], strict=True)]
            for name in MAIN
        }

        def at(fold):
            labels = LABELS if fold is None else MAIN
            return {
                name: [evaluate(path, raw, goal, fold) for path, raw in zip(paths[name], scores, strict=True)]
                for name in labels
            }

        whole = at(None)
        folds = [at(k) for k in range(FOLDS)]
        for subset, entries in enumerate([whole, *folds]):
            for name, series in entries.items():
                for c, obs in zip(cells, series, strict=True):
                    info = ref(c) | dict(label=name, goal=goal, fold=subset - 1) | obs["fit"]
                    if obs["fit"]["reason"] == "matched":
                        info.update({key: float(v.mean()) for key, v in obs.items() if key != "fit"})
                    hits.append(info)
        common = [i for i in all_indices if all(whole[tag][i]["fit"]["reason"] == "matched" for tag in MAIN)]
        for x, y in a.CONTRASTS:
            info = dict(left=x, right=y, goal=goal)
            both = [
                i
                for i in all_indices
                if all(
                    source[arm][i]["fit"]["reason"] == "matched" for source in (whole, nll) for arm in (x, y)
                )
            ]
            for key, indices in [("pair", all_indices), ("common", common), ("both", both)]:
                paired.extend(info | dict(support=key) | z for z in compare(cells, whole, x, y, indices))
            paired.extend(
                info | dict(support="same_nll") | z for z in compare(cells, nll, x, y, both, greedy=False)
            )
            by_switch, stats = crossfit(cells, folds, x, y)
            heldout.extend(info | z for z in by_switch)
            cv.append(info | stats)
    return dict(
        score_points=validate_curves(cells, paths),
        score_hits=hits,
        score_matched=paired,
        score_heldout=heldout,
        score_crossfit=cv,
    )


def write(name, root=facts.EXPORT, out=tables.OUT):
    study, full = facts.load_group(name, root)
    proof = score_packet.attach(name, study, full, root)
    cells = [full[(i, i + 1, a.BASE)] for i in range(1, len(study["audit"]["order"]))]
    records = collect(cells)
    destination = out / name
    destination.mkdir(exist_ok=True, parents=True)
    for table, rows in records.items():
        tables.save_csv(destination / f"{table}.csv", rows)
    proof["tables"] = {key: len(rows) for key, rows in records.items()}
    (destination / "score_verification.json").write_text(
        json.dumps(proof, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(name, proof["conditions"], proof["completions"], proof["tables"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=facts.GROUPS)
    parser.add_argument("--root", type=Path, default=facts.EXPORT)
    parser.add_argument("--out", type=Path, default=tables.OUT)
    args = parser.parse_args()
    write(args.group, args.root, args.out)
