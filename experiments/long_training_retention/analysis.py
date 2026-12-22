"""Paired budget contrasts. A/P share a backend, S/M are the archived endpoints."""

from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from .catalog import read_csv, require
from .combine import REPORT, archived_peaks
from .measure import write_csv

SEED = 101
DRAWS = 20000
LABELS = ("A", "P", "S", "M", "F", "loss", "gain", "drift", "abs_drift")
TRACE = ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten")
CRG = (
    "base_conversion",
    "binary_alternation",
    "binary_matrix",
    "caesar_cipher",
    "cryptarithm",
    "isomorphic_strings",
    "jugs",
    "rotate_matrix",
    "string_manipulation",
    "ab",
)
BINARY = set(CRG) | {"C-STANCE", "FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds"}
MORE = (
    "trim_A",
    "trim_P",
    "trim_S",
    "trim_M",
    "length_A",
    "length_P",
    "valid_A",
    "valid_P",
    "tokens_A",
    "tokens_P",
    "text_change",
    "token_change",
)
EPS = 1e-9


def features(x):
    """Last axis is A (immediately after), P (final), S and M (archived sequential and mixed)."""
    require(
        x.shape[-1] == 4 and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 100, "Invalid percentage"
    )
    f = x[..., 0] - x[..., 1]
    err = x[..., 1] - x[..., 2]
    return np.concatenate(
        [x, np.stack([f, f.clip(min=0), (-f).clip(min=0), err, abs(err)], axis=-1)], axis=-1
    )


def summary(values, t):
    require(values.shape[-2:] == (t, len(LABELS)) and t > 1, "Wrong task matrix")
    means = values.mean(axis=-2)
    out = {k: means[..., i] for i, k in enumerate(LABELS)}
    require(np.allclose(values[..., -1, 4], 0, rtol=0, atol=EPS), "Nonzero last-task forgetting")
    require(np.allclose(out["F"], out["loss"] - out["gain"], rtol=0, atol=EPS), "Gain/loss identity")
    out["F_old"] = out["F"] * (t / (t - 1))
    return out


def difference(left, right):
    return {"delta_" + k: right[k] - left[k] for k in left}


def classify(a, p, f):
    require(abs(a - f - p) < EPS, "Inconsistent paired contrast")
    if p >= -EPS:
        return "no_drop"
    if f <= EPS:
        return "immediate"
    return "retention" if a >= -EPS else "both"


def clustered(values, labels, *, n, seed):
    """Resample prompt clusters, including duplicate rows with their observed multiplicity."""
    groups, idx = np.unique(labels, return_inverse=True)
    count = len(groups)
    require(len(values) == len(labels) and count and n > 0, "Missing prompt cluster")
    rng = np.random.default_rng(seed)
    result = np.empty((n, *values.shape[1:]), dtype="float64")
    for start in range(0, n, 1024):
        m = min(n - start, 1024)
        sampled = rng.integers(count, size=(m, count))
        bins = (sampled + np.arange(m)[:, None] * count).ravel()
        freq = np.bincount(bins, minlength=m * count).reshape(m, count)[:, idx]
        means = (freq @ values.reshape(len(values), -1)) / freq.sum(axis=1)[:, None]
        result[start : start + m] = means.reshape(m, *values.shape[1:])
    return result


def conditional(a, b):
    require(a.shape == b.shape and set(np.unique([a[:, :2], b[:, :2]])) <= {0, 100}, "Binary answers only")
    common = (a[:, 0] == 100) & (b[:, 0] == 100)
    low, high = (x[common, 1] == 0 for x in (a, b))
    n = int(common.sum())
    extra = int(high.sum() - low.sum())
    return dict(
        common=n,
        lost_at_low=int(low.sum()),
        lost_at_high=int(high.sum()),
        new_losses=int((~low & high).sum()),
        recovered=int((low & ~high).sum()),
        extra_losses=extra,
        delta_loss_rate=100 * extra / n if n else None,
    )


def intervals(grid, peak):
    """Inputs here are measured in thousands of exposures."""
    require(grid == sorted(set(grid)) and peak > 0, "Invalid budget grid")
    result = {}
    for i, b in enumerate(grid):
        for a in grid[:i]:
            why = []
            if a == peak:
                why.append("peak")
            if b == 2 * a:
                why.append("adjacent")
            if (a, b) == (128, 256):
                why.append("fixed")
            if a in (32, 64) and b == 256:
                why.append("matched")
            if why:
                result[a, b] = "+".join(why)
    return result


def require_grid(panels, registry, *, partial=False, publish=False):
    """A sanctioned preview may use a subset, never overwrite the published tables."""
    require(not (publish and partial), "No preview in the release directory")
    archived = {
        (r["method"], r["tag"], int(r["budget"]) // 1000): r for r in read_csv(registry / "archived.csv")
    }
    keys = {(*group, k) for group, panel in panels.items() for k in panel}
    require(
        keys and (keys <= archived.keys() if partial else keys == archived.keys()),
        "Incomplete or unknown budget grid",
    )
    for group, panel in panels.items():
        for k, table in panel.items():
            target = archived[(*group, k)]
            for col, label in enumerate(("S", "M"), 2):
                means = [np.mean([r[col] for r in task]) for task in table.values()]
                require(means and abs(np.mean(means) - float(target[label])) < EPS, "Changed archived scores")


def load_table(path):
    panels = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            group = r["method"], r["tag"]
            budget = int(r["budget"])
            require(budget % 1000 == 0 and 1 <= budget // 1000 <= 512, "Invalid exposures")
            order = TRACE if r["tag"].endswith("trace") else CRG
            task = r["task"]
            require(int(r["position"]) == order.index(task) + 1, "Task order changed")
            cells = panels[group][budget // 1000][task]
            require(int(r["item"]) == len(cells), "Duplicate, missing or reordered scores")
            cells.append([float(r[k]) for k in (*LABELS[:4], *MORE, "cluster")])
    require(panels, "Missing numeric evidence")
    return panels


def extract(panel, name, grid):
    arrays = [np.asarray(panel[k][name]) for k in grid]
    count = {"NumGLUE-cm": 41, "NumGLUE-ds": 162, "20Minuten": 200}.get(name, 256)
    require(all(arr.shape == (count, 5 + len(MORE)) for arr in arrays), "Incomplete development answers")
    values = np.stack(arrays, axis=1)
    idx = values[:, :, -1]
    require(np.all(idx == idx[:, :1]) and np.isfinite(values).all(), "Changed question set")
    groups = idx[:, 0].astype(int)
    require(len(np.unique(groups)) == count - (2 if name == "NumGLUE-ds" else 0), "Wrong number of prompts")
    detail = {key: values[:, :, 4 + j] for j, key in enumerate(MORE)}
    return features(values[:, :, :4]), groups, detail


def qbounds(array, keys):
    out = {}
    for k in keys:
        lo, hi = np.quantile(array[k], [0.025, 0.975])
        out[k + "_lo"] = lo
        out[k + "_hi"] = hi
    return out


def analysis(group, panel, n=DRAWS, *, peak=None):
    method, tag = group
    ctx = dict(method=method, tag=tag)
    grid = sorted(panel)
    order = TRACE if tag.endswith("trace") else CRG
    t = len(order)
    require(all(set(row) == set(order) for row in panel.values()), "Partial budget")
    task_means = []
    draws = np.zeros((n, len(grid), len(LABELS)))
    output = defaultdict(list)
    by_task = []
    paired = []
    for i, task in enumerate(order):
        x, cluster, other = extract(panel, task, grid)
        by_task.append(x)
        task_means.append(x.mean(axis=0))
        paired.append(clustered(x, cluster, n=n, seed=SEED * 100 + 10 * t + i))
        draws += paired[-1] / t
        _, uniq = np.unique(cluster, return_index=True)
        for j, k in enumerate(grid):
            vals = dict(zip(LABELS, task_means[-1][j], strict=True))
            item = dict(
                **ctx,
                budget=k * 1000,
                position=i + 1,
                task=task,
                count=len(x),
                **vals,
                **{key: v[:, j].mean() for key, v in other.items()},
            )
            item.update(
                unique_A=x[uniq, j, 0].mean(),
                unique_P=x[uniq, j, 1].mean(),
                changed=int(other["text_change"][:, j].sum()),
                score_changes=int((x[:, j, 1] != x[:, j, 2]).sum()),
                down=int((x[:, j, 4] > 0).sum()),
                up=int((x[:, j, 4] < 0).sum()),
            )
            output["tasks"].append(item)
    task_means = np.stack(task_means, axis=1)
    full = summary(task_means, t)
    if peak is None:
        peak = grid[int(np.argmax(full["S"]))]
    macro = []
    for j, k in enumerate(grid):
        result = summary(task_means[j], t)
        boot = dict(zip(LABELS, draws[:, j, :].T, strict=True))
        rows = output["tasks"][j :: len(grid)]
        sens = {
            name: np.mean([r[name] for r in rows])
            for name in ("trim_A", "trim_P", "trim_S", "trim_M", "unique_A", "unique_P")
        }
        for variant in ("trim", "unique"):
            sens[variant + "_F"] = sens[variant + "_A"] - sens[variant + "_P"]
        output["budgets"].append(
            dict(
                **ctx,
                budget=k * 1000,
                archived_peak=int(k == peak),
                **result,
                **qbounds(boot, ("A", "P", "F")),
                **sens,
                questions=sum(r["count"] for r in rows),
                text_changes=sum(r["changed"] for r in rows),
                score_changes=sum(r["score_changes"] for r in rows),
            )
        )
        macro.append(dict(result, **sens))
    for (low, high), reason in intervals(grid, peak).items():
        j, k = grid.index(low), grid.index(high)
        key = dict(**ctx, low=low * 1000, high=high * 1000, reason=reason)
        ds = difference(macro[j], macro[k])
        bdiff = draws[:, k, :] - draws[:, j, :]
        boot = {"delta_" + name: bdiff[:, a] for a, name in enumerate(LABELS)}
        boot["delta_advantage"] = boot["delta_S"] - boot["delta_M"]
        ds["delta_advantage"] = ds["delta_S"] - ds["delta_M"]
        boot["dominance"] = boot["delta_A"] + boot["delta_F"]
        ds["dominance"] = ds["delta_A"] + ds["delta_F"]
        bounds = qbounds(
            boot,
            (
                "delta_A",
                "delta_P",
                "delta_F",
                "delta_loss",
                "delta_gain",
                "delta_S",
                "delta_M",
                "delta_advantage",
                "delta_drift",
                "dominance",
            ),
        )
        changes = task_means[k] - task_means[j]
        loo = (changes.sum(axis=0) - changes) / (t - 1)
        output["contrasts"].append(
            dict(
                **key,
                **ds,
                **bounds,
                case=classify(ds["delta_A"], ds["delta_P"], ds["delta_F"]),
                retention_worse=int((changes[:-1, 4] > EPS).sum()),
                lower_acquisition=int((changes[:, 0] < -EPS).sum()),
                lower_endpoint=int((changes[:, 1] < -EPS).sum()),
                loo_F_min=loo[:, 4].min(),
                loo_F_max=loo[:, 4].max(),
                loo_P_min=loo[:, 1].min(),
                loo_P_max=loo[:, 1].max(),
                loo_dominance_min=(loo[:, 0] + loo[:, 4]).min(),
                loo_dominance_max=(loo[:, 0] + loo[:, 4]).max(),
            )
        )
        for i, task in enumerate(order):
            item = dict(**key, task=task, position=i + 1)
            d = dict(zip(LABELS, changes[i], strict=True))
            task_boot = paired[i][:, k, :] - paired[i][:, j, :]
            limits = qbounds(dict(zip(LABELS, task_boot.T, strict=True)), ("A", "P", "F"))
            output["by-task"].append(
                dict(
                    **item,
                    **{"delta_" + v: z for v, z in (d | limits).items()},
                    A_contribution=d["A"] / t,
                    retention_contribution=-d["F"] / t,
                    P_contribution=d["P"] / t,
                    loo_A=loo[i, 0],
                    loo_P=loo[i, 1],
                    loo_F=loo[i, 4],
                    loo_dominance=loo[i, 0] + loo[i, 4],
                    case=classify(d["A"], d["P"], d["F"]),
                )
            )
            if task in BINARY and i < t - 1:
                output["common-correct"].append(
                    dict(**item, **conditional(by_task[i][:, j], by_task[i][:, k]))
                )
    return output


def build(source, directory, n=DRAWS, *, partial=False):
    all_rows = defaultdict(list)
    panels = load_table(source)
    peaks = archived_peaks(REPORT)
    require_grid(panels, REPORT, partial=partial, publish=directory.resolve() == REPORT.resolve())
    for group, panel in sorted(panels.items()):
        for table, rows in analysis(group, panel, n, peak=peaks[group]).items():
            all_rows[table].extend(rows)
    for table, rows in all_rows.items():
        write_csv(directory / (table + ".csv"), rows)
    return all_rows


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "report")
    cli.add_argument("--preview", action="store_true")
    opt = cli.parse_args()
    for table, rows in build(opt.report / "observations.csv.gz", opt.report, partial=opt.preview).items():
        print(table, len(rows))
