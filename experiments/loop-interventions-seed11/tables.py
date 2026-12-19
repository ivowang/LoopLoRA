"""Build machine-readable tables from the numerical packet, using only NumPy."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from . import aggregate as a
from . import decomposition, facts
from . import statistics as s
from .schema import HERE

SCORES = {"MeetingBank": "rouge-l", "Py150": "edit_similarity", "20Minuten": "sari"}
OUT = HERE / "report"


def save_csv(path, data):
    if not data:
        raise ValueError(f"Missing rows for {path}")
    names = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def ref(cell):
    return dict(i=cell.i, k=cell.k, old=cell.tasks[0], new=cell.tasks[1])


def changes(cell, label):
    for role, field, reference, task in [
        ("old", cell.before, "zero", cell.tasks[0]), ("new", cell.after, "raw", cell.tasks[1])
    ]:
        original, current = field[reference], field[label]
        metric = SCORES.get(task, "accuracy")
        detail = s.switch(original, current, metric == "accuracy")
        delta = float(current.mean()-original.mean())
        if not np.isclose(delta, detail["up"]-detail["down"], atol=1.e-12, rtol=1.e-12):
            raise ValueError("Mismatched positive and negative switches.")
        yield ref(cell) | dict(label=label, role=role, metric=metric, reference=reference,
                               n=len(original), original_pp=float(original.mean()*100),
                               score_pp=float(current.mean()*100), delta_pp=delta*100,
                               loss_pp=100*detail["down"], recovery_pp=100*detail["up"],
                               wrong=detail["wrong"], right=detail["right"])


def new_task(cell, label):
    """Where do differences between mean reference likelihood and greedy generation arise?"""
    raw, now = cell.after["raw"], cell.after[label]
    delta = cell.new["raw"] - cell.new[label]
    first = cell.first_new["raw"] - cell.first_new[label]
    down, up = now < raw, now > raw
    valid = format_loss = None
    if cell.bench == "crg":
        flags = cell.valid[label]
        if (not np.isin(flags, [0,1]).all() or np.any(now > flags)
                or not np.isin(now, [0,1]).all() or len(flags) != len(down)):
            raise ValueError("Invalid answer counted as a correct generation.")
        valid = int(flags.sum())
        format_loss = int(np.count_nonzero(down & ~flags.astype(bool)))
    return ref(cell) | dict(label=label, n=len(raw),
           G_raw=float(np.mean(cell.new["zero"]-cell.new["raw"])),
           G_delta=float(delta.mean()), median_delta=float(np.median(delta)),
           first_delta=float(first.mean()), n_improved=int((delta>0).sum()),
           delta_pp=float((now-raw).mean()*100), down=int(down.sum()), up=int(up.sum()),
           down_with_gain=int(np.count_nonzero(down & (delta>0))), valid=valid, format_loss=format_loss)


def rounding(cell, label, control="r"):
    actual = cell.precision[label]
    for n, alt in enumerate(a.members(label+"."+control), 1):
        other = cell.precision[alt]
        if not np.isclose(other["removed"], actual["removed"], rtol=0., atol=1.e-10):
            raise ValueError("Unequal pre-fold removal.")
        yield ref(cell) | dict(label=label, control=control, repeat=n, removed=actual["removed"],
                               gram=other["gram"], fp32=max(actual["fp32"], other["fp32"]),
                               retained=actual["retained"], change=actual["change"],
                               retained_error=other["retained"]/actual["retained"]-1.,
                               change_error=other["change"]/actual["change"]-1.)


def frontier(cells, labels=None, comparisons=a.CONTRASTS, *, common=None):
    if labels is None:
        labels = list(a.HEAD)
        for label in a.DIRECTIONS:
            labels.extend([label+".r", *a.members(label+".r")])
    matches, hits, values = [], [], []
    for label in labels:
        for cell in cells:
            curve = a.gain_curve(cell, label)
            for alpha, kl, gain in zip(s.LEVELS, curve["L"].mean(0), curve["G"].mean(0), strict=True):
                values.append(ref(cell) | dict(label=label, alpha=float(alpha), L=float(kl), G=float(gain)))
    for goal in s.GOALS:
        matched = {}
        for label in labels:
            selected = [a.match(c, label, goal) for c in cells]
            matched[label] = selected
            for cell, x in zip(cells, selected, strict=True):
                loss = x["L"]
                hits.append(ref(cell) | dict(label=label, goal=goal, target=x["target"], maximum=x["maximum"],
                                             reversals=x["reversals"], alpha=x["alpha"],
                                             L=None if loss is None else float(loss.mean())))
        if common is not None:
            # Use the intersection of every proposed direction, its mean rotation and the raw curve.
            required = {label for pair in comparisons for label in pair}
            keep = [i for i in range(len(cells)) if all(matched[name][i]["L"] is not None for name in required)]
            subset = [cells[i] for i in keep]
            shared = {name: [matched[name][i] for i in keep] for name in required}
        for x, y in comparisons:
            result = a.matched_pair(cells, matched[x], matched[y])
            row = dict(goal=goal, left=x, right=y)
            matches.append(row | result)
            if common is not None:
                common.append(row | a.matched_pair(subset, shared[x], shared[y]))
    return matches, hits, values


def average(rows):
    return {key: float(np.mean([x[key] for x in rows])) for key in rows[0]}


def compare(records, cells, scheme, *, generated=False, prefix="", control="r"):
    cfg = dict(prefix=prefix, generated=generated)
    names = ["zero", *a.HEAD]
    for label in a.DIRECTIONS:
        names.extend([label+"."+control, *a.members(label+"."+control)])
    for label in names:
        rows = [a.means(a.metrics(c, label, **cfg)) for c in cells]
        if control == "c" and ".c" not in label:
            continue
        records["macro"].append(dict(scheme=scheme, label=label, n=len(rows)) | average(rows))
        for c, row in zip(cells, rows, strict=True):
            records["effects"].append(ref(c) | dict(scheme=scheme, label=label) | row)
    for x in a.DIRECTIONS:
        label = x+"."+control
        rows = [average([a.means(a.metrics(c, tag, **cfg)) for c in cells]) for tag in a.members(label)]
        for key in rows[0]:
            u = [r[key] for r in rows]
            records["rotation"].append(dict(scheme=scheme, label=x, metric=key, mean=float(np.mean(u)),
                                            sd=float(np.std(u, ddof=1)), low=min(u), high=max(u)))
        if not prefix:
            for cell in cells:
                records["rounding"].extend(dict(scheme=scheme) | r for r in rounding(cell, x, control))
    contrasts = a.CONTRASTS if control == "r" else [(x, x+".c") for x in a.DIRECTIONS]
    for x, y in contrasts:
        diffs = a.contrast(cells, x, y, **cfg)
        for key, stats in diffs.items():
            if not np.isclose(stats["avg"], stats["mean"], atol=1.e-12, rtol=1.e-12):
                raise ValueError("Question bootstrap weights differ from paired transition means.")
            records["contrasts"].append(dict(scheme=scheme, left=x, right=y, metric=key) | stats)


def cross(records, cells, stages):
    for arm in a.ARMS:
        trajectory = [cells[(i, i+1, arm)] for i in stages]
        for label in a.HEAD if arm == a.BASE else ("raw",):
            key = dict(arm=arm, label=label)
            records["cross"].append(key | a.cross_summary(trajectory, label))
            for c in trajectory:
                records["call_effects"].append(ref(c) | key | a.interference(c, label))
                if label == "raw":
                    for name in a.sign_patterns(c.depth):
                        records["signs"].append(ref(c) | key | dict(sign=name, L=float(c.kl[name].mean())))
        for second in (a.BASE, "inflora", "ours-rank8"):
            if second == arm:
                continue
            comparisons = [cells[(i, i+1, second)] for i in stages]
            left = [a.metrics(c, "raw") for c in trajectory]
            right = [a.metrics(c, "raw") for c in comparisons]
            for key in ("L", "G", "old_nll_change"):
                diff = [x[key] - y[key] for x,y in zip(left, right, strict=True)]
                records["arm_differences"].append(dict(left=arm, right=second, metric=key)
                                                   | a.paired(trajectory, diff, int(key in a.NEW)))


def geometry(records, study):
    for table in study["geometry"]:
        for field in ("modes", "angles", "exposures", "updates"):
            records[field].extend(table[field])
        lookup = {r["label"]: r for r in table["modes"] if r["subset"] == "all"}
        records["calibration"].append(table["base"] | dict(
            isotropic_ratio=lookup["tied"]["trace"]/lookup["diag"]["trace"],
            **{k: row["captured"] for k, row in lookup.items()}))
    for arm in a.ARMS:
        for label in a.DIRECTIONS:
            rows = [r for r in records["exposures"] if r["arm"] == arm and r["label"] == label
                    and r["subset"] == "all"]
            for field in ("energy", "fraction", "exposure", "enrichment", "isotropic"):
                v = [r[field] for r in rows]
                records["exposure_summary"].append(dict(arm=arm, label=label, metric=field, mean=float(np.mean(v)),
                                                         median=float(np.median(v)), low=min(v), high=max(v)))


def collect(study, cells):
    records = defaultdict(list)
    stages = range(1, len(study["audit"]["order"]))
    adjacent = [cells[i, i+1, a.BASE] for i in stages]
    ends = [cells[i, len(stages)+1, a.BASE] for i in stages]
    compare(records, adjacent, "adjacent", generated=True)
    compare(records, adjacent, "unfolded", prefix="direct.")
    if adjacent[0].model == "ouro":
        compare(records, adjacent, "coupled", control="c")
    compare(records, ends, "terminal")
    for c in adjacent:
        for name in c.before:
            records["generation"].extend(changes(c, name))
        records["new_task"].extend(new_task(c, name) for name in a.HEAD)
    records["matched"], records["hits"], records["curves"] = frontier(adjacent, common=records['matched_common'])
    cross(records, cells, stages)
    geometry(records, study)
    decomposition.collect(records,study,cells)
    for role, key in (("audit_repeats", "repeats"), ("continuity", "continuity"),
                      ("generation_continuity", "generation_continuity"), ("additivity","additivity")):
        records[role].extend(study["audit"][key])
    return records


def write(name, path=OUT, root=facts.EXPORT):
    study, cells = facts.load_group(name, root)
    records = collect(study, cells)
    destination = path / name
    destination.mkdir(exist_ok=True, parents=True)
    for table, rows in records.items():
        save_csv(destination / f"{table}.csv", rows)
    seconds = defaultdict(float)
    for cell in cells.values():
        for key, t in cell.costs.items():
            seconds[key.split(":")[0]] += t
    info = dict(group=name, audit=study["audit"], tasks=study["tasks"], packet=study["cells"],
                calibration_seconds=sum(r["seconds"] for r in study["calibration"]),
                cell_seconds=dict(seconds), tables={k: len(v) for k,v in records.items()})
    (destination / "verification.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True,
                                                               allow_nan=False)+"\n")
    print(name, info["tables"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=facts.EXPORT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--groups", nargs="+", choices=facts.GROUPS, default=facts.GROUPS)
    args = parser.parse_args()
    for group in args.groups:
        write(group, args.out, args.root)
