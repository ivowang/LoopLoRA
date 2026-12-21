"""Regrade all predictions and report matched, unmatched and sensitivity estimates.

Run with OPENBLAS_NUM_THREADS=1. Aggregate files contain no prompts or answers.
"""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from gzip import GzipFile
from io import TextIOWrapper
from math import isfinite
from time import monotonic

import numpy as np

from . import estimates as es
from .estimates import SIDES, conditional, quantiles
from . import evaluate as ev, generate as gen, probes, sensitivity
from .common import artifact, inp, op, run
from .inventory import REPORT, table
from .mechanism import PRIMARY, EXTRA, GRID, TARGET

GROUPS = ["ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg"]
EXTRA_TF = (*EXTRA, *probes.ARCHIVE)
ENERGY_NAMES = (
    "state",
    "paired",
    "diff",
    "shuffle",
    "current",
    "exact",
    "shuffle2",
    "shuffle3",
    "shuffle4",
    "arch_state",
    "arch_paired",
    "arch_diff",
    "arch_shuffle",
    "arch_current",
    "arch_exact",
)
DRAW_NAMES = ("paired", "diff", "shuffle", "current", "exact")
STATS = ("kl", "nll_gain", "anchor", "score", "change_pp", "loss_pp", "gain_pp")
CONTRASTS = (
    "old_kl",
    "old_change_pp",
    "old_loss_pp",
    "old_gain_pp",
    "recent_change_pp",
    "new_nll_gain",
    "new_change_pp",
    "new_half_change_pp",
    "new_stripped_change_pp",
)


def compact(name, rows, destination):
    """Deterministic compressed CSV for long by-projection tables."""
    path = destination / (name + ".csv.gz")
    with (
        path.open("wb") as sink,
        GzipFile(filename="", fileobj=sink, mode="wb", mtime=0) as out,
        TextIOWrapper(out, encoding="utf8") as stream,
    ):
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def plain(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return float(value) if isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def scalar(values):
    return {name: plain(x) for name, x in values.items()}


def energy_rows(index, pair, res, raw):
    """Raw means and residual/current ratios by projection and loop transition."""
    fields = {}
    for side in SIDES:
        n = index.aggregate(res, side, draws=False)
        d = index.aggregate(raw, side, draws=False)
        fields["raw_" + side] = d
        fields["res_" + side] = n
        fields["eta_" + side] = es.divide(n, d)
    fields["gap"] = fields["eta_new"] - fields["eta_old"]
    records = []
    for j, key in enumerate(pair.keys):
        _, layer, projection = key.split(".")
        for t in range(pair.depth - 1):
            records.append(
                dict(
                    layer=int(layer),
                    projection=projection.removesuffix("_proj"),
                    transition=f"{t + 1}-{t + 2}",
                )
                | scalar({name: x[j, t] for name, x in fields.items()})
            )
    return scalar({k: np.nanmean(x) for k, x in fields.items()}), records


def exposure(index, t, res, raw):
    y = index.aggregate(res, t, draws=False)
    x = index.aggregate(raw, t, draws=False)
    return dict(eta=np.nanmean(es.divide(y, x)), residual=y.mean(), raw=x.mean())


def scalars(index, values, side, mask=None):
    return {k: index.aggregate(x, side, mask, draws=False) for k, x in values.items()}


def subset(index, values, mask=None):
    return {
        side + "_" + k: value for side in SIDES for k, value in scalars(index, values, side, mask).items()
    }


def empty_like(values):
    return {k: None for k in values}


def stripped(task, rows, raw, valid, bench, scores):
    result = scores.copy()
    if bench != "trace" or not np.any(valid):
        return result
    where = np.flatnonzero(valid)
    edits = [dict(raw[j], prediction=raw[j]["prediction"].strip()) for j in where]
    result[where] = gen.native.score(task, [rows[j] for j in where], edits)[0]
    return result


def format_counts(original, edited, base, score, stripped_score):
    """Split the raw score movement by whether the normalized prediction changed."""
    n = len(original)
    if (
        not n
        or len(edited) != n
        or any(a.shape != (n,) or not np.isfinite(a).all() for a in (base, score, stripped_score))
    ):
        raise ValueError("A complete new-task panel is required.")
    same = np.array([a == b for a, b in zip(original, edited, strict=True)])
    same_strip = np.array([a.strip() == b.strip() for a, b in zip(original, edited, strict=True)])
    movement = score - base
    if not np.allclose(movement[same], 0.0, atol=1e-12):
        raise ValueError("The same prediction changed score on the same question.")
    return dict(
        questions=n,
        score=100 * score.mean(),
        stripped_score=100 * stripped_score.mean(),
        leading_or_trailing=sum(v != v.strip() for v in edited),
        same_text=int(same.sum()),
        same_stripped=int(same_strip.sum()),
        boundary_changes=int((same_strip & ~same).sum()),
        same_stripped_gain_pp=100 * movement[same_strip].sum() / n,
        other_gain_pp=100 * movement[~same_strip].sum() / n,
    )


class Report:
    def __init__(self, group):
        self.group = group
        self.m, self.b = group.split("-")
        self.order = inp.order(self.m, self.b)
        self.out = defaultdict(list)
        self.coverage = defaultdict(set)
        self.matched = {}
        self.eta = {}
        self.extras = {}
        self.online = []
        self.proof = gen.guard(self.m, self.b)
        inp.require_digest(REPORT / "preflight" / (group + ".json"), self.proof[0])
        with (REPORT / f"inventory-{self.m}.csv").open() as f:
            self.inventory = {int(x["i"]): x for x in csv.DictReader(f) if x["bench"] == self.b}
        if set(self.inventory) != set(range(1, len(self.order))):
            raise ValueError("Missing direction inventory.")

    def emit(self, table_name, **values):
        self.out[table_name].append(self.key | scalar(values))

    def initialize(self, i):
        pair = op.Pair(self.m, self.b, i, i + 1)
        path = artifact(self.m, self.b, i)
        self.key = dict(group=self.group, i=i, recent=pair.order[i - 1], new=pair.order[i])
        self.path = path
        self.pair = pair
        inv = self.inventory[i]
        inp.require_digest(path / "history.json", inv["history_sha256"])
        inp.require_digest(path / "probes.json", inv["probes_sha256"])
        inp.require_digest(path / "probes.pt", inv["factors_sha256"])
        self.rows, self.fold, self.identity = gen.inputs(pair, path)
        anchor = inp.read(path / "anchor.json")
        with np.load(path / "anchor.npz") as a:
            self.base_nll = a["nll"]
            self.task = a["task"]
        self.idx = es.Design(self.b, anchor["tasks"], anchor["ids"], self.task)
        self.new = self.idx.idx[-1]
        self.ntask = pair.order[i]
        self.nrows = {self.ntask: self.rows[self.ntask]}
        self.digest = inp.sha(path / "anchor.json")
        self.signal = {}
        self.coverage[i] = set()

    def energies(self):
        i = self.pair.i
        with np.load(self.path / "activation.npz") as f:
            if set(f.files) != {"positions", *ENERGY_NAMES} or f["positions"].min() < 1:
                raise ValueError("Wrong energy masks or condition set.")
            arrays = {k: np.array(f[k], dtype=np.float64) for k in ENERGY_NAMES}
            positions = f["positions"]
        for region, label in enumerate(("prompt", "answer")):
            for name in ENERGY_NAMES:
                denominator = "arch_state" if name.startswith("arch_") else "state"
                raw = arrays[denominator][:, region]
                residual = arrays[name][:, region]
                if not np.isfinite(residual).all() or residual.min() < 0:
                    raise ValueError("Invalid residual energies.")
                record, details = energy_rows(self.idx, self.pair, residual, raw)
                tag = dict(region=label, arm=name)
                self.emit("energy", **tag, **record)
                for item in details:
                    self.emit("layer", **tag, **item)
                for t, task in enumerate(self.idx.tasks):
                    self.emit(
                        "age",
                        **tag,
                        task=task,
                        age=i - 1 - t if t < i else None,
                        side="old" if t < i else "new",
                        positions=int(positions[self.idx.idx[t], region].sum()),
                        **exposure(self.idx, t, residual, raw),
                    )
                if name in DRAW_NAMES:
                    old, new = self.idx.retention(residual, raw)
                    if not np.allclose([old[0], new[0]], [record["eta_old"], record["eta_new"]]):
                        raise ValueError("Bootstrap point differs from the ordinary energy average.")
                    self.eta[label, i, name] = dict(old=old, new=new, gap=new - old)
                    if label == "answer":
                        for key in ("eta_old", "eta_new", "gap"):
                            self.signal[f"energy/{name}_{key}"] = record[key]

    def read_scores(self, arm):
        sig = gen.generation_id(self.path, arm, self.identity, self.proof)
        score = gen.validated(self.path, arm, sig, self.rows, self.fold)
        alt = sensitivity.signature(self.path, arm, sig)
        half = sensitivity.verified(self.path, arm, alt, self.nrows, self.fold[self.new])
        primary = inp.read(self.path / "predictions" / (arm + ".json"))
        new_items = [primary[k] for k in self.new]
        other = inp.read(self.path / "predictions" / ("half-" + arm + ".json"))
        if not np.array_equal(np.isnan(half), np.isnan(score[self.new])):
            raise ValueError("Resampled generation coverage differs.")
        changed = np.array(
            [
                float(x["prediction"] != y["prediction"]) if x is not None else np.nan
                for x, y in zip(new_items, other, strict=True)
            ]
        )
        normalized = stripped(
            self.ntask, self.rows[self.ntask], new_items, np.isfinite(half), self.b, score[self.new]
        )
        if self.b == "trace" and np.isfinite(half).all():
            texts = [v["prediction"] for v in new_items]
            if arm == "zero":
                self.format_base = (texts, score[self.new])
            origin, base = self.format_base
            self.emit("format", arm=arm, **format_counts(origin, texts, base, score[self.new], normalized))
        main = inp.read(self.path / f"gen-{arm}.json")
        small = inp.read(self.path / f"half-{arm}.json")
        self.emit(
            "receipts",
            arm=arm,
            n_anchor=len(score),
            n_generated=int(np.isfinite(score).sum()),
            n_old=int(np.isfinite(score[: self.new[0]]).sum()),
            n_new=int(np.isfinite(half).sum()),
            num_length_stops=sum(1 for r in primary if r is not None and r["finish_reason"] == "length"),
            seconds=main["seconds"],
            half_seconds=small["seconds"],
            anchor=self.digest,
            main=inp.sha(self.path / f"gen-{arm}.json"),
            half=inp.sha(self.path / f"half-{arm}.json"),
            predictions=main["raw"],
            half_predictions=small["raw"],
        )
        return dict(primary=score, half=half, changed=changed, stripped=normalized)

    def grid(self, name):
        path = self.path / f"tf-{name}.json"
        rec = ev.saved(path, self.identity)
        if rec["anchor"] != self.digest or rec["name"] != name:
            raise ValueError("Inconsistent anchor for teacher forcing.")
        with np.load(path.with_suffix(".npz")) as f:
            a = {k: f[k] for k in f.files}
        grid = GRID if name in PRIMARY else (0.0, 1.0)
        if (
            tuple(rec["grid"]) != grid
            or a["kl"].shape != (len(grid), len(self.task))
            or a["gain"].shape != a["kl"].shape
        ):
            raise ValueError("Incorrect grid.")
        if (
            np.any(a["kl"] < -1e-11)
            or not np.isfinite(a["kl"]).all()
            or not np.isfinite(a["gain"]).all()
            or np.any(a["kl"][0])
            or np.any(a["gain"][0])
        ):
            raise ValueError("Non-finite or mismatched anchor.")
        self.emit("timing", arm=name, seconds=rec["seconds"], sha256=inp.sha(path), arrays=rec["arrays"])
        for j, x in enumerate(grid):
            metrics = subset(self.idx, dict(kl=a["kl"][j], nll_gain=a["gain"][j]))
            self.emit("grid", arm=name, alpha=x, **metrics)
        if name not in PRIMARY:
            return
        gen.replay(self.task, self.fold, rec, a)
        for m in rec["matches"]:
            if m["alpha"] not in GRID:
                continue
            j = GRID.index(m["alpha"])
            idx = self.fold == m["fold"]
            for column in ("kl", "gain"):
                if not np.array_equal(a[column][j, idx], a["held_" + column][idx]):
                    raise ValueError("A selected grid endpoint did not reproduce its held fold.")
        for target in (0.005, 0.02):
            inter = es.interpolate(a["kl"], a["gain"], self.task, self.fold, target)
            ok = np.isfinite(inter["alpha"])
            values = dict(kl=inter["kl"], nll_gain=inter["gain"])
            metrics = subset(self.idx, values) if ok.all() else {k: None for k in metrics}
            self.emit(
                "secondary",
                arm=name,
                target=target,
                matched_folds=int(ok.sum()),
                mean_alpha=inter["alpha"].mean(),
                **metrics,
            )
            if ok.all():
                self.extras[target, self.pair.i, name] = dict(
                    old_kl=self.idx.aggregate(inter["kl"], "old"),
                    new_nll_gain=self.idx.aggregate(inter["gain"], "new"),
                )
        return rec, a

    def panel(self, arm, base, point, rec, arrays):
        index, i = self.idx, self.pair.i
        vals = es.effects(base["primary"], point["primary"], arrays["held_kl"], arrays["held_gain"])
        keep = np.isfinite(vals["kl"])
        matches = rec["matches"]
        ok = np.array([m["alpha"] is not None for m in matches])
        if not np.array_equal(keep, ok[self.fold]):
            raise ValueError("Inconsistent held panel.")
        for m in matches:
            f = m["fold"]
            subset_mask = self.fold == f
            stats = (
                subset(index, vals, subset_mask)
                if ok[f]
                else {s + "_" + k: None for s in SIDES for k in vals}
            )
            self.emit(
                "folds",
                arm=arm,
                fold=f,
                alpha=m["alpha"],
                calibrated=m.get("achieved"),
                calibration_abs_error=abs(m["achieved"] - TARGET) if ok[f] else None,
                trials=len(m["trials"]),
                nonmonotone=int(m["nonmonotone"]),
                peak_old_kl=max(m["curve"]),
                new_questions=int(sum(subset_mask[self.new])),
                old_questions=int(sum(subset_mask) - sum(subset_mask[self.new])),
                **stats,
            )
        tag = dict(
            arm=arm,
            matched_folds=int(ok.sum()),
            complete=int(ok.all()),
            nonmonotone=sum(int(m["nonmonotone"]) for m in matches),
        )
        self.signal["coverage/" + arm] = int(ok.sum())
        measures = {k + "_" + f: None for k in SIDES for f in STATS}
        measures.update(
            new_half_score=None,
            new_half_change_pp=None,
            new_stripped_change_pp=None,
            new_text_changed_pct=None,
            score_move_from_rebatch_pp=None,
        )
        if ok.all():
            self.coverage[i].add(arm)
            result = conditional(index, vals, point["half"])
            w = index.weights[-1]
            result["new_half_change_pp"] = w @ ((point["half"] - base["half"]) * 100)
            result["new_stripped_change_pp"] = w @ ((point["stripped"] - base["stripped"]) * 100)
            result["new_text_changed_pct"] = w @ (100 * point["changed"])
            result["score_move_from_rebatch_pp"] = result["new_half_score"] - result["new_score"]
            self.matched[i, arm] = result
            if set(result) != set(measures):
                raise ValueError("Metrics mismatch.")
            measures = {k: x[0] for k, x in result.items()}
            for k in ("old_kl", "new_nll_gain", "new_change_pp", "old_change_pp"):
                self.signal[f"{arm}/{k}"] = measures[k]
        self.emit(
            "switches",
            **tag,
            mean_alpha=np.mean([m["alpha"] for m in matches]) if ok.all() else None,
            calibrated=np.mean([m["achieved"] for m in matches]) if ok.all() else None,
            **measures,
        )
        # Per-task rows include partial-fold availability, but changes are
        # presented only for complete switches to preserve task denominators.
        for t, task in enumerate(self.idx.tasks):
            v = scalars(index, vals, t) if ok.all() else {k: None for k in vals}
            self.emit(
                "tasks",
                **tag,
                side="new" if t == i else "old",
                task=task,
                age=None if t == i else i - 1 - t,
                **v,
            )

    def score(self):
        i = self.pair.i
        base = self.read_scores("zero")
        if not np.isfinite(base["primary"]).all() or not np.isfinite(base["half"]).all():
            raise ValueError("Incomplete zero-dose scores.")
        for j, task in enumerate(self.idx.tasks):
            indices = self.idx.idx[j]
            self.emit(
                "anchors",
                side="new" if j == i else "old",
                age=None if j == i else i - 1 - j,
                task=task,
                questions=len(indices),
                positive=int((base["primary"][indices] > 0).sum()),
                score=base["primary"][indices].mean() * 100,
                nll=self.base_nll[indices].mean(),
                half_score=base["half"].mean() * 100 if i == j else None,
                text_changed_pct=base["changed"].mean() * 100 if i == j else None,
            )
        for name in PRIMARY:
            rec, arrays = self.grid(name)
            point = self.read_scores(name)
            self.panel(name, base, point, rec, arrays)
        for name in EXTRA_TF:
            self.grid(name)
        row = scalar(self.signal)
        if any(x is None for x in row.values()):
            raise ValueError("Unexpected empty online value.")
        self.online.append(row)

    def energy_summary(self):
        for label in ("prompt", "answer"):
            for name in DRAW_NAMES:
                for key in ("old", "new", "gap"):
                    ys = [self.eta[label, i, name][key] for i in self.coverage]
                    self.out["energy_summary"].append(
                        dict(group=self.group, region=label, arm=name, metric=key, n=len(ys), **quantiles(ys))
                    )
            for name in ("diff", "shuffle", "current", "exact"):
                for key in ("old", "new", "gap"):
                    ys = [
                        self.eta[label, i, "paired"][key] - self.eta[label, i, name][key]
                        for i in self.coverage
                    ]
                    self.out["energy_summary"].append(
                        dict(
                            group=self.group,
                            region=label,
                            arm="paired-" + name,
                            metric=key,
                            n=len(ys),
                            **quantiles(ys),
                        )
                    )

    def comparisons(self):
        switches = sorted(self.coverage)
        for scope in es.SCOPES:
            for control in es.FOILS:
                selected = es.paired_indices(self.coverage, control, scope)
                self.compare(scope, control, selected, self.matched, TARGET, CONTRASTS)
                for target in (0.005, 0.02):
                    pool = {(i, arm): x for (t, i, arm), x in self.extras.items() if t == target}
                    available = {i: {a for a in PRIMARY if (i, a) in pool} for i in switches}
                    chosen = es.paired_indices(available, control, scope)
                    self.compare(scope, control, chosen, pool, target, ("old_kl", "new_nll_gain"))
        for name in PRIMARY:
            for mode in ("available", "core"):
                selected = [
                    i
                    for i in switches
                    if name in self.coverage[i] and (mode == "available" or set(es.CORE) <= self.coverage[i])
                ]

                def value(k):
                    return np.mean([self.matched[i, name][k][0] for i in selected]) if selected else None

                fields = [side + "_" + metric for side in SIDES for metric in STATS]
                fields.extend(
                    [
                        "new_half_score",
                        "new_half_change_pp",
                        "new_stripped_change_pp",
                        "new_text_changed_pct",
                        "score_move_from_rebatch_pp",
                    ]
                )
                self.out["arms"].append(
                    dict(
                        group=self.group,
                        scope=mode,
                        arm=name,
                        n=len(selected),
                        total=len(switches),
                        switches=" ".join(map(str, selected)),
                        **{k: value(k) for k in fields},
                    )
                )

    def compare(self, scope, foil, selected, pool, target, metrics):
        tag = dict(group=self.group, scope=scope, foil=foil, target=target)
        for key in metrics:
            treatment = [pool[i, "paired"][key] for i in selected]
            control = [pool[i, foil][key] for i in selected]
            diffs = [x - y for x, y in zip(treatment, control, strict=True)]
            point = np.asarray([x[0] for x in diffs])
            tol = 1e-10
            self.out["contrasts"].append(
                tag
                | dict(
                    metric=key,
                    n=len(selected),
                    total=len(self.coverage),
                    larger=int(sum(point > tol)),
                    smaller=int(sum(point < -tol)),
                    ties=int(sum(np.abs(point) <= tol)),
                    switches=" ".join(map(str, selected)),
                    treatment=np.mean([x[0] for x in treatment]) if selected else None,
                    control=np.mean([x[0] for x in control]) if selected else None,
                    **quantiles(diffs),
                )
            )
            if target != TARGET:
                continue
            for j, i in enumerate(selected):
                self.out["paired"].append(
                    tag
                    | dict(
                        metric=key,
                        i=i,
                        new=self.order[i],
                        treatment=treatment[j][0],
                        control=control[j][0],
                        diff=point[j],
                        leave_out=np.delete(point, j).mean() if len(point) > 1 else None,
                    )
                )

    def collect(self):
        for i in range(1, len(self.order)):
            start = monotonic()
            self.initialize(i)
            self.energies()
            self.score()
            print(
                self.group,
                i,
                "coverage",
                len(self.coverage[i]),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
        self.energy_summary()
        self.comparisons()


def export(groups, destination):
    collected = defaultdict(list)
    online = {}
    for group in groups:
        report = Report(group)
        report.collect()
        for name, rows in report.out.items():
            collected[name].extend(rows)
        online[group] = report.online
    destination.mkdir(exist_ok=True, parents=True)
    for name, rows in collected.items():
        if name == "layer":
            compact(name, rows, destination)
        elif rows:
            table(destination / (name + ".csv"), rows)
    run.write_json(destination / "metrics.json", online)
    print("Complete:", len(collected["switches"]), "switch × arm estimates", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--group", choices=GROUPS)
    args = cli.parse_args()
    if args.group:
        export([args.group], REPORT / "partial" / args.group)
    else:
        export(GROUPS, REPORT)


if __name__ == "__main__":
    main()
