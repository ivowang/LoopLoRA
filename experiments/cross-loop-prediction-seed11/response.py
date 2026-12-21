"""Separate originally bracketed, strictly positive, and near-zero comparisons.

All quantities, including the paired uncertainty, use only anonymous question
scores and the old-side calibration data committed with the study.
"""

from argparse import ArgumentParser
import numpy as np
import pandas as pd

from . import estimates as es
from .portable import ARMS, GROUPS, REPORT
from .estimates import conditional, quantiles


METRICS = (
    "old_kl",
    "old_change_pp",
    "old_loss_pp",
    "old_gain_pp",
    "recent_change_pp",
    "new_change_pp",
    "new_nll_gain",
    "new_half_change_pp",
)
TARGET = 0.01
TOL = 0.025 * TARGET


def fold_values(df, i):
    x = df[df.i == i].set_index(["arm", "fold"])
    order = pd.MultiIndex.from_product([ARMS, range(4)], names=["arm", "fold"])
    if len(x) != len(order) or set(x.index) != set(order):
        raise ValueError("Incomplete amplitude matrix.")
    return {
        k: x[k].reindex(order).to_numpy(dtype=float).reshape(len(ARMS), 4) for k in ("alpha", "calibrated")
    }


def switch(bench, tasks, d, draws=es.DRAWS):
    task, fold, rank = d["task"], d["fold"], d["rank"]
    n = task == task.max()
    if not np.array_equal(rank % 4, fold) or len(tasks) != int(task.max()) + 1:
        raise ValueError("Inconsistent fold or task list.")
    index = es.Design(bench, tasks, rank, task, draws=draws)
    out = {}
    for j, arm in enumerate(ARMS):
        a, k = d["alpha"][j], d["calibrated"][j]
        if np.isinf(a).any() or not np.array_equal(np.isfinite(a), np.isfinite(k)) or (a < 0).any():
            raise ValueError("Invalid scale selection.")
        kl = d["held_kl"][j]
        gain = d["held_gain"][j]
        score = d["gen"][j + 1]
        half = d["half"][j + 1]
        obs = es.effects(d["gen"][0], score, kl, gain)
        mask = np.isfinite(a[fold])
        if not np.array_equal(mask, np.isfinite(score)) or not np.array_equal(mask[n], np.isfinite(half)):
            raise ValueError("Wrong prompt set in a generation path.")
        zero = a[fold] == 0
        if (
            np.any(kl[zero])
            or np.any(gain[zero])
            or not np.array_equal(score[zero], d["gen"][0, zero])
            or not np.array_equal(half[zero[n]], d["half"][0, zero[n]])
        ):
            raise ValueError("Zero endpoint does not agree with the corresponding base.")
        err = np.abs(k[np.isfinite(k)] - TARGET)
        row = dict(
            positive_folds=int(sum(a > 0)),
            zero_folds=int(sum(a == 0)),
            unreachable_folds=int(np.isnan(a).sum()),
            within_band=int(sum(err <= TOL)),
            calibration_mae=err.mean() if err.size else None,
            old_responded=None,
            new_responded=None,
            held_mae=None,
            **{key: None for key in METRICS},
        )
        result = None
        if mask.all():
            result = conditional(index, obs, half)
            result["new_half_change_pp"] = index.weights[-1] @ ((half - d["half"][0]) * 100)
            for side in ("old", "new"):
                row[side + "_responded"] = index.aggregate((kl > 1.0e-12).astype(float), side, draws=False)
            row["held_mae"] = np.mean(
                [abs(index.aggregate(kl, "old", fold == f, draws=False) - TARGET) for f in range(4)]
            )
            row.update({k: result[k][0] for k in METRICS})
        out[arm] = row, result
    return out


def pick(switches, foil, positive):
    names = ("paired", foil)
    return [
        i
        for i, d in switches.items()
        if all(d[a][1] is not None and (not positive or d[a][0]["positive_folds"] == 4) for a in names)
    ]


def summarize(group, regime, switches):
    for foil in es.FOILS:
        for positive in [False, True]:
            ix = pick(switches, foil, positive)
            data = [(switches[i]["paired"][1], switches[i][foil][1]) for i in ix]
            for key in METRICS:
                effects = [x[key] - y[key] for x, y in data]
                pt = np.asarray([y[0] for y in effects])
                yield dict(
                    group=group,
                    regime=regime,
                    condition="positive" if positive else "original",
                    foil=foil,
                    metric=key,
                    n=len(ix),
                    total=len(switches),
                    switches=" ".join(map(str, ix)),
                    treatment=np.mean([x[key][0] for x, _ in data]) if ix else None,
                    control=np.mean([y[key][0] for _, y in data]) if ix else None,
                    larger=int(sum(pt > 1e-10)),
                    smaller=int(sum(pt < -1e-10)),
                    ties=int(sum(abs(pt) <= 1e-10)),
                    **quantiles(effects),
                )


def validate_original(comparisons, root):
    main = pd.read_csv(root / "contrasts.csv", dtype={"switches": str})
    main = main[(main.scope == "pair") & (main.target == 0.01) & main.metric.isin(METRICS)]
    alt = comparisons[(comparisons.regime == "primary") & (comparisons.condition == "original")]
    fields = ["group", "foil", "metric"]
    a, b = [x.set_index(fields).sort_index() for x in (main, alt)]
    if not a.index.equals(b.index) or not a.switches.fillna("").equals(b.switches.fillna("")):
        raise ValueError("Different switch allocation in the original comparison.")
    cols = [
        "n",
        "control",
        "treatment",
        "mean",
        "lo",
        "hi",
        "leave_min",
        "leave_max",
        "larger",
        "smaller",
        "ties",
    ]
    if not np.allclose(a[cols], b[cols], rtol=1.0e-10, atol=1.0e-10, equal_nan=True):
        raise ValueError("Primary comparisons did not reproduce.")


def run(root=REPORT, supplement=True):
    ext = root / "resolution"
    originals = pd.read_csv(root / "folds.csv")
    if supplement:
        fine = pd.read_csv(ext / "folds.csv")
        needed = set(
            zip(originals.loc[originals.alpha == 0, "group"], originals.loc[originals.alpha == 0, "i"])
        )
        if set(zip(fine.group, fine.i)) != needed:
            raise ValueError("Mismatch between triggered and measured switches.")
    results, paired = [], []
    for group in GROUPS:
        df = originals[originals.group == group]
        main, alternative = {}, {}
        with np.load(root / "per-question" / (group + ".npz"), allow_pickle=False) as panel:
            order = panel["order"].tolist()
            if tuple(panel["arms"]) != ARMS:
                raise ValueError("Mismatched order of rules.")
            for i in range(1, len(order)):
                bench = group.split("-")[-1]
                d = {
                    k: panel[f"i{i}_{k}"]
                    for k in ("task", "fold", "rank", "held_kl", "held_gain", "gen", "half")
                }
                main[i] = switch(bench, order[: i + 1], d | fold_values(df, i))
                if supplement and (group, i) in needed:
                    with np.load(ext / f"{group}-{i:02d}.npz", allow_pickle=False) as updated:
                        if tuple(updated["arms"]) != ARMS:
                            raise ValueError("Inconsistent sensitivity archive.")
                        for k in ("task", "fold", "rank"):
                            if not np.array_equal(d[k], updated[k]):
                                raise ValueError("The supplement used a different prompt set.")
                        special = {k: updated[k] for k in d}
                    alternative[i] = switch(
                        bench, order[: i + 1], special | fold_values(fine[fine.group == group], i)
                    )
                else:
                    alternative[i] = main[i]
        modes = [("primary", main)]
        if supplement:
            modes.append(("expanded", alternative))
        for tag, estimates in modes:
            paired.extend(summarize(group, tag, estimates))
            for i, measure in estimates.items():
                for arm, (row, _) in measure.items():
                    results.append(dict(group=group, regime=tag, i=i, new=order[i], arm=arm, **row))
    comparisons = pd.DataFrame(paired)
    validate_original(comparisons, root)
    pd.DataFrame(results).to_csv(root / "response.csv", index=False)
    comparisons.to_csv(root / "response_contrasts.csv", index=False)
    keep = (comparisons.foil == "state") & (comparisons.metric == "new_change_pp")
    print(
        comparisons.loc[keep, ["group", "regime", "condition", "n", "mean", "lo", "hi"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--primary-only", action="store_true")
    run(supplement=not cli.parse_args().primary_only)
