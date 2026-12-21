"""Cross-check all aggregate denominators, response counts, and signs without a model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
GROUPS = ("ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg")
PRIMARY = ("all", "state", "diff", "shuffle", "paired", "current")
CORE = ("state", "diff", "shuffle", "paired")
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 1.0, 2.0)
TARGET = 0.01


def require(ok, error="inconsistent summary tables"):
    if not ok:
        raise ValueError(error)


def equal(x, y):
    require(np.allclose(x, y, atol=1e-10, rtol=1e-10), "Incompatible aggregates.")


def scores(df, prefix=""):
    f = df[[prefix + name for name in ("anchor", "score", "change_pp", "loss_pp", "gain_pp")]]
    require(np.isfinite(f).all().all(), "Gap in a scored panel.")
    a, b, c, loss, g = f.to_numpy().T
    require(np.all((a >= 0) & (a <= 100) & (b >= 0) & (b <= 100) & (loss >= 0) & (g >= 0)))
    equal(b - a, c)
    equal(g - loss, c)
    require(np.all(loss <= a + 1e-9) and np.all(g <= 100 - a + 1e-9))


def alignment(folds, switches, receipts):
    """Confirm all counts against fold-level reachability, even for incomplete panels."""
    keys = ["i", "arm"]
    require(not folds.duplicated(keys + ["fold"]).any())
    require(not switches.duplicated(keys).any() and not receipts.duplicated(keys).any())
    sw = switches.set_index(keys)
    rc = receipts.set_index(keys)
    require(set(sw.index) == set(rc.index) == set(folds.groupby(keys).groups))
    counts = np.zeros(4, dtype=int)
    for index, fr in folds.groupby(keys):
        require(sorted(fr.fold) == [0, 1, 2, 3])
        valid = fr.alpha.notna()
        require((valid == fr.calibrated.notna()).all() and (valid == fr.old_kl.notna()).all())
        require((valid == (fr.peak_old_kl >= TARGET)).all())
        require(((fr.trials > 0) == valid).all() and fr.trials.between(0, 5).all())
        require(fr.loc[valid, "alpha"].between(0.0, 2.0).all())
        s, r = sw.loc[index], rc.loc[index]
        require(int(valid.sum()) == s.matched_folds and int(valid.all()) == s.complete)
        require(bool(valid.all()) == (pd.notna(s.old_kl)) == (pd.notna(s.new_change_pp)))
        old = int(fr.loc[valid, "old_questions"].sum())
        new = int(fr.loc[valid, "new_questions"].sum())
        require((old, new, old + new) == (r.n_old, r.n_new, r.n_generated))
        counts += np.asarray([valid.sum(), valid.all(), old, new], dtype=int)
    return tuple(map(int, counts))


def cost_difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all())
    if not len(a):
        return dict(signed=None, absolute=None, max_absolute=None)
    d = a - b
    return dict(signed=float(d.mean()), absolute=float(abs(d).mean()), max_absolute=float(abs(d).max()))


def aggregate_costs(switches, contrasts):
    """Signed KL differences can hide cancellation. Always show mean absolute pair gaps."""
    out = []
    for _, r in contrasts.loc[(contrasts.metric == "old_kl") & (contrasts.target == TARGET)].iterrows():
        df = switches[switches.complete == 1].pivot(index="i", columns="arm", values="old_kl")
        methods = set(CORE if r.scope == "core" else ()) | {r.foil, "paired"}
        sel = df.reindex(columns=sorted(methods)).dropna()
        expected = " ".join(map(str, sel.index))
        require(len(sel) == r.n and expected == (r.switches if pd.notna(r.switches) else ""))
        data = cost_difference(sel.paired, sel[r.foil])
        if r.n:
            equal(
                [sel.paired.mean(), sel[r.foil].mean(), data["signed"]], [r.treatment, r.control, r["mean"]]
            )
        out.append(dict(group=r.group, scope=r.scope, foil=r.foil, n=int(r.n), **data))
    return out


def group_check(group, frames, root):
    m, b = group.split("-")
    n, old, new = (7, 3410, 809) if b == "trace" else (9, 5760, 1152)
    f = {k: v[v.group == group].copy() for k, v in frames.items()}
    fold, anchor, sw, rc, arm, grid = (
        f[k] for k in ("folds", "anchors", "switches", "receipts", "arms", "grid")
    )
    require(set(sw.arm) == set(PRIMARY) and set(sw.i) == set(range(1, n + 1)))
    require(len(sw) == 6 * n and len(rc) == 7 * n and len(fold) == 24 * n)
    require(len(f["grid"]) == n * (6 * len(GRID) + 2 * 11) and len(f["timing"]) == 17 * n)
    require(len(f["energy"]) == n * 30 and len(f["energy_summary"]) == 54)
    require(len(f["secondary"]) == 12 * n and len(f["contrasts"]) == 130)
    require(len(arm) == 12 and len(anchor) == n * (n + 3) // 2)
    require(len(f["layer"]) == n * 30 * (48 * 3 if m == "ouro" else 24 * 2))
    require(set(anchor.side) == {"old", "new"} and not anchor.duplicated(["i", "task"]).any())
    require(anchor.groupby("side").questions.sum().to_dict() == {"old": old, "new": new})
    require((anchor.groupby("i").size().to_numpy() == np.arange(2, n + 2)).all())
    require((anchor[anchor.side == "old"].groupby("i").age.min() == 0).all())
    require(len(f["tasks"]) == 6 * len(anchor) and not grid.duplicated(["arm", "i", "alpha"]).any())
    for (_, name), sub in grid.groupby(["i", "arm"]):
        require(tuple(sorted(sub.alpha)) == (GRID if name in PRIMARY else (0.0, 1.0)))
        equal(sub.loc[sub.alpha == 0, ["old_kl", "new_nll_gain"]], 0)
    require((rc.n_generated <= rc.n_anchor).all() and (rc.num_length_stops <= rc.n_generated).all())
    zero = rc[rc.arm == "zero"]
    require(len(zero) == n and zero.n_old.sum() == old and zero.n_new.sum() == new)
    require((zero.n_generated == zero.n_anchor).all())
    for col in ["anchor", "main", "half", "predictions", "half_predictions"]:
        require(rc[col].str.fullmatch("[a-f0-9]{64}").all())
    require((rc.groupby("i").anchor.nunique() == 1).all())
    matched, complete, generated_old, generated_new = alignment(fold, sw, rc[rc.arm != "zero"])
    for side in ("old", "recent", "new"):
        scores(sw[sw.complete == 1], side + "_")
        scores(fold[fold.alpha.notna()], side + "_")
        scores(arm[arm.n > 0], side + "_")
    tk = f["tasks"]
    scores(tk[tk.complete == 1])
    require(tk.loc[tk.complete == 0, "score"].isna().all())
    for side, row in (
        ("old", tk.side == "old"),
        ("new", tk.side == "new"),
        ("recent", (tk.side == "old") & (tk.age == 0)),
    ):
        obs = tk[row & (tk.complete == 1)].groupby(["i", "arm"])
        z = sw[sw.complete == 1].set_index(["i", "arm"]).sort_index()
        for key in ("anchor", "score", "change_pp", "loss_pp", "gain_pp", "kl", "nll_gain"):
            equal(obs[key].mean().reindex(z.index), z[side + "_" + key])
    eta = f["energy"]
    detail = f["layer"]
    require(not detail.duplicated(["i", "region", "arm", "layer", "projection", "transition"]).any())
    for side in ("old", "recent", "new"):
        equal(detail["eta_" + side], detail["res_" + side] / detail["raw_" + side])
        equal(eta.loc[eta.arm == "state", "eta_" + side], 1)
    equal(eta.gap, eta.eta_new - eta.eta_old)
    keys = ["i", "region", "arm"]
    equal(eta.set_index(keys).sort_index().gap, detail.groupby(keys).gap.mean())
    inv = pd.read_csv(root / f"inventory-{m}.csv")
    inv = inv[inv.bench == b]
    require(len(inv) == n and (inv.train_examples == 128).all() and (inv.calibration_examples == 128).all())
    require((inv.unshuffled_fraction == 0).all() and (inv.scale_error_max < 2e-6).all())
    require((inv.layers == (24 if m == "ouro" else 12)).all())
    valid = fold[fold.alpha.notna()]
    row = dict(
        switches=n,
        old_questions=old,
        new_questions=new,
        curves=6 * n,
        tf_records=17 * n,
        complete_curves=complete,
        valid_folds=matched,
        folds=len(fold),
        nonmonotone_folds=int(fold.nonmonotone.sum()),
        trials=int(fold.trials.sum()),
        endpoint_zero=int((fold.alpha == 0).sum()),
        median_calibration_error=float(valid.calibration_abs_error.median()),
        median_held_error=float((valid.old_kl - TARGET).abs().median()),
        main_anchor=old + new,
        main_interventions=generated_old + generated_new,
        half_anchor=new,
        half_interventions=generated_new,
        length_stops=int(rc.num_length_stops.sum()),
        total_answers=int(rc.n_generated.sum() + rc.n_new.sum()),
        history_seconds=float(inv.history_s.sum()),
        probe_seconds=float(inv.probes_s.sum()),
        curve_seconds=float(f["timing"].seconds.sum()),
        generation_seconds=float(rc.seconds.sum()),
        half_seconds=float(rc.half_seconds.sum()),
    )
    return row, aggregate_costs(sw, f["contrasts"])


def run(root=REPORT):
    names = "folds anchors switches receipts arms grid timing energy energy_summary secondary layer contrasts tasks".split()
    frames = {
        k: pd.read_csv(root / (k + (".csv.gz" if k == "layer" else ".csv")), dtype={"switches": str})
        for k in names
    }
    results = {}
    costs = []
    for group in GROUPS:
        data, pairs = group_check(group, frames, root)
        results[group] = data
        costs.extend(pairs)
    require(len(costs) == 40)
    require(sum(r["main_anchor"] for r in results.values()) == 22262)
    (root / "audit.json").write_text(json.dumps(results, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(costs).to_csv(root / "pair_costs.csv", index=False)
    print("Checked actual responses and held scores for all four groups.")


if __name__ == "__main__":
    run()
