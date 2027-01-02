"""Separate a two-choice ranking from the zero-threshold decision and full decoding."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import numpy as np

from experiments.order_scale.panels import read_csv, emit
from experiments.order_scale.inference import REPS, SEED
from . import BUDGETS, ROWS, CHOICE
from .evidence import TABLES
from .threshold import need, local_proofs, filter_data

KEYS = ("0000", "1100", "0011", "1111")
VIEWS = ("raw", "location", "scale")


def rnd(x):
    return round(float(x), 8)


def folds(strings):
    def key(x):
        return sha256(("switch/iso/v1/" + x).encode()).digest()

    rank = {s: i % 4 for i, s in enumerate(sorted(set(strings), key=key))}
    return np.array([rank[s] for s in strings])


def checked(y, x):
    need(
        y.ndim == 1
        and x.shape == y.shape
        and np.isfinite(x).all()
        and set(y) == {0, 1},
        "Expect labels and finite scores",
    )


def readout(y, x):
    checked(y, x)
    p = (x > 0) + 0.5 * (x == 0)
    hit = np.where(y, p, 1 - p)
    t = hit[y == 1].mean()
    f = hit[y == 0].mean()
    return dict(
        acc=rnd(100 * hit.mean()),
        balanced=rnd(50 * (t + f)),
        tpr=rnd(100 * t),
        tnr=rnd(100 * f),
        true_n=rnd(p.sum()),
        ties=int((x == 0).sum()),
    )


def calibrate(base, target, g):
    """Accept no labels. Predict for each fold with estimates fit on the other three."""
    need(
        g.ndim == 1
        and base.shape == target.shape == g.shape
        and set(g) == set(range(4)),
        "Missing fold",
    )
    need(np.isfinite([base, target]).all(), "Invalid scores")
    stats = []
    z = np.full((2, len(g)), np.nan)
    for i in range(4):
        test = g == i
        a, b = base[~test], target[~test]
        need(min(a.std(), b.std()) > 0, "No reference scale")
        mu0, mu1 = a.mean(), b.mean()
        ratio = a.std() / b.std()
        z[0, test] = target[test] - (mu1 - mu0)
        z[1, test] = (
            (target[test] - mu1) * ratio + mu0
            if not (mu0 == mu1 and ratio == 1)
            else target[test]
        )
        stats.append(
            dict(
                held=i,
                n=int(test.sum()),
                base_mean=rnd(mu0),
                target_mean=rnd(mu1),
                base_sd=rnd(a.std()),
                target_sd=rnd(b.std()),
                offset=rnd(mu1 - mu0),
                ratio=rnd(ratio),
            )
        )
    need(np.isfinite(z).all(), "Missing predictions")
    return stats, z


def pairs(y, scores):
    checked(y, scores)
    d = scores[y == 1, None] - scores[y == 0][None, :]
    return (d > 0) + 0.5 * (d == 0)


def interval(diff):
    p, q = diff.shape
    # Independently resample positive and negative questions. Both models use
    # the same resamples and the same underlying pairs.
    rng = np.random.default_rng(SEED)
    u = rng.multinomial(p, [1 / p] * p, size=REPS) / p
    v = rng.multinomial(q, [1 / q] * q, size=REPS) / q
    lo, hi = np.quantile(((u @ diff) * v).sum(1) * 100, [0.025, 0.975])
    return rnd(lo), rnd(hi)


def rank_effects(mats):
    need(
        set(mats) == {(n, k) for n in BUDGETS for k in KEYS}
        and len({np.shape(x) for x in mats.values()}) == 1,
        "Need paired outcomes",
    )
    out = []

    def add(a, b, key, x):
        lo, hi = interval(x)
        out.append(
            dict(
                from_budget=a,
                to_budget=b,
                contrast=key,
                value=rnd(x.mean() * 100),
                lo=lo,
                hi=hi,
            )
        )

    def gap(n):
        return mats[n, "1111"] - mats[n, "0000"]

    for n in BUDGETS:
        add(
            n,
            n,
            "interaction",
            mats[n, "1111"] - mats[n, "1100"] - mats[n, "0011"] + mats[n, "0000"],
        )
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        a, b = BUDGETS[i], BUDGETS[j]
        add(a, b, "change_difference", gap(b) - gap(a))
    return out


def compare(y, base, target):
    a, b = pairs(y, base), pairs(y, target)
    diff = b - a
    lo, hi = interval(diff)
    return dict(
        pairs=a.size,
        base_auc=rnd(a.mean() * 100),
        auc=rnd(b.mean() * 100),
        gain=rnd(100 * np.maximum(diff, 0).mean()),
        loss=rnd(100 * np.maximum(-diff, 0).mean()),
        auc_delta=rnd(100 * diff.mean()),
        lo=rnd(lo),
        hi=rnd(hi),
    )


def extract(folder, check):
    from .evidence import files
    from .examples import dev
    from experiments.ouro_crg_full_sft.common import read

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    root = Path(os.environ["OS_ROOT"])
    source = Path(os.environ["WORK"]) / "source"
    proofs = read_csv(folder, "proofs")
    local_proofs(proofs)
    records, ids = dev(source, CHOICE)
    g = folds([r["prompt"] for r in records])
    need(set(r["target"] for r in records) == {"True", "False"}, "Unexpected targets")
    y = np.array([int(r["target"] == "True") for r in records])
    need(y.shape == (ROWS,) and y.sum() == 139, "Wrong panel")
    out = []
    calibration = []
    matrices = {}
    for n in BUDGETS:
        data, free, receipt = files(n, CHOICE, True, local_device=True)
        spec = read(root / "switch" / str(n) / CHOICE / "chunk-0.json")["spec"]
        (proof,) = filter_data(proofs, budget=n, task=CHOICE)
        need(
            spec["ids_sha256"] == ids
            and np.array_equal(y, free["gold"])
            and all(
                proof[k] == receipt[k]
                for k in ("teacher_spec", "teacher_receipts", "free_receipts")
            ),
            "Different inputs",
        )
        scores = data["margin"].astype(float) * (2 * y[:, None] - 1)
        need(
            np.array_equal(data["choice_correct"], scores * (2 * y[:, None] - 1) > 0),
            "Invalid orientation",
        )
        for k in KEYS:
            j = int(k, 2)
            s = scores[:, j]
            matrices[n, k] = pairs(y, s)
            reference = scores[:, 0]
            meta = dict(budget=n, mask=k)
            stats, q = calibrate(reference, s, g)
            calibration.extend(dict(**meta, **r) for r in stats)
            row = dict(
                **meta,
                positive=int(y.sum()),
                negative=int((y == 0).sum()),
                free_hits=int(free["correct"][:, j].sum()),
                valid=int(free["format_valid"][:, j].sum()),
                **compare(y, reference, s),
            )
            for name, x in zip(VIEWS, (s, *q), strict=True):
                row.update(
                    {name + "_" + field: v for field, v in readout(y, x).items()}
                )
            out.append(row)
    emit(folder, "binary", out, check)
    emit(folder, "binary-folds", calibration, check)
    emit(folder, "binary-effects", rank_effects(matrices), check)


def validate(folder):
    d = read_csv(folder, "binary")
    c = read_csv(folder, "binary-folds")
    free = read_csv(folder, "free")
    masks = read_csv(folder, "all-masks")
    local_proofs(read_csv(folder, "proofs"))
    need(len(d) == 12 and len(c) == 48, "Insufficient rows")
    for n in BUDGETS:
        (a,) = filter_data(d, budget=n, mask="0000")
        for k in KEYS:
            (row,) = filter_data(d, budget=n, mask=k)
            (model,) = filter_data(free, budget=n, task=CHOICE, mask=k)
            h = filter_data(c, budget=n, mask=k)
            need(
                len(h) == 4
                and {int(r["held"]) for r in h} == set(range(4))
                and sum(int(r["n"]) for r in h) == ROWS,
                "Inconsistent folds",
            )
            for r in h:
                need(
                    abs(
                        float(r["offset"])
                        + float(r["base_mean"])
                        - float(r["target_mean"])
                    )
                    < 3e-8
                    and abs(
                        float(r["ratio"]) - float(r["base_sd"]) / float(r["target_sd"])
                    )
                    < 1e-6,
                    "Calibration parameters",
                )
            need(
                model["success"] == row["free_hits"]
                and model["valid"] == row["valid"]
                and model["true_n"] == row["positive"]
                and model["false_n"] == row["negative"],
                "Wrong free outcomes",
            )
            p, q = int(row["positive"]), int(row["negative"])
            need(
                p + q == ROWS
                and int(row["pairs"]) == p * q
                and a["auc"] == row["base_auc"],
                "Wrong class counts",
            )

            def f(label):
                return float(row[label])

            need(
                abs(f("gain") - f("loss") - f("auc_delta")) < 3e-8
                and abs(f("auc") - f("base_auc") - f("auc_delta")) < 3e-8,
                "Wrong direction",
            )
            for name in VIEWS:
                t = f(name + "_tpr")
                u = f(name + "_tnr")
                need(
                    abs(t + u - 2 * f(name + "_balanced")) < 3e-8
                    and abs((t * p + u * q) / ROWS - f(name + "_acc")) < 2e-8
                    and abs((t * p + (100 - u) * q) / 100 - f(name + "_true_n")) < 2e-8,
                    "Accuracy",
                )
                if k == "0000":
                    need(f(name + "_acc") == f("raw_acc"), "Changed reference")

            def value(metric):
                (entry,) = filter_data(masks, budget=n, task=CHOICE, metric=metric)
                return float(entry["m" + k])

            need(
                abs(
                    value("choice_correct_pct")
                    + 0.5 * value("choice_tie_pct")
                    - f("raw_acc")
                )
                < 3e-8,
                "Tie convention",
            )
    effects = read_csv(folder, "binary-effects")
    need(len(effects) == 6, "Missing paired intervals")
    z = {(int(r["budget"]), r["mask"]): float(r["auc"]) for r in d}
    expected = rank_effects({k: np.array([[v / 100]]) for k, v in z.items()})
    for a, b in zip(expected, effects, strict=True):
        need(
            all(str(a[k]) == b[k] for k in ("contrast", "from_budget", "to_budget"))
            and abs(a["value"] - float(b["value"])) < 4e-8
            and float(b["lo"]) <= float(b["hi"]),
            "Unpaired comparison",
        )
    print("verified", len(d), "rank and decision summaries,", len(c), "held-out shifts")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.from_files:
        extract(args.folder, args.check)
    validate(args.folder)
