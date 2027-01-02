"""Disjoint letter contributions and prediction with a held-out subject and training seed."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import numpy as np

from . import panels
from .design import SEEDS, FULL, ORDERS
from .panels import OBJECTIVES, ARC, MMLU, PUBLIC, BUDGETS, emit, ref
from .transfer import CONTRASTS
from .inference import point_ci, percent

MODELS = ("zero", "history", "frequency", "labelled")
REVIEW = panels.DOC / "review-211" / "tables"


def pieces(y, z, a, b, gold):
    """A first-position answer can be the correct or the losing choice, never both."""
    y, z, a, b, gold = map(np.asarray, (y, z, a, b, gold))
    if not (
        all(p.shape == y.shape for p in (z, a, b))
        and y.ndim in (1, 2)
        and gold.shape == y.shape[-1:]
        and all(np.isin(p, [0, 1]).all() for p in (y, z, a, b, gold))
    ):
        raise ValueError("Unmatched binary outcomes")
    for use, hit in ((a, y), (b, z)):
        if np.any(
            ((use != hit) & (gold == 1)) | ((use == hit) & (use == 1) & (gold == 0))
        ):
            raise ValueError("First choice contradicts gold or score")
    d = y.astype(int) - z.astype(int)
    g = d * gold
    failed = (gold == 0) & ((a == 1) | (b == 1))
    r = d * failed
    if np.any(g + r != d * (a != b)):
        raise ValueError("Non-exclusive change")
    return {
        "total": d,
        "gold_A": g,
        "error_A": r,
        "other": d - g - r,
        "either_A": g + r,
    }


def subjects(cats, groups):
    labels = {}
    for k, v in zip(groups, cats, strict=True):
        if labels.setdefault(k, v) != v:
            raise ValueError("Same question in two folds")
    return sorted(set(cats))


def center(z):
    return z - z.mean(-1, keepdims=True)


def forecast(x, y, n):
    """Rates by topic × seed × schedule. Output units follow the input fractions."""
    x, y, n = (np.asarray(z, float) for z in (x, y, n))
    if (
        x.shape != y.shape
        or x.ndim != 3
        or x.shape[1] != len(SEEDS)
        or len(x) < 2
        or x.shape[-1] < 2
        or n.shape != (len(x),)
        or not np.isfinite(n).all()
        or n.min() <= 0
        or any(not np.isfinite(z).all() or z.min() < 0 or z.max() > 1 for z in (x, y))
    ):
        raise ValueError("Expected topic, seed, policy rates in [0,1]")
    out = {"observed": center(y), "zero": np.zeros_like(y)}
    for k in ("history", "frequency", "input", "labelled"):
        out[k] = np.empty_like(y)
    out["slope"] = np.empty(x.shape[:2])
    for c in range(len(n)):
        cal = np.arange(len(n)) != c
        u, v = [center(np.average(z[cal], axis=0, weights=n[cal])) for z in (x, y)]
        for s in range(len(SEEDS)):
            train = np.arange(len(SEEDS)) != s
            den = (u[train] ** 2).sum()
            beta = (u[train] * v[train]).sum() / den if den > 1.0e-20 else 0.0
            out["slope"][c, s] = beta
            out["history"][c, s] = v[train].mean(axis=0)
            out["input"][c, s] = u[s]
            out["frequency"][c, s] = beta * u[s]
            out["labelled"][c, s] = v[s]
    return out


def errors(observed, pred, n):
    d = np.asarray(observed) - np.asarray(pred)
    by_topic = np.average(d**2, axis=0, weights=n).mean(axis=-1)
    pooled = (np.average(d, axis=0, weights=n) ** 2).mean(axis=-1)
    return dict(
        by_topic=np.sqrt(by_topic.mean()),
        pooled=np.sqrt(pooled.mean()),
        by_seed=np.sqrt(by_topic),
        pooled_seed=np.sqrt(pooled),
    )


def pp(x):
    return round(float(x) * 100.0, 7)


def predict(t, keys, obj, orders):
    cats = subjects(t.categories, t.ids)
    if len(cats) != 14 or len(t.ids) - len(set(t.ids)) != 158:
        raise ValueError("Unexpected MMLU-Pro split")
    c = np.asarray(t.categories)
    indices = np.array(
        [[keys.index(ref(s, obj, o, 192)) for o in orders] for s in SEEDS]
    )
    sizes = [int((c == k).sum()) for k in cats]

    def rates(z):
        cube = z[indices]
        return np.stack([cube[:, :, c == k].mean(axis=-1) for k in cats])

    fit = forecast(rates(t.aux), rates(t.success), sizes)
    out = []
    summary = []
    pairs = []
    meta = dict(objective=obj, orders=len(orders))
    for i, s in enumerate(SEEDS):
        for j, o in enumerate(orders):
            for h, cat in enumerate(cats):
                out.append(
                    dict(
                        **meta,
                        seed=s,
                        policy=o,
                        subject=cat,
                        n=sizes[h],
                        slope=round(fit["slope"][h, i], 8),
                        **{
                            m: pp(fit[m][h, i, j])
                            for m in ("observed", "input", *MODELS)
                        },
                    )
                )
        if orders == FULL:
            for a, b in CONTRASTS:
                pairs.append(
                    dict(
                        **meta,
                        seed=s,
                        left=a,
                        right=b,
                        **{
                            m: pp(
                                np.average(
                                    fit[m][:, i, orders.index(a)]
                                    - fit[m][:, i, orders.index(b)],
                                    weights=sizes,
                                )
                            )
                            for m in ("observed", "input", *MODELS)
                        },
                    )
                )
    for model in MODELS:
        z = errors(fit["observed"], fit[model], sizes)
        for s, m, p in zip(
            (*SEEDS, "all"),
            (*z["by_seed"], z["by_topic"]),
            (*z["pooled_seed"], z["pooled"]),
            strict=True,
        ):
            summary.append(
                dict(**meta, seed=s, model=model, topic_rmse=pp(m), pooled_rmse=pp(p))
            )
    return out, summary, pairs


def contributions(t, keys, seeds, targets, review):
    out = []
    for level, obj in product((192,) if review else BUDGETS, targets):
        pairs = list(CONTRASTS)
        if level == 192 and not review:
            pairs += [(o, "MIX") for o in ORDERS if o != "MCI"]
        for left, right in pairs:
            a, b = [
                [keys.index(ref(s, obj, o, level)) for s in seeds]
                for o in (left, right)
            ]
            split = pieces(t.success[a], t.success[b], t.aux[a], t.aux[b], t.first_gold)
            for k, d in split.items():
                groups = list(zip(seeds, d, strict=True))
                if len(seeds) > 1:
                    groups.append(("all", d))
                for s, z in groups:
                    x = np.atleast_2d(z)
                    g, lo, hi = percent(point_ci(x.mean(0)))
                    out.append(
                        dict(
                            suite=t.name,
                            objective=obj,
                            budget=level,
                            left=left,
                            right=right,
                            part=k,
                            seed=s,
                            n=x.size,
                            won=int((x > 0).sum()),
                            lost=int((x < 0).sum()),
                            net=int(x.sum()),
                            gap=g,
                            low=lo,
                            high=hi,
                        )
                    )
    return out


def generate(folder, check, review=False, targets=OBJECTIVES):
    seeds = (211,) if review else SEEDS
    keys = (
        [
            "start",
            *(
                ref(211, obj, o, 192)
                for obj, o in product(OBJECTIVES, ("MCI", "RR", "MIX"))
            ),
        ]
        if review
        else panels.registry(seeds, targets)
    )
    obs = panels.recover(folder, keys)
    pieces = [
        r
        for name in (MMLU, ARC)
        for r in contributions(obs[name], keys, seeds, targets, review)
    ]
    emit(folder, "letter-parts", pieces, check)
    if not review:
        values = [
            predict(obs[MMLU], keys, obj, orders)
            for obj, orders in product(targets, (FULL, ORDERS))
        ]
        for title, rows in zip(
            ("predictions", "errors", "contrasts"),
            zip(*values, strict=True),
            strict=True,
        ):
            emit(folder, "letter-" + title, [r for part in rows for r in part], check)
    print("verified letter comparisons", len(pieces))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--review", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    generate(
        args.folder or (REVIEW if args.review else PUBLIC), args.check, args.review
    )
