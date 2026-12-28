"""Frozen next-transition forecasts. Inputs, estimands and exclusions are in forecast.md."""
from __future__ import annotations

import hashlib
import math
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


MODELS = ("base", "on", "no", "both", "flex", "flex_on")
# Names specify the added variable. Improvement always has a positive sign.
_COMPARISONS = {
    "on": ("base", "on"), "no": ("base", "no"), "both": ("base", "both"),
    "on_given_no": ("no", "both"), "no_given_on": ("on", "both"),
    "flex_on": ("flex", "flex_on"),
}
_ARMS = ("lora-adam", "lora-penalty", "inflora-adam", "inflora-penalty")
_GAPS = ("oo", "nn", "old_gap", "now_gap", "third_gap", "old_third")
_INTS = ("i", "k", "q", "y", "pos", "length", "eos", "reachable", "current_c")
_FOLDS = 5
_MIN_GROUPS = 5


def _records(rows, all_dev_groups):
    """Drop extra fields, copy scalar types, and reject ambiguous question histories."""
    dev = set(all_dev_groups)
    records = []
    for raw in rows:
        r = {key: str(raw[key]) for key in ("arm", "split", "group")}
        for key in (*_INTS, *_GAPS, "on", "no"):
            value = float(raw[key])
            if not math.isfinite(value) or (key in _INTS and not value.is_integer()):
                raise ValueError(f"invalid {key}")
            r[key] = int(value) if key in _INTS else value
        if (r["arm"] not in _ARMS or r["split"] not in ("train", "dev")
                or not isinstance(raw["group"], str) or not r["group"].strip()
                or not (1 <= r["i"] < r["k"] < 10) or r["q"] < 0
                or not (0 <= r["pos"] < r["length"])
                or any(r[c] not in (0, 1) for c in ("eos", "reachable", "current_c", "y"))):
            raise ValueError("invalid forecast identity, stage, position or binary indicator")
        if r["split"] == "dev" and r["group"] not in dev:
            raise ValueError("all_dev_groups must include every observed development prompt")
        digest = hashlib.sha256(r["group"].encode("utf-8")).hexdigest()
        r["fold"] = -1 if r["split"] == "dev" else int(digest, 16) % _FOLDS
        overlap = r["split"] == "train" and r["group"] in dev
        r["status"] = "dev_overlap" if overlap else None
        for name in MODELS:
            r[f"p_{name}"] = r[f"ll_{name}"] = None
        records.append(r)

    def question(r):
        return r["arm"], r["split"], r["i"], r["q"]

    records.sort(key=lambda r: (*question(r), r["k"]))
    for prev, r in zip(records, records[1:]):
        if question(prev) == question(r):
            if prev["k"] == r["k"]:
                raise ValueError("duplicate question at a transition")
            if prev["y"]:
                raise ValueError("question re-entered the risk set after first loss")
            if any(prev[key] != r[key] for key in ("group", "pos", "eos", "length")):
                raise ValueError("question identity or selected position changed")
    return records


def _design(train, test):
    """Raw baseline, two addends and training-only hinges, in that order."""
    def matrix(rows):
        return np.array([
            [*(r[c] for c in _GAPS), r["current_c"], r["reachable"], r["pos"],
             r["length"], r["eos"], r["k"] - r["i"], *(r["i"] == i for i in range(1, 9)),
             r["on"] - r["oo"], r["no"] - r["oo"]] for r in rows
        ], dtype=np.float64)

    x, z = matrix(train), matrix(test)
    # A fixed nonlinear baseline check. Keep both mixed contrasts linear.
    cols, knots = [], []
    for c in (*range(6), 8, 9, 11):
        values = x[:, c]
        lo, hi = values.min(), values.max()
        for knot in np.unique(np.quantile(values, [.25, .5, .75])):
            if lo < knot < hi:
                cols.append(c)
                knots.append(knot)
    if cols:
        x = np.column_stack((x, np.maximum(x[:, cols] - knots, 0.)))
        z = np.column_stack((z, np.maximum(z[:, cols] - knots, 0.)))
    return x, z


def _fit(train, test):
    x, z = _design(train, test)
    scaler = StandardScaler().fit(x)
    x, z = scaler.transform(x), scaler.transform(z)
    base = list(range(20))
    flex = base + list(range(22, x.shape[1]))
    columns = {
        "base": base, "on": base + [20], "no": base + [21], "both": base + [20, 21],
        "flex": flex, "flex_on": flex + [20],
    }
    y = np.array([r["y"] for r in train])
    for name, indices in columns.items():
        clf = LogisticRegression(C=1., solver="lbfgs", tol=1e-8, max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            clf.fit(x[:, indices], y)
        p = np.clip(clf.predict_proba(z[:, indices])[:, 1], 1e-12, 1 - 1e-12)
        for r, prob in zip(test, p):
            r[f"p_{name}"] = float(prob)
            r[f"ll_{name}"] = -math.log(prob) if r["y"] else -math.log1p(-prob)


def _forecast_arm(arm, records):
    eligible = [r for r in records if r["status"] != "dev_overlap"]
    train = [r for r in eligible if r["split"] == "train"]
    fits = []
    for k in range(2, 10):
        current = [r for r in eligible if r["k"] == k]
        past = [r for r in train if r["k"] < k]
        for fold in range(-1, _FOLDS):
            test = [r for r in current if r["fold"] == fold]
            history = [r for r in past if r["fold"] != fold]
            events = sum(r["y"] for r in history)
            if not test:
                status = "empty"
            elif not history:
                status = "no_history"
            elif events == 0 or events == len(history):
                status = "one_class"
            else:
                status = "ok"
                _fit(history, test)
            for r in test:
                r["status"] = status
            fits.append(dict(
                arm=arm, split="dev" if fold == -1 else "train", k=k, fold=fold,
                n=len(test), train_n=len(history), train_events=events,
                train_groups=len({r["group"] for r in history}),
                train_max_k=max((r["k"] for r in history), default=None), status=status,
            ))
    return fits


def _ranks(y, group_idx, p):
    """Store cumulative-count endpoints for ties containing at least one event."""
    order = np.argsort(-p, kind="stable")
    positive = order[y[order] == 1]
    pos_end = np.flatnonzero(np.r_[np.diff(p[positive]) != 0, True])
    all_end = np.searchsorted(-p[order], -p[positive[pos_end]], side="right") - 1
    return group_idx[order], group_idx[positive], all_end, pos_end


def _ap(counts, ranks):
    """Average precision for each prompt multiplicity vector. No threshold interpolation."""
    order, positive, all_end, pos_end = ranks
    tp = np.cumsum(counts[:, positive], axis=1, dtype=np.int32)[:, pos_end]
    total = np.cumsum(counts[:, order], axis=1, dtype=np.int32)[:, all_end]
    precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
    # Zero total positives gives no defined AP. Filter one-class draws before calling.
    return np.sum(np.diff(tp, axis=1, prepend=0) * precision, axis=1) / tp[:, -1]


def _bootstrap(y, idx, ll, ranks, n_boot):
    """Sample complete prompts. Reuse counts across all transitions and all models."""
    rng = np.random.default_rng(101)
    size = np.bincount(idx)
    events = np.bincount(idx, weights=y, minlength=len(size))
    totals = np.column_stack([np.bincount(idx, weights=col) for col in ll.T])
    # Keep working memory bounded independently of the requested draw count.
    batch = max(1, min(256, 262144 // len(y)))
    ll_draws, ap_draws = [], []
    for start in range(0, n_boot, batch):
        n = min(batch, n_boot - start)
        draws = rng.integers(0, len(size), size=(n, len(size)))
        draws += np.arange(n)[:, None] * len(size)
        weights = np.bincount(draws.ravel(), minlength=n * len(size)).reshape(n, -1)
        sample_n = weights @ size
        ll_draws.append((weights @ totals) / sample_n[:, None])
        positives = weights @ events
        both = (positives > 0) & (positives < sample_n)
        valid = weights[both].astype(np.int32)
        ap_draws.append(np.column_stack([_ap(valid, rank) for rank in ranks]))
    return np.vstack(ll_draws), np.vstack(ap_draws)


def _evaluate(y, groups, p, *, n_boot):
    """Evaluate the common set of scored rows. Keep sparse strata in the counts."""
    _, idx = np.unique(groups, return_inverse=True)
    positive_groups = len(np.unique(idx[y == 1]))
    negative_groups = len(np.unique(idx[y == 0]))
    sparse = min(positive_groups, negative_groups) < _MIN_GROUPS
    result = dict(scored_n=len(y), scored_events=int(y.sum()), scored_groups=len(set(groups)),
                  positive_groups=positive_groups, negative_groups=negative_groups,
                  status="unscored" if not len(y) else ("sparse" if sparse else "ok"),
                  ll_draws=0, ap_draws=0)
    for metric in ("ll", "ap"):
        for name in MODELS:
            result[f"{metric}_{name}"] = None
        for comparison in _COMPARISONS:
            for suffix in ("", "_lo", "_hi"):
                result[f"d{metric}_{comparison}{suffix}"] = None
    if sparse:
        return result

    ll = np.where(y[:, None] == 1, -np.log(p), -np.log1p(-p))
    ranks = [_ranks(y, idx, col) for col in p.T]
    once = np.ones((1, idx.max() + 1), dtype=np.int32)
    ap = np.array([_ap(once, rank)[0] for rank in ranks])
    ll_boot, ap_boot = _bootstrap(y, idx, ll, ranks, n_boot) if n_boot else ([], [])
    for metric, point, draws, sign in (("ll", ll.mean(axis=0), ll_boot, -1),
                                       ("ap", ap, ap_boot, 1)):
        result[f"{metric}_draws"] = len(draws)
        for name, value in zip(MODELS, point):
            result[f"{metric}_{name}"] = float(value)
        for contrast, (reference, extended) in _COMPARISONS.items():
            a, b = MODELS.index(reference), MODELS.index(extended)
            key = f"d{metric}_{contrast}"
            result[key] = float(sign * (point[b] - point[a]))
            if len(draws):
                delta = sign * (draws[:, b] - draws[:, a])
                lo, hi = np.quantile(delta, [.025, .975])
                result[key + "_lo"] = float(lo)
                result[key + "_hi"] = float(hi)
    return result


def _strata(records):
    yield "overall", None, None, records
    for i in range(1, 9):
        task = [r for r in records if r["i"] == i]
        yield "task", i, None, task
        for k in range(i + 1, 10):
            yield "cell", i, k, [r for r in task if r["k"] == k]
    for k in range(2, 10):
        yield "stage", None, k, [r for r in records if r["k"] == k]


def _rates(key, records):
    def summarize(condition, selected):
        n = len(selected)
        events = sum(r["y"] for r in selected)
        positive = {r["group"] for r in selected if r["y"]}
        negative = {r["group"] for r in selected if not r["y"]}
        return dict(**key, condition=condition, n=n, events=events, groups=len(positive | negative),
                    rate=events / n if min(len(positive), len(negative)) >= _MIN_GROUPS else None)

    yield summarize("all", records)
    for field in ("on", "no"):
        yield summarize(f"{field}<=0", [r for r in records if r[field] <= 0])
        yield summarize(f"{field}>0", [r for r in records if r[field] > 0])
        yield summarize(f"{field}<oo", [r for r in records if r[field] < r["oo"]])
        yield summarize(f"{field}>=oo", [r for r in records if r[field] >= r["oo"]])


def run_forecast(rows, all_dev_groups, *, n_boot=2000):
    """Produce plain CSV-ready tables without modifying source rows or fitting on dev."""
    if not isinstance(n_boot, int) or n_boot < 0:
        raise ValueError("n_boot must be a nonnegative integer")
    predictions = _records(rows, all_dev_groups)
    fits, metrics, rates = [], [], []
    with threadpool_limits(limits=1):
        for arm in _ARMS:
            arm_rows = [r for r in predictions if r["arm"] == arm]
            if not arm_rows:
                continue
            fits.extend(_forecast_arm(arm, arm_rows))
            for split in ("train", "dev"):
                for subset in ("all", "reachable"):
                    selected = [r for r in arm_rows if r["split"] == split
                                and (subset == "all" or r["reachable"])]
                    for level, i, k, cell in _strata(selected):
                        key = dict(arm=arm, split=split, subset=subset, level=level, i=i, k=k)
                        eligible = [r for r in cell if r["status"] != "dev_overlap"]
                        rates.extend(_rates(key, eligible))
                        scored = [r for r in eligible if r["status"] == "ok"]
                        y = np.array([r["y"] for r in scored], dtype=np.int8)
                        p = np.array([[r[f"p_{m}"] for m in MODELS] for r in scored])
                        scores = _evaluate(y, [r["group"] for r in scored], p, n_boot=n_boot)
                        metrics.append(dict(**key, n=len(eligible), events=sum(r["y"] for r in eligible),
                                            excluded=len(cell) - len(eligible), **scores))
    return dict(predictions=predictions, fits=fits, metrics=metrics, rates=rates)
