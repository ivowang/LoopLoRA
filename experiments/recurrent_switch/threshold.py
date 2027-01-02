"""Exact test of a per-question sum of four arbitrary signed effects plus a threshold."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product, combinations
import os
from pathlib import Path
import numpy as np

from experiments.order_scale.panels import emit, read_csv
from experiments.order_scale.inference import point_ci, percent, bootstrap_weights
from . import MASKS, TASKS, CHOICE, BUDGETS, ROWS
from .evidence import TABLES, expand

BITS = np.array([list(m) for m in MASKS], int)
POW = 1 << np.arange(16)
COUNT = BITS.sum(1)
PHASES = ("acquisition", "later")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(maxsize=1)
def trades():
    d = defaultdict(list)
    for i, j in combinations(range(16), 2):
        d[tuple(BITS[i] + BITS[j])].append((i, j))
    return [(x, y) for group in d.values() for x, y in combinations(group, 2)]


def witness(row):
    for a, b in trades():
        for left, right in ((a, b), (b, a)):
            if np.all(row[list(left)] == 1) and np.all(row[list(right)] == 0):
                return (*left, *right)
    return None


@lru_cache(maxsize=1)
def rules():
    # Provide a constructive rule or a four-mask impossibility certificate for
    # EVERY complete truth table. The coverage check proves no other rules exist.
    x = np.arange(1 << 16)
    bad = np.zeros(len(x), bool)
    for a, b in trades():
        p, q = (sum(1 << i for i in z) for z in (a, b))
        bad |= (((x & p) == p) & ((x & q) == 0)) | (((x & p) == 0) & ((x & q) == q))
    scores = np.array(list(product(range(-3, 4), repeat=4)), int) @ BITS.T
    labels = scores[:, None, :] > scores[:, :, None]
    built = np.unique(np.r_[0, (labels @ POW).ravel(), 65535])
    need(len(built) == 1882 and np.array_equal(built, x[~bad]), "Unresolved labelings")
    result = ((built[:, None] & POW) > 0).astype(np.int16)
    result.flags.writeable = False
    return result


def minimum(y):
    """Best Hamming error given labels 0, 1 and missing (-1)."""
    a = np.asarray(y)
    need(
        a.ndim == 2 and a.shape[1] == 16 and np.isin(a, [-1, 0, 1]).all(),
        "Wrong labels",
    )
    s = np.where(a == -1, 0, 2 * a.astype(np.int16) - 1)
    return (a == 1).sum(1) - (s @ rules().T).max(1)


def completion(y):
    need(
        y.ndim == 2 and y.shape[1] == 16 and np.isin(y, (0, 1)).all(),
        "Need complete records",
    )
    # A two-replacement mask is never used to restrict possible rules.
    observed = y[:, COUNT != 2].astype(np.int16)
    candidates = rules()[:, COUNT != 2]
    fits = ((2 * observed - 1) @ candidates.T) == observed.sum(1)[:, None]
    held = rules()[:, COUNT == 2]
    one = fits.astype(np.int16) @ held
    zero = fits.sum(1)[:, None] - one
    no_fit = (zero == 0) & (one == 0)
    ambiguous = (zero > 0) & (one > 0)
    forced = ~(no_fit | ambiguous)
    right = (one > 0) == y[:, COUNT == 2]
    out = dict(
        no_fit=int(no_fit.sum()),
        ambiguous=int(ambiguous.sum()),
        forced_right=int((forced & right).sum()),
        forced_wrong=int((forced & ~right).sum()),
    )
    need(sum(out.values()) == len(y) * 6, "Incomplete predictions")
    return out


def encode_margin(z):
    need(
        z.shape == (ROWS, 16) and np.isfinite(z).all(), "Incomplete first-token scores"
    )
    labels = np.select(
        [z >= 0.5, z > 0, z <= -0.5, z < 0], ["P", "p", "N", "n"], default="T"
    )
    return [dict(code=c, n=k) for c, k in sorted(Counter(map("".join, labels)).items())]


def decode_margin(rows):
    need(
        len(rows) == len({r["code"] for r in rows})
        and sum(int(r["n"]) for r in rows) == ROWS
        and all(
            len(r["code"]) == 16 and set(r["code"]) <= set("PpNnT") and int(r["n"]) > 0
            for r in rows
        ),
        "Incomplete choice patterns",
    )
    codes = np.array(
        [
            list(r["code"])
            for r in sorted(rows, key=lambda r: r["code"])
            for _ in range(int(r["n"]))
        ]
    )
    raw = np.select(
        [np.isin(codes, ["P", "p"]), np.isin(codes, ["N", "n"])], [1, 0], -1
    )
    return raw, np.select([codes == "P", codes == "N"], [1, 0], -1)


def rate(num, den):
    if not den.sum():
        return "", "", ""
    w = bootstrap_weights(len(num))
    mass = w @ den
    point = round(float(100 * num.sum() / den.sum()), 6)
    if (mass == 0).any():
        return point, "", ""
    lo, hi = np.quantile(100 * (w @ num) / mass, [0.025, 0.975])
    return point, round(float(lo), 6), round(float(hi), 6)


def reduce_cell(y, complete):
    err = minimum(y)
    n = (y != -1).sum(1)
    need(
        len(n) > 1 and (not complete or (n == 16).all()),
        "Wrong item count or missing label",
    )
    wrong = err > 0
    # The count-only model and the additive threshold model are not nested.
    per_size = np.stack(
        [
            np.minimum((y[:, COUNT == k] == 1).sum(1), (y[:, COUNT == k] == 0).sum(1))
            for k in range(5)
        ],
        axis=1,
    )
    points, lo, hi = percent(point_ci(wrong))
    pct, elo, ehi = rate(err, n)
    z = dict(
        item_den=len(y),
        scored=int(n.sum()),
        at_least_four=int((n >= 4).sum()),
        impossible=int(wrong.sum()),
        pct=points,
        lo=lo,
        hi=hi,
        errors=int(err.sum()),
        error_pct=pct,
        error_lo=elo,
        error_hi=ehi,
        count_errors=int(per_size.sum()),
        count_errors_two=int(per_size[:, 2].sum()),
        mixed_two=int((per_size[:, 2] > 0).sum()),
        scored_two=int((y[:, COUNT == 2] != -1).sum()),
        lost="",
        joint_only="",
        min1="",
        min2="",
        min3="",
        min4="",
        no_fit="",
        ambiguous="",
        forced_right="",
        forced_wrong="",
    )
    if complete:
        lost = (y[:, 0] == 1) & (y[:, 15] == 0)
        costs = np.where(y[lost] == 0, COUNT, 5).min(1)
        h = np.bincount(costs, minlength=5)
        need(h[0] == 0 and len(h) == 5 and h.sum() == lost.sum(), "Unresolved losses")
        z.update(
            lost=int(lost.sum()),
            joint_only=int((lost & (y[:, 3] == 1) & (y[:, 12] == 1)).sum()),
            **completion(y),
            **{f"min{j}": int(h[j]) for j in range(1, 5)},
        )
    return z


def filter_data(rows, **kv):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kv.items())]


def choice_source(folder, check):
    from experiments.ouro_crg_full_sft.common import sha, digest
    from .results import read_cell

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    proofs = read_csv(folder, "role-proofs")
    out = []
    for phase, n in product(PHASES, BUDGETS):
        root = Path(os.environ["OS_ROOT"])
        d = (
            (root / "acquisition" if phase == "acquisition" else root)
            / "switch"
            / str(n)
            / CHOICE
        )
        a = read_cell(d)
        receipt = filter_data(proofs, phase=phase, budget=n, task=CHOICE)
        need(
            len(receipt) == 1
            and receipt[0]["teacher_receipts"]
            == digest([sha(d / f"chunk-{j}.json") for j in range(4)]),
            "Wrong teacher source",
        )
        v = a["margin"]
        need(
            np.array_equal(a["choice_correct"], v > 0)
            and np.array_equal(a["choice_tie"], v == 0),
            "Binary choice does not match",
        )
        out.extend(dict(phase=phase, budget=n, **r) for r in encode_margin(v))
    emit(folder, "choice-signs", out, check)


def local_proofs(rows):
    required = set(product(BUDGETS, TASKS))
    need(
        len(rows) == len(required)
        and {(int(r["budget"]), r["task"]) for r in rows} == required
        and all(r["endpoints"] == "local_A800" for r in rows),
        "Need all local A800 controls",
    )


def report(folder):
    local_proofs(read_csv(folder, "proofs"))
    rows = read_csv(folder, "patterns")
    sign = read_csv(folder, "choice-signs")
    known = [r for r in rows if r["metric"] == "success_pct"]
    need(
        len(known)
        == sum(
            len(filter_data(known, budget=n, task=t))
            for n, t in product(BUDGETS, TASKS)
        ),
        "Unknown panels",
    )
    need(sum(int(r["n"]) for r in sign) == ROWS * 6, "Unknown sign rows")
    output = []
    for task, n in product(TASKS, BUDGETS):
        data = expand(filter_data(known, task=task, budget=n))
        output.append(
            dict(
                task=task,
                budget=n,
                phase="later",
                readout="free",
                **reduce_cell(data, True),
            )
        )
    for phase, n in product(PHASES, BUDGETS):
        v = filter_data(sign, phase=phase, budget=n)
        for kind, z in zip(("non_ties", "abs_ge_0.5"), decode_margin(v), strict=True):
            output.append(
                dict(
                    task=CHOICE,
                    budget=n,
                    phase=phase,
                    readout=kind,
                    **reduce_cell(z, False),
                )
            )
    return output


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--from-files", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.from_files:
        choice_source(a.folder, a.check)
    data = report(a.folder)
    emit(a.folder, "threshold", data, a.check)
    print("verified", len(rules()), "decision rules and", len(data), "contrasts")
