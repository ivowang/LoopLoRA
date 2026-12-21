"""Replay the fold-specific routing control from anonymous question arrays in a checkout."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import shutil

import numpy as np
import pandas as pd

from .reading import REPORT, select, single

OUT = REPORT / "resolution"
ARMS = ("paired", "state")
COUNTS = ("changed_sets", "eligible_sets", "changed_scalars", "eligible_scalars")
SIDES = ("old", "new")


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def filename(g, i):
    return OUT / f"matched-{g}-{i:02d}.npz"


def export(keys):
    """The raw file has only two KL and two gain arrays plus integer counts."""
    from . import matched_routes as m

    rows = []
    for group, i in keys:
        model, bench = group.split("-")
        pair = m.op.Pair(model, bench, i, i + 1)
        rec, obs = m.verify(pair)
        ident = rec["identity"]
        if tuple(ident["rules"]) != ARMS or tuple(ident["columns"]) != COUNTS:
            raise ValueError("Mismatched raw data schema.")
        if any(obs[k].dtype.kind not in ("f", "i") for k in obs):
            raise ValueError("Only numeric observations may be exported.")
        source = m.destination(pair)
        shutil.copyfile(source / "matched.npz", filename(group, i))
        rows.append(
            dict(
                group=group,
                i=i,
                receipt=m.inp.sha(source / "matched.json"),
                arrays=rec["arrays"],
                seconds=rec["seconds"],
                alpha=json.dumps(ident["alpha"], separators=(",", ":")),
                fixed_zero_equal=rec["fixed_zero_equal"],
                reference_equal=rec["reference_equal"],
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "matched_runs.csv", index=False)


def doses(choices):
    a = np.array([[single(choices, arm=arm, fold=f).alpha for f in range(4)] for arm in ARMS], dtype=float)
    if not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Non-positive or absent held amplitude.")
    return a


def aggregate(group, i, main, obs, choices):
    task, fold = main["task"], main["fold"]
    if len(set(main["arms"])) != len(main["arms"]) or not set(ARMS).issubset(main["arms"]):
        raise ValueError("Inconsistent ordering of the selected arms.")
    if not np.array_equal(np.unique(task), np.arange(i + 1)) or any(
        set(fold[task == t]) != set(range(4)) for t in range(i + 1)
    ):
        raise ValueError("Incomplete held-out task panel.")
    arms = [main["arms"].tolist().index(a) for a in ARMS]
    metrics = ("kl", "gain", "fixed_kl", "fixed_gain")
    if set(obs) != {*metrics, "counts"}:
        raise ValueError("Unexpected exposure data.")
    for name in metrics:
        a = obs[name]
        if (
            a.shape != (len(ARMS), len(task))
            or not np.isfinite(a).all()
            or (name.endswith("kl") and a.min() < -1e-11)
        ):
            raise ValueError("Incorrect matched observation.")
        if not name.startswith("fixed_") and not np.array_equal(a, main["held_" + name][arms]):
            raise ValueError("Different per-question matched responses.")
    counts = obs["counts"]
    if (
        counts.shape != (len(ARMS), 4, 2, 4)
        or counts.dtype != np.int64
        or counts.min() < 0
        or (counts[..., ::2] > counts[..., 1::2]).any()
        or counts[..., 1::2].min() <= 0
        or np.any(counts[..., 1] % 48 != 0)
        or np.any(counts[..., 3] != counts[..., 1] // 48 * 98304)
        or not np.array_equal(counts[0, ..., 1::2], counts[1, ..., 1::2])
    ):
        raise ValueError("Wrong number of gate or BF16 observations.")
    alpha = doses(choices)
    full, detail = [], []
    for j, arm in enumerate(ARMS):
        for side_idx, side in enumerate(SIDES):
            tasks = range(i) if side == "old" else [i]
            for f in (None, 0, 1, 2, 3):
                mask = fold == f if f is not None else np.ones_like(task, dtype=bool)
                # Ratios pool coordinates. Scores average prompts within tasks, then tasks.
                cnt = counts[j, :, side_idx].sum(0) if f is None else counts[j, f, side_idx]
                row = dict(
                    group=group,
                    i=i,
                    arm=arm,
                    side=side,
                    questions=int((mask & np.isin(task, list(tasks))).sum()),
                    **dict(zip(COUNTS, cnt, strict=True)),
                    fraction_expert_sets=cnt[0] / cnt[1],
                    fraction_qv=cnt[2] / cnt[3],
                )
                for metric in metrics:
                    row[metric] = np.mean([obs[metric][j, mask & (task == t)].mean() for t in tasks])
                if f is None:
                    full.append(row | dict(alpha_min=alpha[j].min(), alpha_max=alpha[j].max()))
                else:
                    detail.append(row | dict(fold=f, alpha=alpha[j, f]))
    return full, detail


def rebuild(pack=False):
    selected = read("folds")
    keys = sorted(set(zip(selected.group, selected.i)))
    if len(keys) != 4 or len(selected) != 96 or selected.trigger.sum() != 96:
        raise ValueError("Missing a selected switch.")
    if pack:
        export(keys)
    runs = read("matched_runs")
    fixed = read("routes")
    if (
        len(runs) != len(keys)
        or not runs.reference_equal.eq(True).all()
        or not runs.fixed_zero_equal.eq(True).all()
    ):
        raise ValueError("Missing zero controls.")
    totals, details = [], []
    for g, i in keys:
        run = single(runs, group=g, i=i)
        path = filename(g, i)
        choices = select(selected, group=g, i=i)
        if sha256(path.read_bytes()).hexdigest() != run.arrays or not np.array_equal(
            json.loads(run.alpha), doses(choices)
        ):
            raise ValueError("Wrong artifact or amplitude grid.")
        with (
            np.load(path, allow_pickle=False) as z,
            np.load(OUT / f"{g}-{i:02d}.npz", allow_pickle=False) as main,
        ):
            block, fine = aggregate(g, i, main, dict(z), choices)
        for x in block:
            original = single(fixed, group=g, i=i, side=x["side"], arm=x["arm"], alpha=1 / 32)
            if any(x[k] != original[k] for k in ("eligible_sets", "eligible_scalars")):
                raise ValueError("Old or new task exposure differs from the fixed-dose panel.")
        for x in fine:
            expected = single(choices, arm=x["arm"], fold=x["fold"])
            a, b = (x["kl"], expected.old_kl) if x["side"] == "old" else (x["gain"], expected.new_nll_gain)
            if not np.isclose(a, b, atol=1e-13, rtol=1e-12):
                raise ValueError("Difference between folds and fixed-expert free replay.")
        totals.extend(block)
        details.extend(fine)
    pd.DataFrame(totals).to_csv(OUT / "matched.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "matched_folds.csv", index=False)
    print(
        "Verified fold-specific routing on",
        len(totals) // 2,
        "rules and switches,",
        len(details) // 2,
        "rule-folds.",
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pack", action="store_true")
    rebuild(cli.parse_args().pack)
