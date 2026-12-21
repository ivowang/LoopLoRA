"""Anonymous, numeric reproduction of matched scores without a GPU, checkpoints, or prompts.

Run python experiments/cross-loop-prediction-seed11/portable.py in a checkout.
The --pack action is only for assembling the data from the original machine.
"""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parent / "report"
GROUPS = ("ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg")
ARMS = ("all", "state", "diff", "shuffle", "paired", "current")
CORE = {"state", "paired", "diff", "shuffle"}
BASE = "zero"
DRAWS = 2000


def rows(file, group):
    with (REPORT / f"{file}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["group"] == group]


def ordinal(task, ids):
    """Only the stable ordinal within a task is required to reproduce the bootstrap."""
    ranks = np.zeros(len(task), int)
    for t in np.unique(task):
        ix = np.flatnonzero(task == t)
        order = np.argsort(np.asarray(ids)[ix])
        ranks[ix[order]] = np.arange(len(ix))
    return ranks


def matched(task, fold, x):
    mask = np.isfinite(x)
    if np.isinf(x).any() or x.shape[1] != len(task) or set(fold) != {0, 1, 2, 3}:
        raise ValueError("Invalid held panel.")
    for j in range(4):
        block = mask[:, fold == j]
        if not np.all(block == block[:, :1]):
            raise ValueError("A held fold is only partially scored.")
    return mask.all(1)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pack(group):
    storage = Path("/data0/ziyi/looplora") / REPORT.parent.name / "measurements" / group
    receipts = {(int(x["i"]), x["arm"]): x for x in rows("receipts", group)}
    hashes = {(int(x["i"]), x["arm"]): x for x in rows("timing", group)}
    out = {}
    for i in sorted({k for k, _ in receipts}):
        folder = storage / f"{i:02}"
        meta = json.loads((folder / "anchor.json").read_bytes())
        sig = receipts[i, BASE]
        if digest(folder / "anchor.json") != sig["anchor"] or digest(folder / "anchor.npz") != meta["arrays"]:
            raise ValueError("Invalid anchor receipt.")
        with np.load(folder / "anchor.npz") as a:
            f = dict(task=a["task"], fold=a["fold"], nll=a["nll"], rank=ordinal(a["task"], meta["ids"]))
        for name in ("gen", "half"):
            scores = []
            for arm in (BASE, *ARMS):
                path = folder / f"{name}-{arm}.json"
                if (
                    digest(path) != receipts[i, arm]["main" if name == "gen" else "half"]
                    or digest(path.with_suffix(".npz")) != json.loads(path.read_bytes())["arrays"]
                ):
                    raise ValueError("Changed generated scores.")
                with np.load(path.with_suffix(".npz")) as a:
                    scores.append(a["score"])
            f[name] = np.stack(scores)
        for key in ("held_kl", "held_gain"):
            values = []
            for arm in ARMS:
                path = folder / f"tf-{arm}.npz"
                if digest(path) != hashes[i, arm]["arrays"]:
                    raise ValueError("Changed TF measurements.")
                with np.load(path) as a:
                    values.append(a[key])
            f[key] = np.stack(values)
        out.update({f"i{i}_{key}": x for key, x in f.items()})
        out["order"] = np.asarray(meta["tasks"])
    destination = REPORT / "per-question"
    destination.mkdir(exist_ok=True)
    np.savez_compressed(destination / (group + ".npz"), arms=np.asarray(ARMS), **out)


def require(a, b):
    if not np.allclose(a, b, atol=2e-11, rtol=2e-11):
        raise ValueError(f"Independent recomputation found different values: {a} and {b}.")


def verify(group):
    bench = group.split("-")[-1]
    observed = {(int(r["i"]), r["arm"]): r for r in rows("switches", group)}
    fold_map = {(int(r["i"]), r["arm"], int(r["fold"])): r for r in rows("folds", group)}
    contrasts = [
        r
        for r in rows("contrasts", group)
        if float(r["target"]) == 0.01 and r["metric"] != "new_stripped_change_pp"
    ]
    estimates = {}
    expected_coverage = {}
    count = 0
    with np.load(REPORT / "per-question" / (group + ".npz"), allow_pickle=False) as p:
        if tuple(p["arms"]) != ARMS:
            raise ValueError("Mismatched arm labels.")
        order = p["order"]
        draws = {}
        for i in range(1, len(order)):
            d = {key.split("_", 1)[1]: p[key] for key in p.files if key.startswith(f"i{i}_")}
            task, fold, rank = (d[k] for k in ("task", "fold", "rank"))
            n = task == i
            count += len(task)
            if (
                not np.array_equal(rank % 4, fold)
                or not np.isfinite(d["gen"][0]).all()
                or not np.isfinite(d["half"][0]).all()
            ):
                raise ValueError("Unpaired anchor or unstable task assignment.")
            complete = matched(task, fold, d["held_kl"])
            mask = np.isfinite(d["held_kl"])
            if (
                not np.array_equal(mask, np.isfinite(d["held_gain"]))
                or not np.array_equal(mask, np.isfinite(d["gen"][1:]))
                or not np.array_equal(mask[:, n], np.isfinite(d["half"][1:]))
            ):
                raise ValueError("Different coverage in the two inference paths.")
            for j in range(i + 1):
                w = task == j
                size = w.sum()
                require(np.sort(rank[w]), np.arange(size))
                if j not in draws:
                    seed = int.from_bytes(
                        sha256(f"paired-11/{bench}/{order[j]}".encode()).digest()[:8], "big"
                    )
                    rng = np.random.default_rng(seed)
                    freq = rng.multinomial(size, np.ones(size) / size, size=DRAWS)
                    draws[j] = np.vstack([np.ones(size), freq]) / size
                elif draws[j].shape[1] != size:
                    raise ValueError("Task panel size changed.")
            expected_coverage[i] = set()
            for a, arm in enumerate(ARMS):
                r = observed[i, arm]
                for k in range(4):
                    if bool(fold_map[i, arm, k]["alpha"]) != bool(mask[a, fold == k][0]):
                        raise ValueError("Different fold reachability.")
                if bool(int(r["complete"])) != bool(complete[a]):
                    raise ValueError("Different coverage.")
                if not complete[a]:
                    if r["new_change_pp"]:
                        raise ValueError("Incomplete switch represented as fully matched.")
                    continue
                expected_coverage[i].add(arm)
                change = 100 * (d["gen"][a + 1] - d["gen"][0])
                half = 100 * (d["half"][a + 1] - d["half"][0])
                raw = np.stack(
                    [
                        d["held_kl"][a],
                        d["held_gain"][a],
                        change,
                        np.maximum(0, -change),
                        np.maximum(0, change),
                    ],
                    axis=1,
                )
                means = []
                for j in range(i + 1):
                    keep = task == j
                    means.append(draws[j] @ raw[keep][np.argsort(rank[keep])])
                old = np.mean(means[:i], axis=0)
                metric = dict(
                    old_kl=old[:, 0],
                    old_change_pp=old[:, 2],
                    old_loss_pp=old[:, 3],
                    old_gain_pp=old[:, 4],
                    new_nll_gain=means[-1][:, 1],
                    new_change_pp=means[-1][:, 2],
                    recent_change_pp=means[-2][:, 2],
                    new_half_change_pp=draws[i] @ half[np.argsort(rank[n])],
                )
                for key, v in metric.items():
                    require(float(r[key]), v[0])
                estimates[i, arm] = metric
    if count != {"trace": 4219, "crg": 6912}[bench]:
        raise ValueError("Incorrect development exposure count.")
    for r in contrasts:
        f = r["foil"]
        methods = {f, "paired"} | (CORE if r["scope"] == "core" else set())
        ix = [i for i, ok in expected_coverage.items() if methods <= ok]
        if ix != [int(x) for x in r["switches"].split()] or len(ix) != int(r["n"]):
            raise ValueError("Different paired intersection.")
        if not ix:
            if r["mean"]:
                raise ValueError("Unsupported contrast was filled.")
            continue
        x = np.stack([estimates[i, "paired"][r["metric"]] - estimates[i, f][r["metric"]] for i in ix])
        observed_mean = x.mean(0)
        a, b = np.percentile(observed_mean[1:], [2.5, 97.5])
        require([float(r[k]) for k in ("mean", "lo", "hi")], [observed_mean[0], a, b])
        if len(x) > 1:
            leave = [np.delete(x[:, 0], j).mean() for j in range(len(x))]
            require([float(r[k]) for k in ("leave_min", "leave_max")], [min(leave), max(leave)])
        if f == "state" and r["scope"] == "pair" and r["metric"] == "new_change_pp":
            print(
                f"{group:15s}  paired minus state  {len(ix)}/{len(order) - 1} switches  {observed_mean[0]:+.3f} pp  [{a:+.3f}, {b:+.3f}]"
            )
    if len(contrasts) != 80:
        raise ValueError("Missing primary contrasts.")
    return count


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--pack", action="store_true")
    args = cli.parse_args()
    if args.pack:
        for g in GROUPS:
            pack(g)
    print("Verified development exposures:", sum(verify(g) for g in GROUPS))
