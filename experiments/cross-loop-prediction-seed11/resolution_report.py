"""Audit the touched switches, archive anonymous responses, and verify expert replays."""

from collections import defaultdict
from argparse import ArgumentParser
import numpy as np
import pandas as pd

from . import estimates as es, generate as gen, portable, probes
from . import resolution as r, resolution_decode as decode, routes, sensitivity
from .common import ROOT, artifact, inp, op
from .inventory import REPORT, table
from .mechanism import PRIMARY, TARGET

OUT = REPORT / "resolution"


def text_difference(base, probe):
    """Store only a boolean per question after verifying same-layout response IDs."""
    if (
        not base
        or len(base) != len(probe)
        or any(
            a is None
            or b is None
            or a["id"] != b["id"]
            or not isinstance(a["prediction"], str)
            or not isinstance(b["prediction"], str)
            for a, b in zip(base, probe, strict=True)
        )
    ):
        raise ValueError("Expected complete predictions on the same questions.")
    return np.asarray([a["prediction"] != b["prediction"] for a, b in zip(base, probe, strict=True)])


def diff(base, rerun, score, new_score):
    if (
        not len(base)
        or not (len(base) == len(rerun) == len(score) == len(new_score))
        or not np.isfinite([score, new_score]).all()
        or any(x is None or y is None or x["id"] != y["id"] for x, y in zip(base, rerun, strict=True))
    ):
        raise ValueError("Different replay questions.")

    def changes(field):
        return sum(a[field] != b[field] for a, b in zip(base, rerun, strict=True))

    return dict(
        count=len(base),
        text_changed=changes("prediction"),
        stop_changed=changes("finish_reason"),
        score_changed=int(sum(score != new_score)),
        max_score_change=float(np.max(np.abs(score - new_score))),
    )


def route_scope(needed):
    if not all(group.startswith("inkling-") for group, i in needed):
        raise ValueError(
            "Verify that the supplementary route control is appropriate for the observed backbone."
        )
    return needed | {("inkling-trace", 1), ("inkling-crg", 1)}


def grid_row(index, kl, gain):
    return dict(
        old_kl=index.aggregate(kl, "old", draws=False),
        old_responded=index.aggregate((kl > 1.0e-12).astype(float), "old", draws=False),
        new_responded=index.aggregate((kl > 1.0e-12).astype(float), "new", draws=False),
        new_nll_gain=index.aggregate(gain, "new", draws=False),
    )


def get(group, i):
    m, b = group.split("-")
    pair = op.Pair(m, b, i, i + 1)
    main = artifact(m, b, i)
    old = r.original(pair)
    anchor = inp.read(main / "anchor.json")
    design = es.Design(b, anchor["tasks"], anchor["ids"], old[2], draws=2)
    return pair, main, old, anchor, design


def measured(folder, arm, sig, rows, fold, new):
    values = gen.validated(folder, arm, sig, rows, fold)
    sub = {new: rows[new]}
    small = fold[-len(sub[new]) :]
    alt = sensitivity.signature(folder, arm, sig)
    half = sensitivity.verified(folder, arm, alt, sub, small)
    return values, half


def collect(group, i, tables):
    pair, main, orig, anchor, index = get(group, i)
    base = r.destination(pair)
    proof = gen.guard(pair.model, pair.bench)
    sig, coarse, task, fold, nll = orig
    new = pair.order[i]
    tag = dict(group=group, i=i, new=new)
    _, meta = probes.load(pair)
    decode.check(base, sig, anchor["fingerprint"], meta["sha256"])
    rows, _, identity = gen.inputs(pair, main)
    requested = {a: decode.identity(base, a, orig, proof) for a in gen.ARMS}
    src = decode.finished(base, requested)
    if src is None:
        raise ValueError("Missing entire decode manifest.")
    zero = gen.generation_id(main, "zero", identity, proof)
    before = measured(main, "zero", zero, rows, fold, new)
    answers = defaultdict(list)
    raw_anchor = inp.read(src / "predictions" / "zero.json")
    for arm in ("zero", *portable.ARMS):
        values = measured(src, arm, requested[arm], rows, fold, new)
        for label, prefix, a, b in zip(("gen", "half"), ("", "half-"), before, values, strict=True):
            answers[label].append(b)
            if arm == "zero":
                raw = prefix + "zero.json"
                result = diff(inp.read(main / "predictions" / raw), inp.read(src / "predictions" / raw), a, b)
                tables["zero"].append(tag | dict(batch=label, **result))
        tables["decodes"].append(
            tag
            | dict(
                arm=arm,
                attempt=src.name,
                manifest=inp.sha(base / "decoded.json"),
                main=inp.sha(src / f"gen-{arm}.json"),
                half=inp.sha(src / f"half-{arm}.json"),
                generated=int(np.isfinite(values[0]).sum()),
                rebatch=int(np.isfinite(values[1]).sum()),
                seconds=inp.read(src / f"gen-{arm}.json")["seconds"],
                half_seconds=inp.read(src / f"half-{arm}.json")["seconds"],
            )
        )
        if arm == "zero":
            continue
        answers["text_difference"].append(
            text_difference(raw_anchor, inp.read(src / "predictions" / f"{arm}.json"))
        )
        item = tag | dict(arm=arm)
        receipt, x = r.verify(base, arm, orig)
        answers["held_kl"].append(x["held_kl"])
        answers["held_gain"].append(x["held_gain"])
        tables["measurements"].append(
            item
            | dict(
                receipt=inp.sha(base / f"tf-{arm}.json"),
                control=inp.sha(base / "check.json"),
                seconds=receipt["seconds"],
            )
        )
        for j, alpha in enumerate(r.GRID):
            tables["grid"].append(item | dict(alpha=alpha, **grid_row(index, x["kl"][j], x["gain"][j])))
        for f, match in enumerate(receipt["matches"]):
            ok = match["alpha"] is not None
            names = ["held_kl", "held_gain"]
            a, b = (
                (index.aggregate(x[k], side, fold == f, draws=False) if ok else None)
                for k, side in zip(names, ("old", "new"), strict=True)
            )
            y = match.get("achieved")
            tables["folds"].append(
                item
                | dict(
                    fold=f,
                    trigger=int(sig["flags"][f]),
                    original=coarse[arm]["matches"][f]["alpha"],
                    alpha=match["alpha"],
                    calibrated=y,
                    within_band=int(ok and abs(y - TARGET) <= 0.025 * TARGET),
                    old_kl=a,
                    new_nll_gain=b,
                    nonmonotone=int(match["nonmonotone"]),
                    trials=len(match["trials"]),
                )
            )
    np.savez_compressed(
        OUT / f"{group}-{i:02d}.npz",
        arms=np.asarray(portable.ARMS),
        task=task,
        fold=fold,
        rank=portable.ordinal(task, anchor["ids"]),
        **{k: np.stack(v) for k, v in answers.items()},
    )


def route_table(group, i, tables):
    pair, _, orig, _, index = get(group, i)
    route = routes.verify(pair, orig)
    hit = any(orig[0]["flags"])
    manifest = routes.destination(pair) / "route.json"
    digest = inp.sha(manifest)
    rec = inp.read(manifest)
    tables["route_runs"].append(
        dict(
            group=group,
            i=i,
            triggered=int(hit),
            receipt=digest,
            seconds=rec["seconds"],
            original_equal=rec["reference_equal"],
            fixed_equal=rec["fixed_zero_equal"],
        )
    )
    for j, arm in enumerate(routes.RULES):
        if hit:
            _, fine = r.verify(r.destination(pair), arm, orig)
        for k, x in enumerate(routes.ALPHA):
            y = {name: route[name][j, k] for name in ("kl", "fixed_kl", "gain", "fixed_gain")}
            if hit and any(not np.array_equal(y[col], fine[col][r.GRID.index(x)]) for col in ("kl", "gain")):
                raise ValueError("Repeated free routing under the same amplitude did not reproduce.")
            info = dict(group=group, i=i, triggered=int(hit), arm=arm, alpha=x, receipt=digest)
            for t, task in enumerate(index.tasks):
                obs = {key: index.aggregate(val, t, draws=False) for key, val in y.items()}
                tables["route_tasks"].append(info | dict(task=task, side="new" if t == i else "old", **obs))
            for side, name in enumerate(("old", "new")):
                q = route["counts"][j, k, :, side].sum(0)
                obs = {key: index.aggregate(val, name, draws=False) for key, val in y.items()}
                tables["routes"].append(
                    info
                    | dict(
                        side=name,
                        **dict(zip(routes.KEYS, q, strict=True)),
                        fraction_expert_sets=q[0] / q[1],
                        fraction_qv=q[2] / q[3],
                        **obs,
                    )
                )


def archived_arms(path):
    arms = {p.stem[4:] for p in path.glob("gen-*.json")}
    if not arms or not arms <= set(gen.ARMS):
        raise ValueError("Missing or unknown archived generation.")
    return [a for a in gen.ARMS if a in arms]


def archive_repeat():
    pairs = []
    for path in sorted((ROOT / "initial-generation").glob("*/*")):
        if not path.is_dir():
            continue
        group, i = path.parent.name, int(path.name)
        pair, main, _, _, _ = get(group, i)
        rows, fold, identity = gen.inputs(pair, main)
        proof = gen.guard(pair.model, pair.bench)
        for arm in archived_arms(path):
            sig = gen.generation_id(main, arm, identity, proof)
            a, b = [gen.validated(p, arm, sig, rows, fold) for p in (path, main)]
            x, y = [inp.read(p / "predictions" / (arm + ".json")) for p in (path, main)]
            keep = np.isfinite(a)
            if not np.array_equal(keep, np.isfinite(b)):
                raise ValueError("Different archived and complete coverage.")
            pairs.append(
                dict(
                    group=group,
                    i=i,
                    arm=arm,
                    initial=inp.sha(path / f"gen-{arm}.json"),
                    full=inp.sha(main / f"gen-{arm}.json"),
                    **diff(
                        [v for v, k in zip(x, keep, strict=True) if k],
                        [v for v, k in zip(y, keep, strict=True) if k],
                        a[keep],
                        b[keep],
                    ),
                )
            )
    if pairs:
        table(REPORT / "initial-repeat.csv", pairs)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initial-only", action="store_true")
    args = cli.parse_args()
    archive_repeat()
    if args.initial_only:
        return
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(REPORT / "folds.csv")
    zero = data[data.alpha == 0.0]
    needed = set(zip(zero.group, zero.i.map(int)))
    tables = defaultdict(list)
    for key in sorted(needed):
        collect(*key, tables)
    if len(tables["folds"]) != len(needed) * len(PRIMARY) * 4:
        raise ValueError("Missing nested folds.")
    for key in sorted(route_scope(needed)):
        route_table(*key, tables)
    for name, values in tables.items():
        table(OUT / (name + ".csv"), values)
    print("Verified near-zero switches", len(needed), "and routing switches", len(route_scope(needed)))


if __name__ == "__main__":
    main()
