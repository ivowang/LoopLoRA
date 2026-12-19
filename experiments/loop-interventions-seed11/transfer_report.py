"""Check and summarize the extra common-anchor, matched-energy intervention."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from . import aggregate as a
from . import facts, tables

MODES = ("natural", "global", "layer")


def metrics(raw, zero, n):
    return dict(L=raw["kl"][:n], G=zero["nll"][n:]-raw["nll"][n:],
                old_nll_change=raw["nll"][:n]-zero["nll"][:n])


def compare(cells, left, right):
    return {metric: a.paired(cells, [x[metric]-y[metric] for x,y in zip(left, right, strict=True)],
                             int(metric == "G")) for metric in left[0]}


def export(name):
    import torch
    from . import inputs as inp
    from . import audit, evaluate as ev, transfer as t

    torch.set_num_threads(1)
    if t.MODES != MODES or a.ARMS != inp.ARMS:
        raise ValueError("Unmatched report design.")
    model, bench = name.split("-")
    folder = inp.ROOT / "verified" / name
    source = inp.read(folder / "records.json")
    proof = inp.read(folder / "receipt.json")
    if inp.digest(source) != proof["manifest"] or proof["order"] != inp.order(model, bench):
        raise ValueError("Different verified anchors.")
    groups = inp.read(inp.ROOT / f"panel-{bench}.json")["tasks"]
    table, arrays = {}, {}
    data = dict(reference=proof["manifest"], cells=[], name=name)
    for i in range(1, len(proof["order"])):
        cases = t.pairs(model,bench,i)
        anchor = cases[inp.BASE]
        path = ev.directory(anchor, "transfer")
        audit.require_inventory(path, t.labels())
        meta = t.identity(cases)
        plans = t.budgets(cases)
        rows = {}
        refs = {}
        n, m = [len(groups[task]["ids"]) for task in anchor.tasks]
        for tag, (arm, kind) in t.labels().items():
            rec, raw = audit.read_cell(anchor, "transfer", tag, meta, table)
            audit.validate_forced(rec, raw, tag, n, m)
            audit.bind(refs, "ref", rec["ref"])
            audit.bind(refs, "ref_new", rec["ref_new"])
            expected = plans[arm][kind] if arm else None
            if (rec["plan"] != expected or not 0 <= rec["fp32"] < 1.e-6):
                raise ValueError("Energy control or implementation changed.")
            if tag in ("zero", inp.BASE+".natural"):
                target = "direct.zero" if tag == "zero" else "direct.raw"
                marker = ev.directory(anchor) / f"{target}.json"
                inp.require_digest(marker, source[str(marker.relative_to(inp.ROOT))])
                ref = inp.read(marker)
                if refs != {k: ref[k] for k in refs}:
                    raise ValueError("Different anchor or reference prefixes.")
                file = inp.require_digest(marker.with_suffix(".npz"), ref["rows"])
                with np.load(file, allow_pickle=False) as want:
                    if any(not np.array_equal(raw[k], want[k]) for k in raw):
                        raise ValueError(f"{anchor.tasks} {target} is not equal to the independent reference.")
            if tag == "zero":
                zero = raw
            else:
                rows[tag] = dict(plan=expected, fp32=rec["fp32"], seconds=rec["seconds"])
                obs = metrics(raw,zero,n)
                for key, val in obs.items():
                    arrays[f"{i}/{tag}/{key}"] = val
        data["cells"].append(dict(i=i, tasks=list(anchor.tasks), config=meta, old=n, new=m, rows=rows))
        print(name, i, len(table), flush=True)
    if len(table) != 19*(len(proof["order"])-1):
        raise ValueError("Incomplete intervention set.")
    inp.run.write_json(folder / "transfer.json", table)
    data["manifest"] = inp.digest(table)
    destination = facts.EXPORT / name / "transfer.npz"
    digest = facts.pack(destination, data, arrays)
    destination.with_suffix(".sha256").write_text(digest+"\n")


def summary(name, root=facts.EXPORT, out=tables.OUT):
    archive = root / name / "transfer.npz"
    digest = archive.with_suffix(".sha256").read_text().strip()
    data, arrays = facts.unpack(archive, digest)
    study = json.loads((root / name / "study.json").read_bytes())
    order = study["audit"]["order"]
    if (name != data["name"] or data["reference"] != study["audit"]["manifest"]
            or len(data["cells"]) != len(order)-1 or len(arrays) != (len(order)-1)*3*len(MODES)*len(a.ARMS)):
        raise ValueError("Different anchors or unexpected number of observations.")
    cases = []
    per_stage, effects, contrasts = [], [], []
    for i, cell in enumerate(data["cells"], 1):
        if cell["i"] != i or cell["tasks"] != order[i-1:i+1]:
            raise ValueError("Mismatched transition.")
        n, m = [study["tasks"][task]["n"] for task in cell["tasks"]]
        if n != cell["old"] or m != cell["new"]:
            raise ValueError("Different panel sizes.")
        items = {}
        for key, row in cell["rows"].items():
            arm, mode = key.split(".")
            metrics = {metric: arrays[f"{i}/{key}/{metric}"] for metric in ("G","L","old_nll_change")}
            if any(val.shape != (m if metric == "G" else n,) for metric,val in metrics.items()):
                raise ValueError("Unpaired scores.")
            items[arm,mode] = metrics
            plan = row["plan"]
            per_stage.append(dict(i=i, old=order[i-1], new=order[i], arm=arm, mode=mode,
                                  energy=plan["energy"], min_scale=min(plan["scale"]), max_scale=max(plan["scale"]),
                                  fp32=row["fp32"], **a.means(metrics)))
        cases.append(SimpleNamespace(tasks=cell["tasks"], i=i, bench=name.split("-")[1], obs=items))
    for mode in MODES:
        for arm in a.ARMS:
            left = [c.obs[arm, mode] for c in cases]
            effects.append(dict(arm=arm,mode=mode,**tables.average([a.means(x) for x in left])))
            for ref in a.ARMS[:a.ARMS.index(arm)]:
                right = [c.obs[ref,mode] for c in cases]
                for key,row in compare(cases,left,right).items():
                    contrasts.append(dict(mode=mode, left=arm, right=ref, metric=key, **row))
    destination = out / name
    destination.mkdir(exist_ok=True, parents=True)
    for prefix,rows in [("switches",per_stage),("macro",effects),("paired",contrasts)]:
        tables.save_csv(destination / f"transfer_{prefix}.csv", rows)
    proof = dict(source=data["reference"], manifest=data["manifest"], packet=digest,
                 checked=19*len(cases), repeated_endpoints=2*len(cases))
    (destination/"transfer_verification.json").write_text(json.dumps(proof, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export","summary"))
    p.add_argument("group", choices=facts.GROUPS)
    p.add_argument("--out", type=Path, default=tables.OUT)
    p.add_argument("--root", type=Path, default=facts.EXPORT)
    args = p.parse_args()
    if args.action == "export":
        export(args.group)
    else:
        summary(args.group, args.root, args.out)
