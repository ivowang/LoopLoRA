"""Export verified per-question numerical observations without prompts, weights or completions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import aggregate as a
from .schema import EXPORT, GROUPS


def pack(path, data, arrays):
    if "metadata" in arrays or any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Unexpected or nonfinite observations.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    with path.open("wb") as f:
        np.savez_compressed(f, metadata=np.frombuffer(payload, dtype=np.uint8),
                            **{k: arrays[k] for k in sorted(arrays)})
    return sha256(path.read_bytes()).hexdigest()


def unpack(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected cell {path}.")
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].tobytes())
        arrays = {k: f[k] for k in f.files if k != "metadata"}
    return meta, arrays


def precision(rec):
    geo = rec["geometry"]
    label = rec["spec"][0]
    folded = rec["folded"]
    data = {} if folded is None else {k: float(sum(x)) for k, x in folded.items()}
    if geo is not None:
        data.update(removed=geo["removed"][label], energy=geo["fp32"][label], gram=max(geo["errors"] or [0.]),
                    fp32=abs(geo["fp32"][label]/geo["energy"]-1.))
    return data


def valid_formats(directory, label, task, rows, record, scores):
    """Replay both Boolean outputs of the original CRG scorer on exactly the same new prompts."""
    from looplora.crg_scoring import score_crg_example
    from . import inputs as inp
    path = directory / "predictions" / f"{label}.json"
    samples = inp.read(inp.require_digest(path, record["predictions"]))[task]
    if [x["id"] for x in samples] != [x["id"] for x in rows]:
        raise ValueError("Changed order of the scored CRG answers.")
    flags = [score_crg_example(task,x["prediction"],row) for x,row in zip(samples,rows,strict=True)]
    valid, correct = np.asarray(flags,dtype=np.bool_).T
    if (not np.array_equal(correct,scores) or np.count_nonzero(valid)!=record["tasks"][task]["format_valid"]
            or np.any(correct & ~valid)):
        raise ValueError("CRG score or format count disagrees with the audited record.")
    return valid


def export(group):
    from looplora import run
    from . import audit, evaluate as ev, geometry, inputs as inp, updates as op
    from . import decomposition, generate as gen, tangent

    model, bench = group.split("-")
    root = inp.ROOT / "verified" / group
    receipt = inp.read(root / "receipt.json")
    records = inp.read(root / "records.json")
    if (inp.digest(records) != receipt["manifest"] or
            receipt["panel"] != inp.sha(inp.ROOT / f"panel-{bench}.json")):
        raise ValueError("Unverified source inventory.")
    folder = EXPORT / group
    folder.mkdir(exist_ok=True, parents=True)
    result = dict(audit=receipt, cells={}, calibration=[], geometry=[])
    result["archived"] = decomposition.archive_inputs(model, bench)
    order = receipt["order"]
    panel = inp.read(inp.ROOT / f"panel-{bench}.json")["tasks"]
    result["tasks"] = {k: dict(n=len(t["ids"]), digest=inp.ids_hash(t["ids"])) for k, t in panel.items()}
    n = len(order)

    def load(path):
        inp.require_digest(path, records[str(path.relative_to(inp.ROOT))])
        rec = inp.read(path)
        file = path.with_suffix(".npz")
        with np.load(inp.require_digest(file, rec["rows"]), allow_pickle=False) as data:
            return rec, dict(data)

    for i in range(1, n):
        c = ev.destination(model, bench, i).with_suffix(".json")
        row = inp.read(inp.require_digest(c, records[str(c.relative_to(inp.ROOT))]))
        result["calibration"].append({k: row[k] for k in ("identity", "samples", "tokens", "stats",
                                                         "valid", "seconds", "peak", "sha256")})
        table = inp.read(inp.ROOT / "geometry" / group / f"{i:02}.json")
        if table["calibration"] != inp.sha(c) or table["source"] != inp.sha(Path(geometry.__file__)):
            raise ValueError("Unmatched geometry records.")
        result["geometry"].append(table)
        for k, arm in audit.cells(i, n):
            pair = op.Pair(model, bench, i, k, arm)
            if k == i+1 and table["signatures"][arm] != pair.signature():
                raise ValueError("The common-frame statistics use different checkpoints.")
            tag = f"{i:02}-{k:02}-{arm}.npz"
            data = dict(pair=pair.signature(), precision={}, costs={})
            arrays = {}
            forced = audit.inventory(model, i, k, arm)
            raw = ev.directory(pair)
            for name, spec in forced.items():
                rec, x = load(raw / f"{name}.json")
                cut = rec["inputs"]
                data["costs"]["f:"+name] = rec["seconds"]
                if spec[-1] is None and spec[3] in (0, 100):
                    data["precision"][name] = precision(rec)
                arrays["kl:"+name] = x["kl"][:cut]
                if spec[-1] is None:
                    arrays["new:"+name] = x["nll"][cut:]
                    if arm == a.BASE and k == i+1 and name in a.HEAD:
                        arrays["first_new:"+name] = x["nll_first"][cut:]
                    if spec[3] in (0, 100):
                        arrays["old:"+name] = x["nll"][:cut]
                        if not name.startswith("direct.") and (len(name.split(".")) == 1 or ".r" in name):
                            arrays["first:"+name] = x["kl_first"][:cut]
            if k == i+1:
                for name in tangent.variants(arm):
                    rec, x = load(ev.directory(pair, "tangent") / f"{name}.json")
                    arrays["K:"+name] = x["K"]
                    data["costs"]["t:"+name] = rec["seconds"]
                if arm == inp.BASE:
                    directory = ev.directory(pair, "generation")
                    new_task = pair.tasks[1]
                    if bench == "crg":
                        index = {v["id"]: v for v in inp.rows(model, bench, new_task, "dev")}
                        prompts = [index[ix] for ix in panel[new_task]["ids"]]
                    for name in gen.inventory(model):
                        rec, x = load(directory / f"{name}.json")
                        if bench == "crg" and name in a.HEAD:
                            arrays["valid:"+name] = valid_formats(directory, name, new_task, prompts,
                                                                  rec, x[new_task])
                        data["costs"]["g:"+name] = rec["seconds"]
                        for role, task in zip(("before", "after"), pair.tasks, strict=True):
                            arrays[f"{role}:{name}"] = x[task]
            result["cells"][tag] = pack(folder / tag, data, arrays)
            print(group, tag, len(arrays), flush=True)
    run.write_json(folder / "study.json", result)


def expected(depth, adjacent, arm, *, bench="trace"):
    endpoints = {"raw", "zero"}
    primary = endpoints | set(a.DIRECTIONS) | {x for d in a.DIRECTIONS for x in a.members(d+".r")}
    first = primary if arm == a.BASE else endpoints
    full, curves, partial = first.copy(), set(), set()
    additional = {}
    if adjacent:
        partial = set(a.sign_patterns(depth))
        labels = a.HEAD if arm == a.BASE else ("raw",)
        partial |= {f"{d}.t{t+1}" for t in range(depth) for d in labels}
        additional["K"] = set(labels)
        if arm == a.BASE:
            additional["first_new"] = set(a.HEAD)
            if bench == "crg":
                additional["valid"] = set(a.HEAD)
            full |= {"direct."+x for x in primary}
            if depth == 4:
                full |= {x for d in a.DIRECTIONS for x in a.members(d+".c")}
            curves = {f"{x}@{s}" for x in primary-{"zero"} for s in (25,50,75)}
            for key in ("before", "after"):
                additional[key] = primary | {"repeat-zero", "repeat-raw"}
    return dict(kl=full | curves | partial, old=full, new=full | curves, first=first, **additional)


def verify(group, plan, depth, old, new):
    if group.keys() != plan.keys() or min(old, new) < 1:
        raise ValueError("Missing or extra measurement family.")
    for metric, keys in plan.items():
        if group[metric].keys() != keys:
            raise ValueError(f"Unexpected labels for {metric}.")
        shape = ((old,depth,depth) if metric == "K" else (new,) if metric in ("after","new","first_new","valid") else (old,))
        if any(x.shape != shape or not np.isfinite(x).all() for x in group[metric].values()):
            raise ValueError(f"Incomplete observed panel or invalid entries in {metric}.")


def load_group(name, root=EXPORT):
    base = Path(root) / name
    study = json.loads((base / "study.json").read_bytes())
    audit = study["audit"]
    depth = audit["depth"]
    order = audit["order"]
    n = len(order)
    if (name != f'{audit["model"]}-{audit["bench"]}' or name not in GROUPS
            or depth != {"ouro": 4, "inkling": 3}[audit["model"]]
            or n != {"trace": 8, "crg": 10}[audit["bench"]] or set(order) != set(study["tasks"])
            or len(order) != len(set(order)) or len(study["geometry"]) != n-1
            or len(study["calibration"]) != n-1):
        raise ValueError("Mismatched study metadata.")
    inventory = {(i,i+1,arm) for i in range(1,n) for arm in a.ARMS} | {
        (i,n,a.BASE) for i in range(1,n-1)}
    cells = {}
    for label, digest in study["cells"].items():
        data, arrays = unpack(base / label, digest)
        pair = data["pair"]
        items = {}
        for key, x in arrays.items():
            field, v = key.split(":")
            items.setdefault(field, {})[v] = x
        key = (pair["i"], pair["k"], pair["arm"])
        i, k, arm = key
        if (key not in inventory or key in cells or f'{pair["model"]}-{pair["bench"]}' != name
                or pair["panel"] != audit["panel"] or pair["depth"] != depth
                or label != f"{i:02}-{k:02}-{arm}.npz" or pair["tasks"] != [order[i-1], order[k-1]]):
            raise ValueError("Mismatched study.")
        verify(items, expected(depth, k==i+1, arm, bench=audit["bench"]), depth, *(study["tasks"][t]["n"] for t in pair["tasks"]))
        cells[key] = SimpleNamespace(**pair, precision=data["precision"], costs=data["costs"], **items)
    if cells.keys() != inventory:
        raise ValueError("Missing stage pairs.")
    return study, cells


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    export(args.group)
