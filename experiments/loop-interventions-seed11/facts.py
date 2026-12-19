"""Export verified per-question numerical observations without prompts, weights or completions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
EXPORT = Path("/data0/ziyi/looplora") / HERE.name / "exports"
GROUPS = ["ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg"]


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
        data.update(removed=geo["removed"][label], gram=max(geo["errors"] or [0.]),
                    fp32=abs(geo["fp32"][label]/geo["energy"]-1.))
    return data


def export(group):
    from looplora import run
    from . import audit, evaluate as ev, geometry, inputs as inp, updates as op
    from . import generate as gen, tangent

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
                    for name in gen.inventory(model):
                        rec, x = load(ev.directory(pair, "generation") / f"{name}.json")
                        data["costs"]["g:"+name] = rec["seconds"]
                        for role, task in zip(("before", "after"), pair.tasks, strict=True):
                            arrays[f"{role}:{name}"] = x[task]
            result["cells"][tag] = pack(folder / tag, data, arrays)
            print(group, tag, len(arrays), flush=True)
    run.write_json(folder / "study.json", result)


def load_group(name, root=EXPORT):
    base = Path(root) / name
    study = json.loads((base / "study.json").read_bytes())
    cells = {}
    for label, digest in study["cells"].items():
        data, arrays = unpack(base / label, digest)
        pair = data["pair"]
        items = {}
        for key, x in arrays.items():
            field, v = key.split(":")
            items.setdefault(field, {})[v] = x
        key = (pair["i"], pair["k"], pair["arm"])
        if key in cells or f'{pair["model"]}-{pair["bench"]}' != name:
            raise ValueError("Mismatched study.")
        cells[key] = SimpleNamespace(**pair, precision=data["precision"], costs=data["costs"], **items)
    return study, cells


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    export(args.group)
