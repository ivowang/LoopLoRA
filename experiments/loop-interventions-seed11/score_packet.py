"""Rebind the greedy grid to the audited NLL doses, rescore it and export only numerical scores."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
import numpy as np

from . import facts
from . import schema


def keys():
    arms = (*schema.HEAD, *(f"{d}.r{j}" for d in schema.DIRECTIONS for j in range(1, 5)))
    return tuple(f"{arm}@{dose}" for dose in (25, 50, 75) for arm in arms)


def validate(arrays, cells):
    required = {
        f"{i}/{tag}/{side}": cell[side]
        for i, cell in enumerate(cells, 1)
        for tag in keys()
        for side in ("old", "new")
    }
    if arrays.keys() != required.keys():
        raise ValueError("Unexpected generation grid labels.")
    for key, n in required.items():
        x = arrays[key]
        if x.shape != (n,) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Unpaired or invalid per-question scores.")


def export(name):
    import torch
    from . import audit, inputs as inp, score_grid as grid

    torch.set_num_threads(1)
    model, bench = name.split("-")
    folder = inp.ROOT / "verified" / name
    main = inp.read(folder / "receipt.json")
    source = inp.read(folder / "records.json")
    if (
        inp.digest(source) != main["manifest"]
        or main["order"] != inp.order(model, bench)
        or main["panel"] != inp.sha(inp.ROOT / f"panel-{bench}.json")
        or version("vllm") != main["vllm"]
    ):
        raise ValueError("Invalid primary receipts or changed environment.")
    panel = inp.read(inp.ROOT / f"panel-{bench}.json")["tasks"]
    specs = grid.inventory(model)
    if set(specs) != set(keys()) | {"zero", "raw"}:
        raise ValueError("Different generation plan.")
    data = dict(group=name, source=main["manifest"], cells=[], repeats=[], completions=0, seconds=0.0)
    arrays, table, rows = {}, {}, {}
    root = inp.ROOT / grid.STUDY / name
    expected = {f"{schema.BASE}/{i:02}-{i + 1:02}" for i in range(1, len(main["order"]))}
    if {str(f.parent.relative_to(root)) for f in root.glob("*/*/*.json")} != expected:
        raise ValueError("Unexpected generation grid stages.")

    def audited(path):
        return inp.read(inp.require_digest(path, source[str(path.relative_to(inp.ROOT))]))

    for i in range(1, len(main["order"])):
        pair = grid.op.Pair(model, bench, i, i + 1)
        meta = grid.identity(pair)
        path = grid.ev.directory(pair, grid.STUDY)
        audit.require_inventory(path, specs)
        audit.require_inventory(path / "predictions", specs, (".json",))
        for task in pair.tasks:
            if task not in rows:
                index = {x["id"]: x for x in inp.rows(model, bench, task, "dev")}
                rows[task] = [index[x] for x in panel[task]["ids"]]
        info = dict(i=i, tasks=list(pair.tasks), config=meta)
        for side, task in zip(("old", "new"), pair.tasks, strict=True):
            info[side] = len(rows[task])
        data["cells"].append(info)
        for tag, spec in specs.items():
            record, scores = audit.read_cell(pair, grid.STUDY, tag, meta, table)
            reference = audited(grid.ev.directory(pair) / f"{tag}.json")
            records = inp.read(path / "predictions" / f"{tag}.json")
            if (
                record["spec"] != json.loads(json.dumps(spec))
                or reference["spec"] != record["spec"]
                or record["factors"] != reference["factors"]
                or not reference["factors"]
                or set(scores) != set(pair.tasks)
                or set(records) != set(pair.tasks)
                or set(record["tasks"]) != set(pair.tasks)
                or record["version"] != main["vllm"]
            ):
                raise ValueError("Grid generation does not use the audited forced parameters.")
            repeated = tag in ("zero", "raw")
            if repeated:
                old_path = grid.ev.directory(pair, "generation")
                original = audited(old_path / f"{tag}.json")
                previous = inp.read(
                    inp.require_digest(old_path / "predictions" / f"{tag}.json", original["predictions"])
                )
                with np.load(
                    inp.require_digest(old_path / f"{tag}.npz", original["rows"]), allow_pickle=False
                ) as f:
                    earlier = dict(f)
            for side, task in zip(("old", "new"), pair.tasks, strict=True):
                each, point = grid.gen.score(task, rows[task], records[task])
                if point != record["tasks"][task] or not np.array_equal(each, scores[task]):
                    raise ValueError("Grid text rescoring failed.")
                data["completions"] += len(each)
                if repeated:
                    delta = audit.generation_delta(
                        (task, previous[task], earlier[task]), (task, records[task], each)
                    )
                    data["repeats"].append(dict(i=i, name=tag, side=side, **delta))
                else:
                    arrays[f"{i}/{tag}/{side}"] = each
            data["seconds"] += record["seconds"]
        print(name, i, len(table), data["completions"], flush=True)
    validate(arrays, data["cells"])
    if len(table) != len(data["cells"]) * 125 or data["completions"] != main["completions"] // 44 * 125:
        raise ValueError("Mismatched greedy grid inventory.")
    data["manifest"] = inp.digest(table)
    inp.run.write_json(folder / "score_grid.json", table)
    output = schema.EXPORT / name / "score_grid.npz"
    digest = facts.pack(output, data, arrays)
    output.with_suffix(".sha256").write_text(digest + "\n")


def attach(name, study, cells, root=schema.EXPORT):
    p = root / name / "score_grid.npz"
    digest = p.with_suffix(".sha256").read_text().strip()
    data, arrays = facts.unpack(p, digest)
    order = study["audit"]["order"]
    if (
        data["group"] != name
        or data["source"] != study["audit"]["manifest"]
        or len(data["cells"]) != len(order) - 1
        or len(data["repeats"]) != 4 * (len(order) - 1)
        or data["completions"] != study["audit"]["completions"] // 44 * 125
    ):
        raise ValueError("Wrong greedy grid references or inventory.")
    validate(arrays, data["cells"])
    for i, meta in enumerate(data["cells"], 1):
        c = cells[i, i + 1, schema.BASE]
        if (
            meta["i"] != i
            or meta["tasks"] != order[i - 1 : i + 1]
            or meta["old"] != len(c.before["raw"])
            or meta["new"] != len(c.after["raw"])
        ):
            raise ValueError("Different tasks or sample counts.")
        for label in keys():
            if label not in c.kl or label in c.before or label in c.after:
                raise ValueError("Duplicated or unpaired grid item.")
            c.before[label] = arrays[f"{i}/{label}/old"]
            c.after[label] = arrays[f"{i}/{label}/new"]
    return dict(
        source=data["source"],
        manifest=data["manifest"],
        packet=digest,
        conditions=125 * len(data["cells"]),
        seconds=data["seconds"],
        completions=data["completions"],
        repeats=data["repeats"],
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=schema.GROUPS)
    export(parser.parse_args().group)
