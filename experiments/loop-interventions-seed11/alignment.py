"""Post-hoc overlap weighted by the reference matrix's leading eigenvalues."""

from argparse import ArgumentParser
from hashlib import sha256
import csv
import json
from pathlib import Path

import numpy as np

from . import facts, reading as r, tables
from .schema import BASE, DIRECTIONS, EXPORT, GROUPS

# Previous A supplies a comparison space only. Its row basis has no calibrated spectrum.
SOURCES = DIRECTIONS[1:]
Q = 8


def components(source, target):
    """For each leading source mode u, compute ||target.T @ u||^2."""
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError("Different input spaces.")
    for x in (source, target):
        if not np.allclose(x.swapaxes(1, 2) @ x, np.eye(x.shape[2]), atol=1e-9, rtol=1e-9):
            raise ValueError("Invalid frame.")
    return np.square(source.swapaxes(1, 2) @ target).sum(-1)


def summarize(cosines, spectrum, trace):
    if (
        spectrum.shape != cosines.shape
        or spectrum.ndim != 2
        or trace.shape != (len(spectrum),)
        or not all(np.isfinite(x).all() for x in (spectrum, cosines, trace))
        or spectrum.min() <= 0
        or np.any(np.diff(spectrum, axis=1) > 0)
        or np.any(spectrum.sum(1) > (1 + 1e-8) * trace)
        or cosines.min() < -1e-9
        or cosines.max() > 1 + 1e-9
    ):
        raise ValueError("Unexpected spectrum or squared projection.")
    value = (spectrum * cosines).sum()
    return dict(
        plain=float(cosines.mean()),
        weighted=float(value / spectrum.sum()),
        top_share=float(spectrum.sum() / trace.sum()),
        covered_over_trace=float(value / trace.sum()),
    )


def export(name):
    import torch
    from . import calibrate as cal, inputs as inp, updates as op

    torch.set_num_threads(1)
    folder = EXPORT / name
    study_bytes = (folder / "study.json").read_bytes()
    study = json.loads(study_bytes)
    model, bench = name.split("-")
    audit = study["audit"]
    if (
        audit != inp.read(inp.ROOT / "verified" / name / "receipt.json")
        or audit["order"] != inp.order(model, bench)
        or tuple(op.DIRECTIONS) != DIRECTIONS
        or op.Q != Q
    ):
        raise ValueError("Unverified direction archive.")
    parts = []
    arrays = {}
    for i, (obs, geo) in enumerate(zip(study["calibration"], study["geometry"], strict=True), 1):
        pair = op.Pair(model, bench, i, i + 1)
        path = cal.destination(model, bench, i).with_suffix(".json")
        doc = inp.read(path)
        if (
            geo["calibration"] != inp.sha(path)
            or geo["signatures"][BASE] != pair.signature()
            or any(doc[k] != v for k, v in obs.items())
            or pair.keys != doc["keys"]
        ):
            raise ValueError("Different anchor, modes or projection order.")
        frames = dict(zip(DIRECTIONS, (q.numpy() for q in pair.frames.split(Q, dim=2)), strict=True))
        arrays[str(i)] = np.stack(
            [np.stack([components(frames[x], frames[y]) for y in DIRECTIONS]) for x in SOURCES]
        )
        parts.append(dict(i=i, keys=pair.keys, calibration=geo["calibration"], weights=obs["sha256"]))
    packet = dict(
        group=name,
        source=audit["manifest"],
        study_sha256=sha256(study_bytes).hexdigest(),
        parts=parts,
        sources=SOURCES,
        targets=DIRECTIONS,
        implementation=inp.sha(Path(__file__)),
    )
    digest = facts.pack(folder / "alignment.npz", packet, arrays)
    (folder / "alignment.sha256").write_text(digest + "\n")
    print(name, "directions", len(parts), digest)


def summary(name, root=EXPORT, out=r.OUT):
    folder = Path(root) / name
    study_bytes = (folder / "study.json").read_bytes()
    digest = (folder / "alignment.sha256").read_text().strip()
    meta, arrays = facts.unpack(folder / "alignment.npz", digest)
    if sha256(study_bytes).hexdigest() != meta["study_sha256"]:
        raise ValueError("Mismatched spectrum archive.")
    study = json.loads(study_bytes)
    n = len(study["audit"]["order"]) - 1
    if (
        meta["group"] != name
        or meta["source"] != study["audit"]["manifest"]
        or meta["sources"] != list(SOURCES)
        or meta["targets"] != list(DIRECTIONS)
        or len(meta["parts"]) != n
        or set(arrays) != {str(i) for i in range(1, n + 1)}
    ):
        raise ValueError("Unmatched alignment archive.")
    rows = []
    stages = zip(meta["parts"], study["calibration"], study["geometry"], strict=True)
    for i, (proof, obs, geo) in enumerate(stages, 1):
        keys = proof["keys"]
        data = arrays[str(i)]
        count = 48 if name.startswith("ouro-") else 24
        if (
            i != proof["i"]
            or i != geo["base"]["i"]
            or i != obs["identity"]["i"]
            or proof["calibration"] != geo["calibration"]
            or proof["weights"] != obs["sha256"]
            or len(set(keys)) != count
            or len(keys) != count
            or obs["identity"]["q"] != Q
            or data.shape != (len(SOURCES), len(DIRECTIONS), count, Q)
        ):
            raise ValueError("Unmatched direction packet.")
        for subset in ("all", "q_proj", "v_proj"):
            keep = np.array([subset == "all" or key.endswith(subset) for key in keys])
            if keep.sum() != (count if subset == "all" else count // 2):
                raise ValueError("Unmatched Q/V split.")
            for j, x in enumerate(SOURCES):
                weights = np.asarray(obs["stats"][x]["spectrum"])[keep]
                trace = np.asarray(obs["stats"][x]["trace"])[keep]
                ref = r.one(geo["modes"], subset=subset, label=x)
                r.require_equal(trace.sum(), ref["trace"])
                for k, y in enumerate(DIRECTIONS):
                    result = summarize(data[j, k][keep], weights, trace)
                    r.require_equal(result["top_share"], ref["captured"])
                    if x == y:
                        r.require_equal(result["weighted"], 1)
                        r.require_equal(result["plain"], 1)
                    else:
                        a, b = sorted((x, y), key=DIRECTIONS.index)
                        pair = r.one(geo["angles"], subset=subset, left=a, right=b)
                        r.require_equal(result["plain"], pair["overlap"])
                    rows.append(geo["base"] | dict(source=x, target=y, subset=subset, **result))
    dest = Path(out) / "alignment" / name
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "switches.csv"
    tables.save_csv(path, rows)
    record = dict(
        group=name,
        source=meta["source"],
        study_sha256=meta["study_sha256"],
        packet=digest,
        rows=len(rows),
        implementation=meta["implementation"],
        sha256=sha256(path.read_bytes()).hexdigest(),
    )
    (dest / "verification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(name, "checks", len(rows), record["sha256"])


def proof(panel):
    folder = panel.path.parent / "alignment" / panel.name
    doc = json.loads((folder / "verification.json").read_bytes())
    path = folder / "switches.csv"
    if (
        doc["group"] != panel.name
        or doc["source"] != panel.audit["manifest"]
        or doc["sha256"] != sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Wrong sensitivity table.")
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != panel.n * len(DIRECTIONS) * len(SOURCES) * 3 or doc["rows"] != len(rows):
        raise ValueError("Incomplete sensitivity table.")
    matrix = []
    for x in SOURCES:
        row = []
        for y in DIRECTIONS:
            cases = r.select(rows, source=x, target=y, subset="all")
            if sorted(int(z["i"]) for z in cases) != list(range(1, panel.n + 1)):
                raise ValueError("Different transition set.")
            for z in cases:
                r.require_equal(float(z["weighted"]) * float(z["top_share"]), z["covered_over_trace"])
                r.require_equal(z["top_share"], panel.get("calibration", i=z["i"])[x])
            row.append(np.mean(r.defined(cases, "weighted")))
        matrix.append(row)
    return doc, np.asarray(matrix)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "summary"))
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--root", type=Path, default=EXPORT)
    parser.add_argument("--out", type=Path, default=r.OUT)
    args = parser.parse_args()
    if args.action == "export":
        export(args.group)
    else:
        summary(args.group, args.root, args.out)
