"""Cross-method descriptive statistics on the common unregularized calibration anchors."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import torch

from looplora import run
from . import calibrate as cal
from . import inputs as inp
from . import updates as op


def exposure(a, b, frame, eigenvalues):
    """Response to the leading modes and the uniform input-orientation expectation."""
    energy = op.energy(a, b)
    response = (b @ (a @ frame)).square().sum(0)
    return dict(energy=energy, inside=float(response.sum()),
                exposure=float(response @ eigenvalues),
                isotropic=energy*float(eigenvalues.sum())/a.size(1))


def overlap(q, r):
    if q.shape != r.shape or q.ndim != 2:
        raise ValueError("The subspaces must have the same ambient dimension and rank.")
    return float((q.T @ r).square().sum()/q.size(1))


def describe(model, bench, i):
    anchor = op.Pair(model, bench, i, i+1)
    frames = dict(zip(op.DIRECTIONS, anchor.frames.split(op.Q, dim=2), strict=True))
    receipt = cal.destination(model, bench, i).with_suffix(".json")
    stats = inp.read(receipt)["stats"]
    spectra = {key: torch.tensor(value["spectrum"], dtype=torch.float64) for key, value in stats.items()}
    spectra["own"] = torch.ones(len(anchor.keys), op.Q, dtype=torch.float64)
    base = dict(model=model, bench=bench, i=i, old=anchor.tasks[0], new=anchor.tasks[1])
    groups = {"all": list(range(len(anchor.keys)))}
    for target in ("q_proj", "v_proj"):
        groups[target] = [index for index, key in enumerate(anchor.keys) if key.endswith(target)]
    if len(groups["q_proj"])*2 != len(anchor.keys) or len(groups["v_proj"])*2 != len(anchor.keys):
        raise ValueError("The projection manifest does not have the expected Q/V pairs.")
    angles, modes, rows, updates = [], [], [], []
    signatures = {}
    for subset, indices in groups.items():
        for x, y in combinations(frames, 2):
            scores = [overlap(frames[x][p], frames[y][p]) for p in indices]
            angles.append(base | dict(subset=subset, left=x, right=y, overlap=sum(scores)/len(indices),
                                      random=op.Q/anchor.frames.size(1)))
        for label, s in stats.items():
            trace = sum(s["trace"][p] for p in indices)
            leading = float(spectra[label][indices].sum())
            modes.append(base | dict(subset=subset, label=label, trace=trace, captured=leading/trace))
    for arm in inp.ARMS:
        pair = anchor if arm == inp.BASE else op.Pair(model, bench, i, i+1, arm)
        if pair.keys != anchor.keys:
            raise ValueError("Incompatible projection order.")
        signatures[arm] = pair.signature()
        for label, table in frames.items():
            scores = [exposure(*pair.delta[key], table[p], spectra[label][p]) for p, key in enumerate(pair.keys)]
            for subset, indices in groups.items():
                result = {key: sum(scores[p][key] for p in indices) for key in scores[0]}
                if min(result["energy"], result["isotropic"]) <= 0:
                    raise ValueError("No update energy.")
                rows.append(base | dict(subset=subset, arm=arm, label=label,
                                        fraction=result["inside"]/result["energy"],
                                        enrichment=result["exposure"]/result["isotropic"], **result))
        updates.append(base | dict(arm=arm, energy=sum(op.energy(*v) for v in pair.delta.values())))
    return dict(base=base, signatures=signatures, calibration=inp.sha(receipt), source=inp.sha(Path(__file__)),
                angles=angles, modes=modes, exposures=rows, updates=updates)


def store(model, bench, i):
    destination = inp.ROOT / "geometry" / f"{model}-{bench}" / f"{i:02}.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    info = describe(model, bench, i)
    run.write_json(destination, info)
    print(model, bench, i, info["base"]["old"],
          {s["arm"]: round(s["fraction"], 5) for s in info["exposures"]
           if s["subset"] == "all" and s["label"] == "joint"}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for b, i in cal.stages(args.model, args.pairs):
        store(args.model, b, i)
