"""Additional old-only scan at small positive amplitudes, preserving the original grid."""

from argparse import ArgumentParser
from time import monotonic
import numpy as np
import torch

from . import evaluate as ev, generate as gen, probes
from .common import ROOT, artifact, cal, inp, lease, op, restore, run, sources, worker
from .mechanism import PRIMARY

SMALL = tuple(2.0**k for k in (-32, -28, -24, -20, -18, -16, -14, -12, -10, -8, -6))
GRID = (0.0, *SMALL, *ev.GRID[1:])


def destination(pair):
    path = ROOT / "resolution" / (pair.model + "-" + pair.bench) / f"{pair.i:02d}"
    path.mkdir(exist_ok=True, parents=True)
    return path


def triggers(scales):
    """A decision in fold j can only depend on the six original selections for j."""
    if set(scales) != set(PRIMARY) or any(len(row) != 4 for row in scales.values()):
        raise ValueError("All original selections are required.")
    return [any(v[j] == 0.0 for v in scales.values()) for j in range(4)]


def flagged(scales):
    return any(triggers(scales))


def select(kl, task, fold, evaluate, flags=(True,) * 4):
    if len(flags) != 4 or kl.shape != (len(GRID), len(task)) or not np.isfinite(kl).all():
        raise ValueError("Incomplete resolution grid.")
    main = [GRID.index(x) for x in ev.GRID]
    return [
        ev.choose(kl if active else kl[main], task, fold, f, evaluate, grid=GRID if active else ev.GRID)
        for f, active in enumerate(flags)
    ]


def replay(kl, task, fold, matches, flags=(True,) * 4):
    """Replay the old-only search deterministically, including the zero endpoint."""
    if [m.get("fold") for m in matches] != list(range(4)):
        raise ValueError("Invalid supplementary matches.")
    offset = [0] * 4

    def observation(x, included):
        (f,) = set(range(4)) - set(included)
        j = offset[f]
        offset[f] += 1
        steps = matches[f]["trials"]
        if j >= len(steps):
            raise ValueError("Missing calibration trial.")
        a, y = steps[j]
        if a != x or not np.isfinite(y) or y < 0.0:
            raise ValueError("Discrepancy in the calibration search path.")
        # Repeating one number through numpy.mean may move it a final ulp.
        # Preserve the actually recorded scalar for all adaptive comparisons.
        return y

    for f, m in enumerate(matches):
        grid = GRID if flags[f] else ev.GRID
        ys = [ev.cost(kl[GRID.index(x)], task, fold, f) for x in grid]
        if list(m["curve"]) != ys or bool(m["nonmonotone"]) != bool((np.diff(ys) < 0).any()):
            raise ValueError("Inconsistent trial bracket.")
        hit = ev.crossing(ys, ev.TARGET, grid)
        if hit is None:
            if m["trials"] or m["alpha"] is not None or "achieved" in m:
                raise ValueError("Extrapolation without a crossing.")
            continue
        j, x = hit
        left, right = grid[j : j + 2]
        candidates = []
        for t in range(5):
            y = observation(x, [i for i in range(4) if i != f])
            candidates.append((x, y))
            if abs(y - ev.TARGET) <= 0.025 * ev.TARGET:
                break
            if y < ev.TARGET:
                left = x
            else:
                right = x
            x = (left + right) * 0.5
        if len(m["trials"]) != len(candidates):
            raise ValueError("Unexpected trial count.")
        candidates.extend((grid[k], ys[k]) for k in (j, j + 1))
        selected = min(candidates, key=lambda p: abs(p[1] - ev.TARGET))
        if selected != (m["alpha"], m.get("achieved")):
            raise ValueError("Unexpected resolution amplitude.")


def zero_check(be, panel, probe):
    with ev.inject(be, probe, 0.0, panel.depth):
        for f, (_, batch) in panel.groups.items():
            if not torch.equal(batch.hidden(be, panel.depth), panel.ref[f]):
                raise ValueError("The explicitly injected zero is not the old model.")


def original(pair):
    path = artifact(pair.model, pair.bench, pair.i)
    _, fold, identity = gen.inputs(pair, path)
    anchor = inp.sha(path / "anchor.json")
    with np.load(path / "anchor.npz") as f:
        task, nll = f["task"], f["nll"]
    grids, hashes, scales = {}, {}, {}
    for name in PRIMARY:
        meta = path / f"tf-{name}.json"
        rec = ev.saved(meta, identity)
        hashes[name] = inp.sha(meta)
        scales[name] = gen.scales(rec, name, anchor)
        with np.load(meta.with_suffix(".npz")) as z:
            arrays = {k: z[k] for k in z.files}
        gen.replay(task, fold, rec, arrays)
        grids[name] = arrays | {"matches": rec["matches"]}
    signature = dict(original=hashes, anchor=anchor, flags=triggers(scales), source=sources("resolution"))
    return signature, grids, task, fold, nll


def verify(path, name, originals):
    sig, coarse, task, fold, _ = originals
    receipt = path / f"tf-{name}.json"
    rec = ev.saved(receipt, sig)
    if tuple(rec["grid"]) != GRID or rec["name"] != name:
        raise ValueError("Incorrect resolution grid.")
    with np.load(receipt.with_suffix(".npz")) as z:
        arrays = {k: z[k] for k in z.files}
    for key in ("kl", "gain"):
        full = arrays[key]
        original_grid = full[[GRID.index(x) for x in ev.GRID]]
        if (
            not np.array_equal(original_grid, coarse[name][key])
            or not np.isfinite(full).all()
            or full.shape != (len(GRID), len(task))
        ):
            raise ValueError("Changed main measurement.")
        held = arrays["held_" + key]
        if held.shape != task.shape:
            raise ValueError("Incorrect held response length.")
        for f, m in enumerate(rec["matches"]):
            subset = fold == f
            x = m["alpha"]
            if x is None:
                if not np.isnan(held[subset]).all():
                    raise ValueError("Unsupported response.")
            elif not np.isfinite(held[subset]).all():
                raise ValueError("Missing response.")
            elif x in GRID and not np.array_equal(full[GRID.index(x), subset], held[subset]):
                raise ValueError("Different response at an observed grid point.")
            if not sig["flags"][f] and m != coarse[name]["matches"][f]:
                raise ValueError("Changed non-triggering calibration.")
            if not sig["flags"][f] and not np.array_equal(
                held[subset], coarse[name]["held_" + key][subset], equal_nan=True
            ):
                raise ValueError("An unaffected fold changed.")
    if arrays["kl"].min() < -1.0e-11 or np.any(arrays["held_kl"] < -1.0e-11):
        raise ValueError("Negative KL.")
    replay(arrays["kl"], task, fold, rec["matches"], sig["flags"])
    return rec, arrays


def measure_arm(be, group, probe, path, name, originals):
    sig, coarse, task, fold, nll = originals
    start = monotonic()
    kl, gain = (np.empty((len(GRID), len(task))) for _ in range(2))
    for j, x in enumerate(GRID):
        if x in ev.GRID:
            k = ev.GRID.index(x)
            kl[j], gain[j] = coarse[name]["kl"][k], coarse[name]["gain"][k]
        else:
            kl[j], z = group.measure(be, probe, x)
            gain[j] = nll - z

    def measure(x, included):
        return group.measure(be, probe, x, included, True)[0]

    matches = select(kl, task, fold, measure, sig["flags"])
    test_kl, test_gain = np.full((2, len(task)), np.nan)
    for f, m in enumerate(matches):
        x = m["alpha"]
        if x is not None:
            idx = fold == f
            y, z = group.measure(be, probe, x, [f])
            test_kl[idx], test_gain[idx] = y[idx], nll[idx] - z[idx]
    replay(kl, task, fold, matches, sig["flags"])
    out = path / f"tf-{name}.npz"
    ev.save_npz(out, kl=kl, gain=gain, held_kl=test_kl, held_gain=test_gain)
    sec = monotonic() - start
    run.write_json(
        out.with_suffix(".json"),
        dict(identity=sig, arrays=inp.sha(out), grid=GRID, name=name, matches=matches, seconds=sec),
    )
    verify(path, name, originals)
    worker.log(
        "resolution",
        folder=path.parent.name,
        i=path.name,
        arm=name,
        seconds=sec,
        alpha=[m["alpha"] for m in matches],
    )


@torch.inference_mode()
def study(state, pair, arms):
    originals = original(pair)
    sig, coarse, task, fold, nll = originals
    if not any(sig["flags"]):
        raise ValueError("No zero-selected fold for this switch.")
    bank, meta = probes.load(pair)
    restore(state, pair.model, pair.bench, pair.i)
    be = state.backend
    path = destination(pair)
    group = ev.Panel(pair, be)
    group.reference(be)
    if not np.array_equal(group.task, task) or not np.array_equal(group.fold, fold):
        raise ValueError("Changed folds.")
    anchor = artifact(pair.model, pair.bench, pair.i) / "anchor.json"
    expected = inp.read(anchor)
    if group.ids != expected["ids"] or group.fingerprint != expected["fingerprint"]:
        raise ValueError("Different original states on replay.")
    probe = ev.moved(bank["paired"], "cuda")
    start = monotonic()
    zero_check(be, group, probe)
    x = ev.GRID[1]
    kl, z = group.measure(be, probe, x)
    if not (
        np.array_equal(kl, coarse["paired"]["kl"][1]) and np.array_equal(nll - z, coarse["paired"]["gain"][1])
    ):
        raise ValueError("The original positive control did not reproduce.")
    proof = dict(
        identity=sig, anchor=group.fingerprint, zero_exact=True, repeat_exact=x, probes=meta["sha256"]
    )
    with lease(path / "check.lock") as own:
        if own:
            run.write_json(path / "check.json", proof)
    worker.log("checked-resolution", folder=path.parent.name, i=path.name, seconds=monotonic() - start)
    del probe
    for name in arms:
        out = path / f"tf-{name}.json"
        with lease(out.with_suffix(".lock")) as own:
            if not own:
                continue
            if out.exists():
                verify(path, name, originals)
            else:
                measure_arm(be, group, ev.moved(bank[name], "cuda"), path, name, originals)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=inp.MODELS)
    cli.add_argument("pairs", nargs="+")
    cli.add_argument(
        "--arms", nargs="+", choices=PRIMARY, default=("paired", "state", "shuffle", "diff", "current", "all")
    )
    args = cli.parse_args()
    with worker.runtime(args.model) as (be, _):
        be.model.eval()
        state = worker.Checkpoints(be)
        for b, i in cal.stages(args.model, args.pairs):
            study(state, op.Pair(args.model, b, i, i + 1), args.arms)
    worker.log("verified", model=args.model)


if __name__ == "__main__":
    main()
