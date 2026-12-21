"""Fresh vLLM generations for near-zero supplementary estimates. Never replace a primary."""

from argparse import ArgumentParser
from importlib.metadata import version
from time import monotonic
from uuid import uuid4
import re

import numpy as np
import torch

from . import evaluate as ev, resolution as r, generate as gen, probes, sensitivity
from .common import artifact, cal, inp, lease, op, run, sources, worker


def identity(path, arm, originals, proof):
    if arm not in gen.ARMS:
        raise ValueError("Unexpected supplementary condition.")
    scales = [0.0] * 4
    receipt = None
    if arm != "zero":
        rec, _ = r.verify(path, arm, originals)
        if [m["fold"] for m in rec["matches"]] != list(range(4)):
            raise ValueError("Misordered supplement.")
        scales = [m["alpha"] for m in rec["matches"]]
        receipt = inp.sha(path / f"tf-{arm}.json")
    return dict(
        original=originals[0],
        name=arm,
        preflight=proof[0],
        version=proof[1],
        curve=receipt,
        alphas=scales,
        source=sources("resolution_decode", "generate", "sensitivity")
        | {"native": inp.sha(inp.HERE / "generate.py")},
    )


def check(path, signature, fingerprints, probes_digest):
    proof = inp.read(path / "check.json")
    expected = dict(
        identity=signature,
        anchor=fingerprints,
        zero_exact=True,
        repeat_exact=ev.GRID[1],
        probes=probes_digest,
    )
    if proof != expected:
        raise ValueError("Original states, injected zero or positive control not verified.")


def save(path, arm, sig, rows, fold, raw, half, start):
    vals, points = gen.grade(rows, fold, (sig["main"] if half else sig)["alphas"], raw)
    label = "half" if half else "gen"
    name = "half-" + arm if half else arm
    output = path / f"{label}-{arm}.json"
    dest = path / "predictions" / f"{name}.json"
    run.write_json(dest, raw)
    ev.save_npz(output.with_suffix(".npz"), score=vals)
    secs = monotonic() - start
    run.write_json(
        output,
        dict(
            identity=sig,
            raw=inp.sha(dest),
            arrays=inp.sha(output.with_suffix(".npz")),
            tasks=points,
            seconds=secs,
        ),
    )
    worker.log(
        "resolution-" + label,
        folder=path.parent.parent.name,
        i=path.parent.name,
        arm=arm,
        seconds=secs,
        answers=int(np.isfinite(vals).sum()),
    )


SETTINGS = (
    *run.EVALUATOR_SETTINGS,
    "max_length",
    "train_depth",
    "model",
    "dtype",
    "cache_dir",
    "method",
    "rank",
    "half_life",
    "continuation",
    "eval_batch",
    "max_new_tokens",
)


def check_config(engine, pair):
    config = inp.config(pair.model, pair.bench)
    if any(getattr(engine.config, k) != getattr(config, k) for k in SETTINGS):
        raise ValueError("Unexpected generation config.")


def finished(folder, identities):
    summary = folder / "decoded.json"
    if not summary.exists():
        return None
    m = inp.read(summary)
    if m["signatures"] != identities or not re.fullmatch("attempt-[0-9a-f]{32}", m["attempt"]):
        raise ValueError("Different supplementary generation.")
    target = folder / m["attempt"]
    if set(m["receipts"]) != {f"{b}-{a}.json" for a in identities for b in ("gen", "half")}:
        raise ValueError("Incomplete decode manifest.")
    for filename, digest in m["receipts"].items():
        inp.require_digest(target / filename, digest)
    return target


def fresh(folder):
    target = folder / ("attempt-" + uuid4().hex)
    (target / "predictions").mkdir(parents=True)
    return target


def finish(folder, path, signatures):
    records = {f"{b}-{a}.json": inp.sha(path / f"{b}-{a}.json") for a in signatures for b in ("gen", "half")}
    run.write_json(folder / "decoded.json", dict(attempt=path.name, signatures=signatures, receipts=records))


def study(engine, pair):
    check_config(engine, pair)
    proof = gen.guard(pair.model, pair.bench)
    if version("vllm") != proof[1]:
        raise ValueError("Unexpected vLLM build.")
    main = artifact(pair.model, pair.bench, pair.i)
    path = r.destination(pair)
    rows, fold, _ = gen.inputs(pair, main, engine.tokenizer)
    name = pair.order[pair.i]
    new = {name: rows[name]}
    subset = fold[-len(new[name]) :]
    bank, meta = probes.load(pair)
    originals = r.original(pair)
    check(path, originals[0], inp.read(main / "anchor.json")["fingerprint"], meta["sha256"])
    signatures = {a: identity(path, a, originals, proof) for a in gen.ARMS}
    with lease(path / "decode.lock") as own:
        if not own:
            raise RuntimeError("Another decoder owns this entire switch.")
        out = finished(path, signatures)
        make = out is None
        if make:
            out = fresh(path)
            engine.anchor(pair.old)
        for arm, sig in signatures.items():
            if make:
                start = monotonic()
                raw = gen.decode_panel(engine, rows, fold, bank.get(arm), sig["alphas"])
                save(out, arm, sig, rows, fold, raw, False, start)
            gen.validated(out, arm, sig, rows, fold)
        for arm, sig in signatures.items():
            half = sensitivity.signature(out, arm, sig)
            if make:
                start = monotonic()
                raw = sensitivity.smaller(engine, new, subset, bank.get(arm), sig["alphas"])
                save(out, arm, half, new, subset, raw, True, start)
            sensitivity.verified(out, arm, half, new, subset)
        if make:
            finish(path, out, signatures)
            finished(path, signatures)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=inp.MODELS)
    cli.add_argument("pairs", nargs="+")
    args = cli.parse_args()
    engine = None
    for b, i in cal.stages(args.model, args.pairs):
        gen.guard(args.model, b)
        if engine is None:
            engine = gen.Decoder(args.model, b)
            torch.set_num_threads(1)
        study(engine, op.Pair(args.model, b, i, i + 1))
    worker.log("verified", model=args.model)


if __name__ == "__main__":
    main()
