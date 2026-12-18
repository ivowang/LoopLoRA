"""Reproduce a committed Inkling Fisher boundary without running an optimizer."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import torch
from experiments.ouro_crg_full_sft.common import sha, write
from experiments.ouro_peft_order.train import factors, save
from . import calibration_replay, engine, inkling, train
from .protocol import ARMS, SEED, TAGS, check, root, settings


def column_hash(matrices):
    check(len(matrices) == 24, "Expected all 24 Inkling Q/V matrices")
    h = hashlib.sha256()
    for m in matrices:
        check(m.dtype == torch.float32 and m.shape == (2304, 24) and torch.isfinite(m).all(),
              "Inkling Fisher column")
        h.update(m.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def replay(tag, arm, stage):
    from .ledger import dependencies
    check(tag in TAGS[1:] and arm in ARMS[1:] and 1 <= stage <= len(settings(tag)[2]),
          "Invalid Inkling boundary")
    identity = dependencies(tag, archived=True)
    rec, weights, hist, anchor, tip = calibration_replay.committed(tag, arm, stage)
    orig = rec["calibration"]
    check(orig and orig["retries"] and orig["task"] == settings(tag)[2][stage-1],
          "Expected a committed fallback")
    base = root()/"diagnostics"/tag/"calibration"/arm/f"{stage:02d}"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix=f"{tip['step']:06}-", dir=base))
    print("Replay directory", work)
    solve = engine.principal
    captured = []
    calls = 0

    def observe(original, rows, rank, record):
        nonlocal calls
        calls += 1

        def collect(matrix, value, meta):
            x = matrix.detach().cpu().contiguous().clone()
            y = value.detach().cpu().contiguous().clone()
            name = f"{len(captured):03d}.pt"
            digest = save(work/name, dict(matrix=x, kept=y))
            captured.append(dict(sha256=digest, call=calls, file=name,
                                 input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                                 output_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest(), **meta))
            record(matrix, value, meta)

        return solve(original, rows, rank, collect)

    with inkling.session():
        # The training loader activates native dispatch and TRACE vocabulary offload.
        backend = train.initialize(tag)
        data = engine.train_data(tag, backend)
        e = engine.Engine(tag, False, backend)
        e.stage = stage
        e.bank.restore(weights)
        for part, previous in zip(e.bank.parts(), hist, strict=True):
            part.history = [h.to(part._anchor, copy=True) for h in previous[:-1]]
            part._active = True
            part.branches[-1].requires_grad_(True)
        examples = [data[stage-1][i] for i in orig["indices"]]
        with patch.object(engine, "principal", observe):
            info = e.calibrate(examples)
        e.check_base()
        check(engine.hashes(factors(e.bank)) == rec["branches"], "Calibration changed branches")
        check(set(info) | {"task", "indices"} == set(orig) and len(captured) == len(orig["retries"])
              and all(json.loads(json.dumps(v)) == orig[k] for k,v in info.items() if k != "seconds"),
              "Calibration receipt changed")
        got = [p.history[-1].detach().cpu() for p in e.bank.parts()]
        expected = [h[-1] for h in hist]
        check(all(torch.equal(a, b) for a,b in zip(expected, got, strict=True))
              and column_hash(got) == column_hash(expected), "Changed Fisher history")
    report = dict(tag=tag, arm=arm, stage=stage, task=orig["task"], record=anchor, rows=orig["rows"],
                  step=rec["step"], snapshot=tip, seed=SEED*1009+stage+7, principal_calls=calls,
                  code=sha(Path(__file__)), loader=sha(Path(calibration_replay.__file__)), identity=identity,
                  gpu=str(torch.cuda.get_device_properties(0).uuid), tokens=orig["tokens"],
                  branches=rec["branches"], columns_sha256=column_hash(got), matrices=len(got),
                  exact=True, replayed_fallbacks=captured)
    write(work/"replay.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS[1:])
    cli.add_argument("arm", choices=ARMS[1:])
    cli.add_argument("stage", type=int)
    args = cli.parse_args()
    replay(args.tag, args.arm, args.stage)
