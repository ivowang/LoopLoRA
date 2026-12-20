"""Measure CPU thread sensitivity on captured Fisher SVDs, after strict verification."""
from argparse import ArgumentParser
import hashlib
import json
import os
import subprocess
import sys

import torch

from experiments.ouro_crg_full_sft.common import read, sha
from experiments.ouro_peft_scaling.stable import svd_rows
from .ledger import directory, verify_replay
from .protocol import ARMS, HERE, TAGS, check, root
from .variant import archive_name


def checksum(matrix):
    return hashlib.sha256(matrix.numpy().tobytes()).hexdigest()


def measure(folder, entry):
    source = folder / entry["file"]
    check(sha(source) == entry["sha256"], "Changed replay capture")
    saved = torch.load(source, map_location="cpu", weights_only=True)
    matrix, expected = saved["matrix"], saved["kept"]
    check(checksum(matrix) == entry["input_sha256"] and checksum(expected) == entry["output_sha256"],
          "Changed SVD input or output")
    observed, stats = svd_rows(matrix, entry["rank"])
    check(observed.shape == expected.shape and observed.dtype == expected.dtype == torch.float32,
          "Different SVD layout")
    diff = (observed.double() - expected.double()).abs()
    changed = diff.nonzero()
    examples = []
    for i, j in changed[:5].tolist():
        x, y = expected[i, j], observed[i, j]
        examples.append(dict(row=i, column=j, expected=x.item(), observed=y.item(),
                             neighbor=bool(torch.nextafter(x, y) == y)))
    norm = expected.double().norm().item()
    return dict(call=entry["call"], index=entry["index"], entries=expected.numel(),
                output_sha256=checksum(observed), trace=stats, unequal=len(changed),
                max_abs=diff.max().item(), relative_frobenius=diff.norm().item()/norm if norm else None,
                mismatch=examples)


def run(tag, arm, stage, worker=False):
    threads = torch.get_num_threads()
    check(threads in ((1, 2, 3) if worker else (3,)) and
          all(os.getenv(k) == str(threads) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")),
          "Use the original OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 for the verification process")
    receipt = HERE/"diagnostics"/archive_name(tag)/f"{arm}-{stage:02d}-replay.json"
    report = read(receipt)
    if worker:
        where = root()/"diagnostics"/tag/"calibration"/arm/f"{stage:02d}"
        folder = next(p.parent for p in where.glob("*/replay.json") if sha(p) == sha(receipt))
        return dict(threads=threads,
                    matrices=[measure(folder, e) for e in report["replayed_fallbacks"]])

    record = read(directory(tag, arm)/"records"/f"{report['step']:06d}.json")
    check(record["stage"] == stage and verify_replay(tag, arm, record) == sha(receipt),
          "Original three-thread verification failed")
    trials = []
    for n in (1, 2, 3):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n))
        cmd = [sys.executable, "-B", "-m", __spec__.name, tag, arm, str(stage), "--worker"]
        trial = json.loads(subprocess.check_output(cmd, env=env))
        check(trial["threads"] == n, "Unexpected CPU thread count")
        if n == 3:
            for measured, entry in zip(trial["matrices"], report["replayed_fallbacks"], strict=True):
                check(measured["output_sha256"] == entry["output_sha256"], "Reference SVD changed")
        trials.append(trial)
    return dict(tag=tag, arm=arm, stage=stage, replay_sha256=sha(receipt), trials=trials)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS)
    cli.add_argument("arm", choices=ARMS[1:])
    cli.add_argument("stage", type=int, choices=range(1, 11))
    cli.add_argument("--worker", action="store_true", help="internal subprocess for one thread setting")
    print(json.dumps(run(**vars(cli.parse_args())), allow_nan=False, indent=2, sort_keys=True))
