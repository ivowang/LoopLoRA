"""Lossless local storage for the final FP32 master relative to the same stage's BF16 file.

For each FP32 element, save the low half and the residual of the high half relative
to BF16 rounding. Retain exceptions too (including halfway values). Reconstruct the
original header and payload, and compare the full stream to the training SHA-256.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from ..analysis import SEEDS
from ..audit import require
from ..common import (GATES, PARAMS, atomic, lock, log, read, run_dir, sha, stage_file,
                      verify_model, weights)
from ..storage import BLOCK, header, operate, sync_directory
from .trace_data import DEPTHS


def halves(values, bf16, recover):
    """Keep the full 32 bits. Most residuals are zeros, suitable for zstd."""
    ref = np.frombuffer(bf16, dtype="<u2")
    data = np.frombuffer(values, dtype="<u2")
    if recover:
        low, residual = data.reshape(2, -1)
        high = ref + residual - (low >> 15)
        return np.stack((low, high), axis=1).tobytes()
    low, high = data.reshape(-1, 2).T
    residual = high + (low >> 15) - ref
    return low.tobytes() + residual.tobytes()


def transform(fp, ref, recover):
    start = header(fp)
    yield start
    other = header(ref)
    source, base = (json.loads(block[8:]) for block in (start, other))
    source.pop("__metadata__", None)
    base.pop("__metadata__", None)
    require(set(source) == set(base)-set(GATES), "Mismatched tensor keys")
    offset = 0
    for key in sorted(source, key=lambda name: source[name]["data_offsets"][0]):
        master, current = source[key], base[key]
        length = 4*math.prod(master["shape"])
        begin, end = current["data_offsets"]
        require(master["dtype"] == "F32" and current["dtype"] == "BF16"
                and master["shape"] == current["shape"] and (end-begin)*2 == length
                and master["data_offsets"] == [offset, offset+length], f"Bad tensor {key}")
        ref.seek(len(other)+begin)
        for pos in range(0, length, BLOCK):
            size = min(length-pos, BLOCK)
            buf, bf16 = fp.read(size), ref.read(size//2)
            require(len(buf) == size and len(bf16) == size//2, "Truncated tensor")
            yield halves(buf, bf16, recover)
        offset += length
    require(not fp.read(1), "Trailing master bytes")


def encode(source, reference, target):
    with source.open("rb") as fp, reference.open("rb") as ref, target.open("wb") as out:
        with subprocess.Popen(["zstd", "-q", "-1", "-T2", "-c"], stdin=subprocess.PIPE, stdout=out) as z:
            with z.stdin:
                for part in transform(fp, ref, False):
                    z.stdin.write(part)
        require(z.returncode == 0, "Cannot compress master")
        out.flush()
        os.fsync(out.fileno())


def decode(source, reference, expected, target=None):
    digest = hashlib.sha256()
    with reference.open("rb") as ref:
        with subprocess.Popen(["zstd", "-q", "-d", "-c", "--", str(source)], stdout=subprocess.PIPE) as z:
            with z.stdout:
                for part in transform(z.stdout, ref, True):
                    digest.update(part)
                    if target is not None:
                        target.write(part)
        require(z.returncode == 0 and digest.hexdigest() == expected, "Recovered FP32 data changed")


def process(root, directory, seed, d, k, action):
    folder = run_dir(root, seed, d)
    masters = run_dir(directory, seed, d)
    master = masters/f"master-{k}.safetensors"
    target = masters/f"master-{k}.residual.zst"
    stage = read(stage_file(folder, k))
    require((stage["seed"], stage["depth"], stage["stage"]) == (seed, d, k), "Wrong stage")
    expected = stage["master_sha256"]
    reference = weights(root, seed, d, k)
    with lock(masters/".master.lock"):
        if not reference.is_file():
            require(action != "verify", "Restore the final BF16 file with storage restore before verifying a master")
            operate(root, seed, d, k, "restore")
        require(sha(reference) == stage["sha256"], "Incorrect BF16 reference")
        if master.exists():
            require(sha(master) == expected, "Different existing master")
        if action == "pack" and not target.exists():
            require(shutil.disk_usage(masters).free > 4*PARAMS+2**30, "Insufficient temporary space")
            with atomic(target) as tmp:
                encode(master, reference, tmp)
                decode(tmp, reference, expected)
            sync_directory(masters)
        elif action == "restore" and not master.exists():
            require(shutil.disk_usage(masters).free > 4*PARAMS+2**30, "Insufficient master space")
            with atomic(master) as tmp, tmp.open("wb") as stream:
                decode(target, reference, expected, stream)
                stream.flush()
                os.fsync(stream.fileno())
            sync_directory(masters)
        else:
            decode(target, reference, expected)
    log("master_"+action, seed=seed, depth=d, stage=k, sha256=expected, packed_bytes=target.stat().st_size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("pack", "verify", "restore"))
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    cli.add_argument("--stage", type=int, choices=(8, 10), default=8)
    cli.add_argument("--resume-dir", type=Path, required=True)
    args = cli.parse_args()
    verify_model()
    process(args.root, args.resume_dir, args.seed, args.depth, args.stage, args.action)
