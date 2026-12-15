"""Lossless local storage of whole BF16 stages relative to the pinned base.

The decompressed stream contains the original safetensors header, followed by
16 MiB XOR blocks of its data section against the base data section. Within a
block, even bytes precede odd bytes. No other trained checkpoint is required.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .analysis import SEEDS
from .common import (DEPTHS, PARAMS, atomic, log, read, run_dir, sha, stage_file, verify_model, weights)

BLOCK = 16*1024**2


def header(stream):
    start = stream.read(8)
    n = int.from_bytes(start, "little")
    if len(start) != 8 or not 1 < n <= 2**20:
        raise ValueError("Invalid safetensors header length")
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated safetensors header")
    return start+data


def transform(source, base, *, recover):
    """Yield the original header and transformed payload without rounding any bits."""
    yield header(source)
    header(base)
    while chunk := base.read(BLOCK):
        diff = source.read(len(chunk))
        if len(chunk) != len(diff) or len(chunk) % 2:
            raise ValueError("Unexpected weight payload length")
        x = np.frombuffer(diff, dtype=np.uint8)
        ref = np.frombuffer(chunk, dtype=np.uint8)
        if recover:
            yield (x.reshape(2, -1).T ^ ref.reshape(-1, 2)).tobytes()
        else:
            yield (x ^ ref).reshape(-1, 2).T.tobytes()
    if source.read(1):
        raise ValueError("Extra data in weight payload")


def encode(source, base, out):
    with source.open("rb") as fp, base.open("rb") as ref, out.open("wb") as target:
        with subprocess.Popen(["zstd", "-q", "-3", "-T2", "-c"], stdin=subprocess.PIPE,
                              stdout=target) as z:
            with z.stdin:
                for block in transform(fp, ref, recover=False):
                    z.stdin.write(block)
        if z.returncode:
            raise RuntimeError("zstd encode failed")
        target.flush()
        os.fsync(target.fileno())


def decode(archive, base, expected, target=None):
    h = hashlib.sha256()
    with base.open("rb") as ref:
        with subprocess.Popen(["zstd", "-d", "-q", "-c", "--", str(archive)], stdout=subprocess.PIPE) as z:
            with z.stdout:
                for block in transform(z.stdout, ref, recover=True):
                    h.update(block)
                    if target is not None:
                        target.write(block)
        if z.returncode or h.hexdigest() != expected:
            raise ValueError("Decompressed weights differ from the recorded checkpoint")


def archive_path(root, seed, depth, stage):
    return run_dir(root/"checkpoint-archive", seed, depth)/f"stage-{stage:02d}.xor.zst"


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def operate(root, seed, d, k, action):
    base = weights(root, seed, d, 0)
    raw = weights(root, seed, d, k)
    archive = archive_path(root, seed, d, k)
    record = read(stage_file(run_dir(root, seed, d), k))
    if (record["seed"], record["depth"], record["stage"]) != (seed, d, k):
        raise ValueError("Checkpoint identity mismatch")
    expected = record["sha256"]
    if action == "pack" and archive.exists() and raw.exists() and sha(raw) != expected:
        raise ValueError("Existing weights differ from the checkpoint already archived")
    if action == "pack" and not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(archive.parent).free < 2*PARAMS + 8*1024**3:
            raise OSError("Insufficient archive workspace")
        with atomic(archive) as tmp:
            encode(raw, base, tmp)
            decode(tmp, base, expected)
        sync_directory(archive.parent)
    elif action == "restore" and not raw.exists():
        if shutil.disk_usage(raw.parent).free < 2*PARAMS + 4*1024**3:
            raise OSError("Insufficient restoration workspace")
        with atomic(raw) as tmp, tmp.open("wb") as fp:
            decode(archive, base, expected, fp)
            fp.flush()
            os.fsync(fp.fileno())
        sync_directory(raw.parent)
    elif action == "restore":
        if sha(raw) != expected:
            raise ValueError("Refusing to overwrite different existing weights")
    else:
        decode(archive, base, expected)
    log(action, seed=seed, depth=d, stage=k, sha256=expected,
        packed_bytes=archive.stat().st_size if archive.exists() else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("pack", "verify", "restore"))
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--depths", type=int, choices=(1, *DEPTHS), nargs="+", default=DEPTHS)
    cli.add_argument("--stages", type=int, choices=range(1, 11), nargs="+", default=range(1, 10))
    args = cli.parse_args()
    verify_model()
    for depth in args.depths:
        for stage in args.stages:
            operate(args.root, args.seed, depth, stage, args.action)
