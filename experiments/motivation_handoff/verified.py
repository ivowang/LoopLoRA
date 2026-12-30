"""Seal a fixed-checkpoint result only after fresh offline replay of the native scoring and row comparisons."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .archive import TAGS
from .compare import digest
from .prepare import REF
from .training import ARMS, RUNS, read, require, sha

HERE = Path(__file__).parent


def native_check(work, tag, arm, n):
    subprocess.run(["bash", HERE / "run.sh", "audit", tag, "cpu", arm, str(n)],
                   check=True, env=dict(os.environ, WORK=str(work), CUDA_VISIBLE_DEVICES=""))


def stamp(result):
    return dict(source=REF, result=digest(result),
                verifier={name: sha(HERE / name) for name in ("checkpoint.py", "compare.py", "run.sh")})


def assert_checked(folder, result):
    require(stamp(result) == read(folder / "readback.json"), "Unverified or modified checkpoint result")


def verify(work, tag, arm, n):
    require((tag, arm) in RUNS and n in (1000, 256000), "Unknown transfer case")
    folder = work / "recheck" / tag / arm / str(n)
    path = folder / "summary.json"
    result = read(path)
    spec = result["spec"]
    require((spec["tag"], spec["arm"], spec["budget"]) == (tag, arm, n), "Different checkpoint")
    proof = stamp(result)
    native_check(work, tag, arm, n)
    require(proof == stamp(read(path)), "Result or implementation changed during the audit")
    destination = folder / "readback.json"
    if not destination.exists():
        with NamedTemporaryFile("w", dir=folder) as f:
            json.dump(proof, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.link(f.name, destination)
    assert_checked(folder, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag", choices=TAGS)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("n", type=int, choices=(1000, 256000))
    args = cli.parse_args()
    verify(Path(os.environ.get("WORK", Path.home() / "looplm-scaling")).resolve(), **vars(args))
