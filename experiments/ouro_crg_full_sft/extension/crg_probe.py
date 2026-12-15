"""Apply the already specified first-row diagnostic to the additional single-loop weights."""

import argparse
import gzip
import json
from pathlib import Path

from ..analysis import SEEDS
from ..audit import require
from ..common import (atomic, digest, environment, log, read, rows, run_dir, sha, stage_file,
                      training_identity, verify_data, verify_model, weights)
from ..matrix_analysis import PREFIX_SHA, ROTATE
from ..matrix_probe import collect, prefixes
from ..model import load, load_stage


def run(root, seed):
    verify_model()
    verify_data(root)
    env = environment()
    folder = run_dir(root, seed, 1)
    config = read(folder/"config.json")
    require(config["seed"] == seed and config["depth"] == 1 and
            training_identity(config["environment"]) == training_identity(env), "Wrong single-loop run")
    data = rows(root, ROTATE, "test")
    backend = load(1)
    inputs = prefixes(backend.tokenizer, data)
    require(digest(inputs) == PREFIX_SHA, "Different probe prefixes")
    points = {}
    for k in (8, 9, 10):
        path = weights(root, seed, 1, k)
        receipt = read(stage_file(folder, k))
        require((receipt["depth"], receipt["stage"], receipt["seed"], receipt["sha256"]) ==
                (1, k, seed, sha(path)), "Wrong probe weights")
        load_stage(backend, path)
        raw = collect(backend, 1, inputs)
        points[k] = dict(sha256=receipt["sha256"],
                         rows=[dict(id=x["id"], **y) for x, y in zip(data, raw, strict=True)])
        log("one_loop_first_row", seed=seed, stage=k, count=len(raw), eos=sum(p["argmax"] == 0 for p in raw))
    payload = dict(seed=seed, task=ROTATE, environment=env, eos=0, newline=198, by_depth={1: points},
                   prefixes_sha256=PREFIX_SHA, script_sha256=sha(Path(__file__)))
    with atomic(folder/"first-row.json.gz") as tmp:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as fp:
            fp.write(json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = cli.parse_args()
    for seed in args.seeds:
        run(args.root, seed)
