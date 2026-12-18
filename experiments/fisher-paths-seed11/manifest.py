"""Static evidence shared by the report generator, plotting environment and SwanLab uploader."""

from hashlib import sha256
import json
from itertools import product
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = Path(os.environ.get("LOOPLORA_FISHER_PATHS_BUNDLE", HERE)).expanduser().resolve()


def files(directory):
    paths = [
        directory / f
        for f in ("cells.csv", "task-differences.csv", "intervals.csv", "directions.csv", "summary.json")
    ]
    for model, bench in product(("inkling", "ouro"), ("trace", "crg")):
        name = f"{model}-{bench}"
        paths.append(directory.parent / "logs" / f"{name}.json")
        for arm in ("prediction-only", "final-local", "multi-local"):
            paths.append(directory / name / f"{arm}.json")
    return paths


def digests(directory):
    return {
        str(path.relative_to(directory.parent)): sha256(path.read_bytes()).hexdigest() for path in files(directory)
    }


def seal(directory):
    target = directory / "checksums.json"
    data = digests(directory)
    target.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def verify(directory):
    if json.loads((directory / "checksums.json").read_bytes()) != digests(directory):
        raise ValueError("Rebuild the report from the measured files. One or more aggregate inputs changed.")


def retest_digests(directory):
    return {
        name: sha256((directory / name / "terminal.json").read_bytes()).hexdigest()
        for name in ("ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg")
    }


def seal_retests(directory):
    payload = json.dumps(retest_digests(directory), sort_keys=True, indent=2)
    (directory / "terminal-checksums.json").write_text(payload + "\n")


def verify_retests(directory):
    if json.loads((directory / "terminal-checksums.json").read_bytes()) != retest_digests(directory):
        raise ValueError("Recheck both terminal generations for all four groups.")
