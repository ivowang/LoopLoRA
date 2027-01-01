"""Split-independent IO. Dictionary insertion order is significant for some code tests."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path


def root():
    return Path(os.environ["PS_ROOT"])


def data_root():
    return Path(os.environ["PS_DATA"])


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def sha(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, obj):
    with atomic(path) as p:
        p.write_text(encode(obj) + "\n")


def dump(path, rows):
    with atomic(path) as p:
        with p.open("w") as f:
            for r in rows:
                f.write(encode(r) + "\n")


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def manifest():
    return json.loads((root() / "corpus" / "manifest.json").read_text())


def verifier_hash():
    sources = ("code_judge.py", "_code_worker.py", "instructions.py", "math_judge.py", "scoring.py")
    return digest({name: sha(Path(__file__).parent / name) for name in sources})


def verified_corpus():
    receipt = json.loads((root() / "corpus" / "audit.json").read_text())
    if receipt["manifest"] != digest(manifest()) or any(
        x["failures"] for x in receipt["checks"].values()
    ):
        raise ValueError("Unverified corpus")
    if receipt["base_weights"] != sha(Path(os.environ["BASE_MODEL"]) / "model.safetensors"):
        raise ValueError("Model checksum differs from the data audit")
    if receipt["verifier"] != verifier_hash():
        raise ValueError("Verifier changed after data audit")
    return receipt


def subset(split):
    sel = manifest()["splits"][split]
    path = root() / "corpus" / f"{split}.jsonl"
    if sha(path) != sel["sha256"]:
        raise ValueError(f"Changed data {split}")
    return load(path)
