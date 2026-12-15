"""Study identity, matched inputs and atomic record keeping (no GPU imports)."""

import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import threading
import time

from looplora.crg_scoring import CRG_TASKS as TASKS

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "crg-algorithmic-seed11" / "data-manifest.json"
REFERENCE = HERE.parent / "trace-crg-shared-fisher-seed11" / "report" / "summary.json"
MANIFEST_SHA = "9eaa74307f5e7cbb7e6092d2bbe7e38146e198b6b06fad571b306ba7ddc5d068"
WEIGHT_SHA = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
SNAPSHOT_SHA = "9f1556bdab691d6d4779717054607ddddb79e4e7c1928c011f1b356fd09b78ef"
DEPTHS = (2, 3, 4)
RATES = (2e-6, 5e-6, 1e-5)
SEED = 11
BATCH = 16
CONTEXT = 2048
GATES = ("model.early_exit_gate.bias", "model.early_exit_gate.weight")
PARAMS = 1_434_652_673
ACTIVE = PARAMS - 2049
STAGES = range(11)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    with atomic(path) as tmp:
        tmp.write_text(text + "\n", encoding="utf-8")


_log_lock = threading.Lock()


def log(event, **stats):
    with _log_lock:
        print(json.dumps(dict(time=time.strftime("%FT%TZ", time.gmtime()), event=event, **stats),
                         ensure_ascii=False, allow_nan=False), flush=True)


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def snapshot():
    return Path(os.environ["LOOPLORA_OURO_SNAPSHOT"]).resolve()


def verify_model():
    model = snapshot()
    files = {p.relative_to(model).as_posix(): sha(p) for p in model.rglob("*")
             if p.is_file() and p.suffix in {".py", ".json", ".txt", ".model", ".tiktoken", ".jinja"}}
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != SNAPSHOT_SHA:
        raise ValueError("Ouro model code or tokenizer differs from the pinned implementation")
    if sha(model / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Ouro checkpoint differs from the pinned weights")


def data_dir(root):
    return Path(root) / "crg"


def verify_data(root):
    if sha(ARCHIVE) != MANIFEST_SHA:
        raise ValueError("Archived CRG manifest mismatch")
    reference = read(ARCHIVE)
    manifest = read(data_dir(root) / "manifest.json")
    recorded_python = manifest["source"]["python_version"]
    manifest["source"]["python_version"] = reference["source"]["python_version"]
    if manifest != reference or tuple(manifest["orders"]["algorithmic"]) != TASKS:
        raise ValueError("Reconstructed dataset or task order differs from the archive")
    for task, entry in manifest["tasks"].items():
        for split, meta in entry["splits"].items():
            if sha(data_dir(root) / task / (split + ".jsonl")) != meta["sha256"]:
                raise ValueError(f"Corrupt data for {task}/{split}")
    return recorded_python


def rows(root, task, split):
    path = data_dir(root) / task / (split + ".jsonl")
    reference = read(ARCHIVE)["tasks"][task]["splits"][split]
    if sha(path) != reference["sha256"]:
        raise ValueError(f"Split integrity failure for {task}/{split}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) != reference["count"] or len({r["id"] for r in records}) != len(records):
        raise ValueError(f"Bad record count or duplicate IDs for {task}/{split}")
    return records


def base_budget(stage):
    return read(REFERENCE)["benchmarks"]["crg"]["methods"]["lora"]["training"][str(stage)]


def stage_seed(seed, stage):
    return seed * 1009 + stage


def run_dir(root, seed, depth):
    return Path(root) / f"seed{seed}" / f"d{depth}"


def pilot_dir(root, depth, lr):
    return Path(root) / "pilot" / f"d{depth}-lr{lr:.0e}"


def weights(root, seed, depth, stage):
    if stage == 0:
        return snapshot() / "model.safetensors"
    return run_dir(root, seed, depth) / f"stage-{stage:02d}.safetensors"


def stage_file(folder, stage):
    return folder / f"train-{stage:02d}.json"


def stage_hash(folder, stage):
    if not stage:
        return WEIGHT_SHA
    return read(stage_file(folder, stage))["sha256"]


def training_identity(env):
    core = {name: env["code"][name] for name in ("common.py", "model.py", "train.py")}
    return dict(code=core, shared=env.get("shared", {}), inputs=env["inputs"], python=env["python"],
                torch=env["torch_version"], packages={k: v for k, v in env["packages"].items() if k != "vllm"})


def prefix_length(folder):
    present = [i for i in range(1, 11) if stage_file(folder, i).is_file()]
    if present != list(range(1, len(present)+1)):
        raise ValueError("Stage records must form an uninterrupted prefix")
    return len(present)


def environment():
    import torch
    packages = {}
    for name in ("torch", "transformers", "safetensors", "tokenizers", "huggingface-hub", "triton", "vllm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    gpu = torch.cuda.get_device_properties(0)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, text=True, capture_output=True)
    return dict(packages=packages, torch_version=str(torch.__version__), cuda=torch.version.cuda,
                python=platform.python_version(), gpu=gpu.name, gpu_uuid=str(gpu.uuid),
                git=git.stdout.strip(), code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
                shared={f: sha(HERE.parents[1]/"looplora"/f) for f in
                        ("backends.py", "training.py", "run.py", "crg_scoring.py", "fast_cache.py")},
                inputs=dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA))
