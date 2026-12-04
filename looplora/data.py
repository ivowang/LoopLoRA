"""Prepare the TRACE data and record the exact split digests."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import heapq
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from looplora.scoring import task_metric

CACHE_DIR = Path(os.environ.get("LOOPLORA_DATA_CACHE", Path.home() / ".cache/looplora"))
ORDERS = {
    "trace": {
        "order1": ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten"),
        "order2": ("NumGLUE-cm", "NumGLUE-ds", "FOMC", "20Minuten", "C-STANCE", "Py150", "MeetingBank", "ScienceQA"),
    },
}
DEFAULT_TRAIN = 1000
SPLITS = ("train", "calibration", "dev", "test")
TRACE_DRIVE_ID = "1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV"
TRACE_RELEASE = "LLM-CL-Benchmark_5000"
TRACE_ARCHIVE_SIZE = 80_126_476
TRACE_ARCHIVE_SHA256 = "11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8"
TRACE_EVALUATION_REVISION = "462e39f616134f4f819efeb3baea8638c03c7db4"

@dataclass
class TaskData:
    source: dict
    splits: dict[str, Iterable[dict]]
    dev_split: str | None
    test_split: str


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _range_download(url: str, output, size: int) -> None:
    chunk_size = 4 * 1024**2

    def read_chunk(start: int) -> bytes:
        end = min(start + chunk_size, size) - 1
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=40) as source:
                    if source.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError(f"Unexpected HTTP range response for bytes {start}-{end} from {url}")
                    chunk = source.read()
                if len(chunk) != end - start + 1:
                    raise OSError(f"Incomplete HTTP range for bytes {start}-{end} from {url}")
                return chunk
            except OSError:
                if attempt == 2:
                    raise
        raise AssertionError("Unreachable download attempt")

    with ThreadPoolExecutor(max_workers=6) as executor:
        for chunk in executor.map(read_chunk, range(0, size, chunk_size)):
            output.write(chunk)


def _download(url: str, cache_dir: Path, filename: str, sha256: str, *, size: int | None = None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if path.is_file() and _sha256(path) == sha256:
        return path
    with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{filename}.", delete=False) as output:
        temporary = Path(output.name)
        try:
            if size is None:
                with urlopen(url, timeout=90) as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
            else:
                _range_download(url, output, size)
            output.flush()
            if _sha256(temporary) != sha256:
                raise ValueError(f"SHA-256 mismatch for {url}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def _trace_records(archive: Path, task: str, split: str, member: str) -> Iterable[dict]:
    with ZipFile(archive) as handle:
        rows = json.loads(handle.read(member))
    for row, item in enumerate(rows):
        prompt = item["prompt"]
        answer = item["answer"]
        if prompt.strip() and answer.strip():
            yield {"id": f"{task}:{split}:{row}", "prompt": prompt, "target": answer}


def _trace_archive(cache_dir: Path) -> Path:
    url = f"https://drive.usercontent.google.com/download?id={TRACE_DRIVE_ID}&export=download&confirm=t"
    return _download(url, cache_dir / "sources", "TRACE-Benchmark.zip", TRACE_ARCHIVE_SHA256, size=TRACE_ARCHIVE_SIZE)


def _load_trace(task: str, archive: Path) -> TaskData:
    members = {
        split: f"TRACE-Benchmark/{TRACE_RELEASE}/{task}/{split}.json"
        for split in ("train", "eval", "test")
    }
    return TaskData(
        {
            "url": f"https://drive.google.com/file/d/{TRACE_DRIVE_ID}/view",
            "upstream": f"https://github.com/BeyonderXX/TRACE/tree/{TRACE_EVALUATION_REVISION}",
            "revision": TRACE_ARCHIVE_SHA256,
            "metric_revision": TRACE_EVALUATION_REVISION,
            "release": TRACE_RELEASE,
            "members": members,
            "record_id": "Zero-based row in the archive JSON list",
        },
        {split: _trace_records(archive, task, split, member) for split, member in members.items()},
        "eval",
        "test",
    )


def _priority(seed: int, task: str, record: dict) -> bytes:
    return hashlib.sha256(f"{seed}\0{task}\0{record['id']}".encode()).digest()


def _cap(records: list[dict], count: int | None, seed: int, task: str) -> list[dict]:
    if count is None or len(records) <= count:
        return records
    return heapq.nsmallest(count, records, key=lambda record: _priority(seed, task, record))


def _prompt_hash(record: dict) -> bytes:
    return hashlib.sha256(record["prompt"].strip().encode()).digest()


def _split_records(
    task: str, data: TaskData, seed: int, caps: dict[str, int | None]
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    test = list(data.splits[data.test_split])
    blocked = {_prompt_hash(record) for record in test}
    dev = []
    if data.dev_split is not None:
        dev = [record for record in data.splits[data.dev_split] if _prompt_hash(record) not in blocked]
        blocked.update(map(_prompt_hash, dev))
    dev_source = data.dev_split if dev else "train"
    dev_count = (256 if caps["dev"] is None else caps["dev"]) if dev_source == "train" else 0
    max_train = caps["train"]
    max_calibration = caps["calibration"]
    assert max_train is not None and max_calibration is not None
    eligible = 0

    def training_pool() -> Iterable[dict]:
        nonlocal eligible
        for record in data.splits["train"]:
            fingerprint = _prompt_hash(record)
            if fingerprint not in blocked:
                blocked.add(fingerprint)
                eligible += 1
                yield record

    pool_size = max(1, max_train + max_calibration + dev_count)
    selected = heapq.nsmallest(pool_size, training_pool(), key=lambda record: _priority(seed, task, record))
    if dev_source == "train":
        dev_count = min(dev_count, max(1, eligible // 5), max(0, eligible - 1))
        dev = selected[:dev_count]
    else:
        dev = _cap(dev, caps["dev"], seed, task)
    # Small official training splits still need a supervised example after reservation.
    keep_train = int(max_train > 0)
    calibration_count = min(max_calibration, max(0, eligible - dev_count - keep_train))
    train_start = dev_count + calibration_count
    splits = {
        "train": selected[train_start : train_start + max_train],
        "calibration": selected[dev_count:train_start],
        "dev": dev,
        "test": _cap(test, caps["test"], seed, task),
    }
    source_splits = {"train": "train", "calibration": "train", "dev": dev_source, "test": data.test_split}
    return splits, source_splits


def _write_split(path: Path, records: list[dict], source_split: str) -> dict:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return {"count": len(records), "sha256": _sha256(path), "source_split": source_split}


def prepare_suite(
    suite: str,
    output_dir: Path,
    seed: int = 11,
    *,
    cache_dir: Path = CACHE_DIR,
    archive: Path | None = None,
    train_cap: int | None = None,
    calibration_cap: int | None = None,
    dev_cap: int | None = None,
    test_cap: int | None = None,
) -> dict:
    """Prepare TRACE and publish its manifest after every split is written."""
    orders = ORDERS[suite]
    caps = {
        "train": DEFAULT_TRAIN if train_cap is None else train_cap,
        "calibration": 128 if calibration_cap is None else calibration_cap,
        "dev": dev_cap,
        "test": test_cap,
    }
    if any(cap is not None and cap < 0 for cap in caps.values()):
        raise ValueError("Split caps must be nonnegative")

    if archive is None:
        archive = _trace_archive(Path(cache_dir))
    elif _sha256(archive) != TRACE_ARCHIVE_SHA256:
        raise ValueError(f"SHA-256 mismatch for the TRACE archive {archive}.")
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "suite": suite,
        "profile": "benchmark",
        "seed": seed,
        "orders": {order: list(tasks) for order, tasks in orders.items()},
        "caps": caps,
        "split_policy": "Official test, official dev if disjoint, then SHA-256-ranked training pool",
        "tasks": {},
    }
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}.") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        for task in dict.fromkeys(task for order in orders.values() for task in order):
            source = _load_trace(task, archive)
            splits, source_splits = _split_records(task, source, seed, caps)
            task_dir = stage / task
            task_dir.mkdir()
            manifest["tasks"][task] = {
                "source": source.source,
                "metric": task_metric(task),
                "splits": {
                    split: _write_split(task_dir / f"{split}.jsonl", records, source_splits[split])
                    for split, records in splits.items()
                },
            }
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(output_dir)
        except OSError:
            existing = output_dir / "manifest.json"
            if not existing.is_file() or existing.read_bytes() != manifest_path.read_bytes():
                raise
            for task, info in manifest["tasks"].items():
                for split, expected in info["splits"].items():
                    if _sha256(output_dir / task / f"{split}.jsonl") != expected["sha256"]:
                        raise ValueError(f"Existing output differs from its manifest: {task}/{split}.jsonl")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a dataset manifest and JSONL splits")
    prepare.add_argument("--suite", required=True, choices=ORDERS)
    prepare.add_argument("--output-dir", required=True, type=Path)
    prepare.add_argument("--cache-dir", default=CACHE_DIR, type=Path)
    prepare.add_argument("--archive", type=Path, help="Use a local copy of the official TRACE ZIP.")
    prepare.add_argument("--seed", default=11, type=int)
    for split in SPLITS:
        prepare.add_argument(f"--{split}-cap", type=int)
    args = vars(parser.parse_args(argv))
    args.pop("command")
    manifest = prepare_suite(**args)
    counts = {
        task: {split: info["count"] for split, info in details["splits"].items()}
        for task, details in manifest["tasks"].items()
    }
    print(json.dumps({"manifest": str(args["output_dir"] / "manifest.json"), "counts": counts}))


if __name__ == "__main__":
    main()
