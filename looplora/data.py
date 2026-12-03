"""Prepare immutable, portable data manifests for the LoopLoRA experiments."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import heapq
from itertools import chain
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
    "pilot": {"forward": ("snli", "trec"), "reverse": ("trec", "snli")},
    "trace": {
        "order1": ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten"),
        "order2": ("NumGLUE-cm", "NumGLUE-ds", "FOMC", "20Minuten", "C-STANCE", "Py150", "MeetingBank", "ScienceQA"),
    },
}
DEFAULT_TRAIN = 1000
SPLITS = ("train", "calibration", "dev", "test")
SNLI_REPO = "stanfordnlp/snli"
SNLI_REVISION = "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b"
SNLI_LABELS = ("entailment", "neutral", "contradiction")
SNLI_SHA256 = {
    "train": "ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620",
    "validation": "00f5ed8deaed007fef3022f0215b287efbab815b1bb31ac3f3ff4f4129d41ffe",
    "test": "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c",
}
TREC_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC"
TREC_LABELS = ("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM")
TREC_FILES = {
    "train": ("train_5500.label", "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3"),
    "test": ("TREC_10.label", "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e"),
}

TRACE_DRIVE_ID = "1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV"
TRACE_RELEASE = "LLM-CL-Benchmark_5000"
TRACE_ARCHIVE_SIZE = 80_126_476
TRACE_ARCHIVE_SHA256 = "11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8"
TRACE_EVALUATION_REVISION = "462e39f616134f4f819efeb3baea8638c03c7db4"

OLORA_REVISION = "07117e1fc4a5f5ad9308a815a42cee8f46502dc8"
OLORA_INSTRUCTIONS_SHA256 = "045a216e065357c42a6970cf5a969df8a4eb641dc9c12f01dc67ea76e7c4edd0"

# The insertion order is O-LoRA's published Long Sequence order 4.
OLORA_FILES = {
    "mnli": ("NLI/MNLI", {
        "train": "f5a7382106d5fa60d6b6f02ffdd7fe78863fdd0536f0e5e40c1676c67385f2d8",
        "labels": "fe22829f991f10a7be226c2fc44446cd80efb151b8874d448440c521ad34165d",
    }),
    "cb": ("NLI/CB", {
        "train": "35750e519950b3dd8760e9acc3f20178ebd3d72cece25647d86a50caa222ea5f",
        "labels": "e19ac29e726b7564078e455bd27913400d17ab3d068fb62fca061f8b8aeb79c3",
    }),
    "wic": ("WiC/WiC", {
        "train": "cd7d6f79a50e96150c98a64af076092ed3d04703760043e8a1d073ddc84f0fe7",
        "labels": "698feb4a00d84d31f33686a729253ee3d70e18709216f67bc4db96d484a2434c",
    }),
    "copa": ("COPA/COPA", {
        "train": "2de2a58ccb8e916aa74eeb7d19d5d46e4a72e64d1374b6df76298034a484ca05",
        "labels": "f2314439597c11e286fd3c2fdf8eb70d3739e136f83e9533249ce3ecc43ece3e",
    }),
    "qqp": ("QQP/QQP", {
        "train": "1e29436ab691644e714ffe9f6927b6f4f702aaa0bcf152eb3ea18f71540bdfd6",
        "labels": "8b6e3c014c9ce3c8658be14eca6e51e7f274f79e906b70151ec389d50060211b",
    }),
    "boolq": ("BoolQA/BoolQA", {
        "train": "dd6d9d5fa802a8c395a0a5f3c11a69926ca224204d703a1ab26273358ce8e01c",
        "labels": "698feb4a00d84d31f33686a729253ee3d70e18709216f67bc4db96d484a2434c",
    }),
    "rte": ("NLI/RTE", {
        "train": "f21cc2a55c5ccbf18ea3ca007acd10eb307f3599595dc8e42d52869181e6fd24",
        "labels": "e87b79b0429b22ac06160e2ad128a161f2f4de3f4886d2725743ed6b5ff0db76",
    }),
    "imdb": ("SC/IMDB", {
        "train": "0c5a3e7026e7dc3101e23a36726f47633c9a09a45369dd5f95c166aa80b6b43c",
        "labels": "5fc1ea677de281f32c30ffa8101bc071d9a521f7f21ba416692a79f08ceee7bb",
        "test": "de3f8a2f182e7fb5e79d87805e95a4f70f1cdc77378b3e7996fa0e9fbe068870",
    }),
    "yelp": ("SC/yelp", {
        "train": "d1e7088dd79a418341a1aab21c177167d6b0f1a1c628ed1c66de15f439575de6",
        "labels": "dfe3dbf501f9643d7f3fa24df096f925fb149fb299c1c088f802aaf1ba79050b",
        "test": "81223ffe2813179c22a2e93d0524e42cdca354cb9130bdeaa9be9447682a5d88",
    }),
    "amazon": ("SC/amazon", {
        "train": "a77b7a84773ea16b2906c16eb4de05ea87f529b91d5e3209b43060306e02c05f",
        "labels": "dfe3dbf501f9643d7f3fa24df096f925fb149fb299c1c088f802aaf1ba79050b",
        "test": "0e3337b659505456dd62089f4099778043d409e54f6e9cacf35154e783fdb6a2",
    }),
    "sst2": ("SC/SST-2", {
        "train": "dd62d365cee0e4be232a46cf082c12befe6ee711086e5b5325f951a84fad8ae3",
        "labels": "5fc1ea677de281f32c30ffa8101bc071d9a521f7f21ba416692a79f08ceee7bb",
    }),
    "dbpedia": ("TC/dbpedia", {
        "train": "fc5154160947f0c6ed0d8576be8eddb9078871a5f8e875cbd6abe043dc4d5073",
        "labels": "240b2344560e4d0736888d74332f78932525343a053149dfdc131ec1fc604a61",
        "test": "971c1a298668385042ce02b67444e1d45773ce0b8b22abbbc39a2592bbe7c255",
    }),
    "agnews": ("TC/agnews", {
        "train": "935fe86eb687d3d09f8b4035103761a94ca15df65a0980b1e7da4346a45d7a2a",
        "labels": "d44ba5236490d6ae5c8689fcaaae4067d95dc13b14ab41d820634ca714a44e10",
        "test": "4cbed43bd30eb2841b053a13cb7b2dc4a2692934fd03832402a53cf557778849",
    }),
    "multirc": ("MultiRC/MultiRC", {
        "train": "01e48d97b8fddd486a0ec8e866e5cc466a9d1bb4780ee5a53b7854d29eea2c67",
        "labels": "8b6e3c014c9ce3c8658be14eca6e51e7f274f79e906b70151ec389d50060211b",
    }),
    "yahoo": ("TC/yahoo", {
        "train": "1debade5e795f4a3d0ffadda47d2ffce9f8ce730974e6f90a11c832a442718fd",
        "labels": "6cc0d1cc3efe693ab76778216b04c51728ca9a305a3d0b4128a88b965f7003d4",
        "test": "ef13a28c0e9980197f20fbdf74e5ee3ca7d24914509bd471ca7044abcc1c692b",
    }),
}

VALIDATION_REPOS = {
    "glue": ("nyu-mll/glue", "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"),
    "super_glue": ("aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646"),
}

VALIDATION_FILES = {
    "mnli": ("glue", {
        "validation_matched": "7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421",
        "validation_mismatched": "04aba92823a954be36fe1b69b61eed334c9eb1009daba0dd79f69d77b87c535c",
    }),
    "qqp": ("glue", {
        "validation": "efd86a539c412d74874ee451573d7bd142f56c47fe36de033b9f367d8bb0fa71",
    }),
    "rte": ("glue", {
        "validation": "fb2aa2e04f551133ba663617a15ae133dc22b0f6a969bc0629b5ea6003ee9cf8",
    }),
    "sst2": ("glue", {
        "validation": "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    }),
    "boolq": ("super_glue", {
        "validation": "f46438b8cce048184552a2bfcdb8252eadb3a2602f0c22334caccd9b6ea547d6",
    }),
    "cb": ("super_glue", {
        "validation": "36cf71dba8a314d36266b71bb136e3bad9e20c46b8983cf44d4a13d9031d0951",
    }),
    "copa": ("super_glue", {
        "validation": "247a7f586c5cc706eb18a15ad20f1a5b543b9c7af0df4161df138a25edc95d67",
    }),
    "multirc": ("super_glue", {
        "validation": "5eb64893afc5af7828b2f3b41d6a4574eb7a82cbb17c86c75842f5f95f679ada",
    }),
    "wic": ("super_glue", {
        "validation": "22cc5df62bf76c8ed47ea0c92b4bb1bce698984ac1c10493250365d3419ac6da",
    }),
}

ORDERS["long15"] = {"order4": tuple(OLORA_FILES)}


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


def _parquet_rows(path: Path, columns: list[str] | None = None) -> Iterable[dict]:
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        yield from batch.to_pylist()


def _snli_records(path: Path, split: str) -> Iterable[dict]:
    for row, item in enumerate(_parquet_rows(path, ["premise", "hypothesis", "label"])):
        label = item["label"]
        if label in (0, 1, 2):
            yield {
                "id": f"snli:{split}:{row}",
                "prompt": (
                    "Given the premise, classify the hypothesis as entailment, neutral, or contradiction."
                    f"\nPremise: {item['premise']}\nHypothesis: {item['hypothesis']}\nLabel:"
                ),
                "target": SNLI_LABELS[label],
            }


def _load_snli(cache_dir: Path) -> TaskData:
    files = {}
    splits = {}
    for split, digest in SNLI_SHA256.items():
        name = f"plain_text/{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{SNLI_REPO}/resolve/{SNLI_REVISION}/{name}"
        path = _download(url, cache_dir, f"snli-{split}.parquet", digest)
        files[split] = {"path": name, "sha256": digest}
        splits[split] = _snli_records(path, split)
    return TaskData(
        {
            "url": f"https://huggingface.co/datasets/{SNLI_REPO}",
            "upstream": "https://nlp.stanford.edu/projects/snli/",
            "revision": SNLI_REVISION,
            "files": files,
            "record_id": "Zero-based row in the pinned Stanford NLP Parquet split",
        },
        splits,
        "validation",
        "test",
    )


def _trec_records(path: Path, split: str) -> Iterable[dict]:
    with path.open(encoding="latin-1") as source:
        for row, line in enumerate(source):
            tagged, _, question = line.strip().partition(" ")
            if not question:
                continue
            label = tagged.split(":", 1)[0]
            if label in TREC_LABELS:
                yield {
                    "id": f"trec:{split}:{row}",
                    "prompt": (
                        "Classify the expected answer type using one label: ABBR (abbreviation), "
                        "DESC (description), ENTY (entity), HUM (human), LOC (location), or NUM (number)."
                        f"\nQuestion: {question}\nLabel:"
                    ),
                    "target": label,
                }


def _load_trec(cache_dir: Path) -> TaskData:
    files = {}
    splits = {}
    for split, (name, digest) in TREC_FILES.items():
        path = _download(f"{TREC_URL}/{name}", cache_dir, name, digest)
        files[split] = {"path": name, "sha256": digest}
        splits[split] = _trec_records(path, split)
    return TaskData(
        {
            "url": f"{TREC_URL}/",
            "revision": "Original Li and Roth release, pinned by file SHA-256",
            "files": files,
            "record_id": "Zero-based line in the original TREC question file",
        },
        splits,
        None,
        "test",
    )


def _trace_records(archive: Path, task: str, split: str, member: str) -> Iterable[dict]:
    with ZipFile(archive) as handle:
        rows = json.loads(handle.read(member))
    for row, item in enumerate(rows):
        prompt = item["prompt"]
        answer = item["answer"]
        if prompt.strip() and answer.strip():
            yield {"id": f"{task}:{split}:{row}", "prompt": prompt, "target": answer}


def _load_trace(task: str, cache_dir: Path) -> TaskData:
    url = f"https://drive.usercontent.google.com/download?id={TRACE_DRIVE_ID}&export=download&confirm=t"
    archive = _download(url, cache_dir, "TRACE-Benchmark.zip", TRACE_ARCHIVE_SHA256, size=TRACE_ARCHIVE_SIZE)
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


VALIDATION_TEMPLATES = {
    "mnli": ("sentence 1: {premise}\nsentence 2: {hypothesis}", SNLI_LABELS),
    "cb": ("sentence 1: {premise}\nsentence 2: {hypothesis}", ("entailment", "contradiction", "neutral")),
    "wic": ("word: {word}\n{sentence1}\n{sentence2}", ("False", "True")),
    "copa": (
        'Which sentence is the {question} of "{premise}"? Choose one between A and B.\nA: {choice1}\nB: {choice2}',
        ("A", "B"),
    ),
    "qqp": ("first sentence: {question1}\nsecond sentence: {question2}", ("False", "True")),
    "boolq": ("question: {question}\npassage: {passage}", ("False", "True")),
    "rte": ("sentence 1: {sentence1}\nsentence 2: {sentence2}", ("entailment", "contradiction")),
    "sst2": ("Text: {sentence}", ("Bad", "Good")),
    "multirc": ("paragraph: {paragraph}\nquestion: {question}\ncandidate answer: {answer}", ("False", "True")),
}


def _olora_records(path: Path, task: str, split: str, prefix: str, labels: list[str]) -> Iterable[dict]:
    for row, item in enumerate(json.loads(path.read_bytes())):
        sentence, label = item["sentence"], item["label"]
        if label in labels and sentence.strip():
            yield {"id": f"{task}:{split}:{row}", "prompt": f"{prefix}{sentence}\nAnswer:", "target": label}


def _glue_records(path: Path, task: str, split: str, prefix: str) -> Iterable[dict]:
    template, labels = VALIDATION_TEMPLATES[task]
    for row, item in enumerate(_parquet_rows(path)):
        label = item["label"]
        if label is not None and 0 <= label < len(labels):
            sentence = template.format_map(item)
            yield {"id": f"{task}:{split}:{row}", "prompt": f"{prefix}{sentence}\nAnswer:", "target": labels[label]}


def _load_long15(task: str, cache_dir: Path) -> TaskData:
    directory, digests = OLORA_FILES[task]
    category = directory.split("/", 1)[0]
    olora_url = f"https://raw.githubusercontent.com/cmnfriend/O-LoRA/{OLORA_REVISION}"
    olora_cache = cache_dir / f"olora-{OLORA_REVISION}"
    relative = f"CL_Benchmark/{directory}"
    paths = {
        kind: _download(f"{olora_url}/{relative}/{kind}.json", olora_cache / relative, f"{kind}.json", digest)
        for kind, digest in digests.items()
    }
    labels = json.loads(paths["labels"].read_bytes())
    files = {
        kind: {"path": f"{relative}/{kind}.json", "sha256": digest}
        for kind, digest in digests.items()
    }
    prefix = ""
    if category != "COPA":
        instructions = "configs/instruction_config.json"
        path = _download(
            f"{olora_url}/{instructions}", olora_cache / "configs", "instruction_config.json", OLORA_INSTRUCTIONS_SHA256
        )
        files["instructions"] = {"path": instructions, "sha256": OLORA_INSTRUCTIONS_SHA256}
        directives = json.loads(path.read_bytes())[category]
        directive = next(entry["instruction"] for entry in directives if entry["instruction_type"] == "zero-shot")
        prefix = f"{directive}Option: {', '.join(labels)} \n"
    source = {
        "url": f"https://github.com/cmnfriend/O-LoRA/tree/{OLORA_REVISION}/CL_Benchmark",
        "revision": OLORA_REVISION,
        "order_reference": "https://aclanthology.org/2023.findings-emnlp.715.pdf#page=13",
        "files": files,
        "labels": labels,
        "record_id": "Zero-based row in the named source split",
    }
    splits = {"train": _olora_records(paths["train"], task, "train", prefix, labels)}
    if task not in VALIDATION_FILES:
        splits["test"] = _olora_records(paths["test"], task, "test", prefix, labels)
        return TaskData(source, splits, None, "test")

    dataset, validation = VALIDATION_FILES[task]
    repo, revision = VALIDATION_REPOS[dataset]
    validation_files = {}
    evaluation = []
    for split, digest in validation.items():
        name = f"{task}/{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
        path = _download(url, cache_dir, f"{dataset}-{task}-{split}.parquet", digest)
        evaluation.append(_glue_records(path, task, split, prefix))
        validation_files[split] = {"path": name, "sha256": digest}
    test_split = "+".join(validation)
    splits[test_split] = chain.from_iterable(evaluation)
    source["evaluation"] = {
        "url": f"https://huggingface.co/datasets/{repo}",
        "revision": revision,
        "files": validation_files,
    }
    return TaskData(source, splits, None, test_split)


def load_task(suite: str, task: str, cache_dir: Path) -> TaskData:
    source_cache = cache_dir / "sources"
    if suite == "trace":
        return _load_trace(task, source_cache)
    if suite == "long15":
        return _load_long15(task, source_cache)
    loader = {"snli": _load_snli, "trec": _load_trec}[task]
    return loader(source_cache)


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
    train_cap: int | None = None,
    calibration_cap: int | None = None,
    dev_cap: int | None = None,
    test_cap: int | None = None,
) -> dict:
    """Prepare a suite and publish its manifest only after every split is written."""
    orders = ORDERS[suite]
    caps = {
        "train": (512 if suite == "pilot" else DEFAULT_TRAIN) if train_cap is None else train_cap,
        "calibration": 128 if calibration_cap is None else calibration_cap,
        "dev": dev_cap,
        "test": test_cap,
    }
    if any(cap is not None and cap < 0 for cap in caps.values()):
        raise ValueError("Split caps must be nonnegative")
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "suite": suite,
        "profile": "development" if suite == "pilot" else "benchmark",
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
            source = load_task(suite, task, Path(cache_dir))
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
