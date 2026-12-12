"""Prepare and verify the CRG Algorithmic dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from functools import cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations_with_replacement, permutations
import json
from math import gcd
from pathlib import Path
import platform
from random import Random
import re
import tempfile
import unicodedata

from looplora.crg_scoring import CRG_TASKS, score_crg_example


GENERATOR_VERSION = "0.1.24"
CRG_REVISION = "ba547ca541b62f01909db25c3c4d31ba1a33800f"
CRG_CONFIG_URL = (
    f"https://github.com/crg-rl/crg/blob/{CRG_REVISION}/mllm-crl/mllm_crl/"
    "task/reasoning_gym/config/crl_tasks_algorithmic.yaml"
)
REASONING_GYM_WHEEL_SHA256 = "b6520860b603c6c2cc86835147193a8e5cce2f100f02779cb1cf0b6ca940ca2f"
DEFAULT_DATA_SEED = 20261212
MANIFEST_VERSION = 1
CANDIDATE_LIMIT = 100_000
CANDIDATE_SPLITS = ("train", "dev", "test")
DEDUPE_PRIORITY = ("test", "dev", "train")
DEFAULT_COUNTS = {"train": 1600, "dev": 256, "test": 400, "calibration": 128}
PUBLISHED_OVERRIDES = {
    "base_conversion": {},
    "binary_alternation": {"p_solvable": 0.9},
    "binary_matrix": {"min_n": 2, "max_n": 6},
    "caesar_cipher": {"max_words": 10},
    "cryptarithm": {},
    "isomorphic_strings": {"max_string_length": 8},
    "jugs": {"difficulty": 6},
    "rotate_matrix": {"min_n": 2, "max_n": 6},
    "string_manipulation": {"max_string_length": 15, "max_num_rules": 6},
    "ab": {},
}
JUGS_CONFIG = {
    "num_jugs": 3,
    "min_capacity": 3,
    "max_capacity": 16,
    "min_optimal_moves": 3,
    "max_optimal_moves": 6,
}
INPUT_IDENTITY = {
    "base_conversion": "decimal value; source base; target base",
    "binary_alternation": "literal bit string",
    "binary_matrix": "literal matrix",
    "caesar_cipher": "ciphertext and shift; plaintext grouped across splits",
    "cryptarithm": "equation modulo variable renaming and addend order; leading zero rule",
    "isomorphic_strings": "unordered pair of literal strings",
    "jugs": "sorted capacity multiset and target amount",
    "rotate_matrix": "literal matrix and clockwise rotations modulo four",
    "string_manipulation": "literal input string and ordered rules",
    "ab": "initial token sequence",
}
_ANSWER_FORMATS = {
    "base_conversion": "Return only the digits in the target base. Use lowercase letters and write zero as 0.",
    "binary_alternation": "Return only the integer answer.",
    "binary_matrix": "Return only the matrix, with space-separated integers and one row per line.",
    "caesar_cipher": "Return only the decrypted text in uppercase, preserving its spaces.",
    "cryptarithm": "Return only the comma-separated letter=digit assignments.",
    "isomorphic_strings": "Return only True or False.",
    "jugs": "Return only a JSON array of moves.",
    "rotate_matrix": "Return only the matrix, with space-separated integers and one row per line.",
    "string_manipulation": "Return only the final string, or [] if the string is empty.",
    "ab": "Rewrite the leftmost applicable pair at each step. Return only the final space-separated tokens, "
          "or [] if there are no tokens.",
}
_STRING_RULE_NOTES = {
    "If the string prefix is 'cb', replace it with 'aa' and delete the last character.":
        "If the string begins with 'cb', replace that prefix with 'aa' and remove the final character "
        "of the original suffix if the suffix is nonempty.",
    "If the string length is greater than 15, remove the middle character.":
        "If the string length is greater than 15, remove the rightmost of the two middle characters "
        "when the length is even, or the middle character when it is odd.",
}
_ASCII_PLAINTEXT = re.compile(r"[A-Z]+(?: [A-Z]+)*")
_AB_INPUT = re.compile(r"Now, consider the following program:\s*([^\n]+)")


@dataclass
class Generator:
    entry: Callable[[int], dict]
    config: dict
    caesar_sentences: tuple[str, ...] = ()


def _require_generator() -> None:
    try:
        installed = version("reasoning-gym")
    except PackageNotFoundError:
        installed = "missing"
    if installed != GENERATOR_VERSION:
        raise RuntimeError(f"Dataset preparation requires reasoning-gym=={GENERATOR_VERSION}; found {installed}.")


class _SortedLetters(set):
    """Keep seeded choices independent of the process's Python hash seed."""

    def __iter__(self):
        return iter(sorted(super().__iter__()))

    def __sub__(self, other):
        return _SortedLetters(super().__sub__(other))


@cache
def _jug_instances() -> tuple[tuple[tuple[int, ...], int, int], ...]:
    from reasoning_gym.algorithmic.jugs import min_moves_n

    config = JUGS_CONFIG
    capacities = range(config["min_capacity"], config["max_capacity"] + 1)
    instances = []
    for sizes in combinations_with_replacement(capacities, config["num_jugs"]):
        common_divisor = gcd(*sizes)
        for target in range(common_divisor, max(sizes) + 1, common_divisor):
            moves = min_moves_n(sizes, target)
            if moves is not None and config["min_optimal_moves"] <= moves <= config["max_optimal_moves"]:
                instances.append((sizes, target, moves))
    return tuple(instances)


def _jug_entry(seed: int, index: int) -> dict:
    from reasoning_gym.algorithmic.jugs import generate_jug_solution

    rng = Random(seed + index)
    sizes, target, min_moves = rng.choice(_jug_instances())
    labels = ("A", "B", "C")
    capacities = list(sizes)
    rng.shuffle(capacities)
    capacity_text = ", ".join(f"{label} holds {capacity} litres" for label, capacity in zip(labels, capacities))
    question = (
        f"Three jugs are initially empty. Jug {capacity_text}. Get exactly {target} litres in any one jug.\n\n"
        'Use "fill A" to fill a jug to capacity, "empty B" to empty a jug, and "pour A->B" '
        "to pour until the source empties or the destination is full. Use the labels of the jugs involved."
    )
    solution = generate_jug_solution(tuple(capacities), target)
    return {
        "question": question,
        "answer": json.dumps(solution),
        "metadata": {
            "source_dataset": "jugs",
            "source_index": index,
            "puzzle": {"jug_capacities": capacities, "target": target, "min_moves": min_moves},
            "difficulty": dict(JUGS_CONFIG),
        },
    }


def _create_generator(task: str, seed: int) -> Generator:
    from reasoning_gym import create_dataset

    if task == "jugs":
        return Generator(lambda index: _jug_entry(seed, index), dict(JUGS_CONFIG))
    dataset = create_dataset(task, seed=seed, size=CANDIDATE_LIMIT, **PUBLISHED_OVERRIDES[task])
    if task == "isomorphic_strings":
        # The pinned generator also subtracts from this set before taking a random choice.
        dataset.letters = _SortedLetters(dataset.letters)
    config = asdict(dataset.config)
    config.pop("seed")
    config.pop("size")
    return Generator(dataset.__getitem__, config, tuple(getattr(dataset, "valid_sentences", ())))


def effective_seed_start(seed: int, task: str, split: str) -> int:
    """Reserve a separate bounded seed window for every task and generated split."""
    if type(seed) is not int or seed < 0:
        raise ValueError("The data seed must be a nonnegative integer.")
    slot = seed * len(CRG_TASKS) + CRG_TASKS.index(task)
    return CANDIDATE_LIMIT * (slot * len(CANDIDATE_SPLITS) + CANDIDATE_SPLITS.index(split))


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _cryptarithm_pattern(words: tuple[str, ...]) -> tuple:
    letters = {}
    return tuple(tuple(letters.setdefault(letter, len(letters)) for letter in word) for word in words)


def semantic_instance_key(task: str, metadata: dict) -> tuple:
    """Canonicalize the problem input, without using the generator's solution."""
    if task == "base_conversion":
        return (metadata["decimal_value"], metadata["source_base"], metadata["target_base"])
    if task in ("binary_alternation", "string_manipulation"):
        given = (metadata["string"],)
        if task == "string_manipulation":
            return (*given, tuple(_normalized(rule) for rule in metadata["selected_rules"]))
        return given
    if task in ("binary_matrix", "rotate_matrix"):
        given = (tuple(map(tuple, metadata["matrix"])),)
        if task == "rotate_matrix":
            return (*given, metadata["num_rotations"] % 4)
        return given
    if task == "caesar_cipher":
        return (_normalized(metadata["cipher_text"]), metadata["rotation"] % 26)
    if task == "cryptarithm":
        equation = min(
            _cryptarithm_pattern((*words, metadata["result_letters"]))
            for words in permutations(metadata["words_letters"])
        )
        return (equation, metadata["allow_leading_zero"])
    if task == "isomorphic_strings":
        return tuple(sorted(metadata["words"]))
    if task == "jugs":
        puzzle = metadata["puzzle"]
        return (tuple(sorted(puzzle["jug_capacities"])), puzzle["target"])
    if task == "ab":
        return tuple(metadata["initial_program"])
    raise ValueError(f"Unknown CRG task {task}.")


def canonical_row(task: str, split: str, effective_seed: int, entry: dict, config: dict) -> dict:
    metadata = dict(entry["metadata"])
    prompt = entry["question"].strip()
    target = entry["answer"].strip()
    if task == "base_conversion" and metadata["decimal_value"] == 0:
        prompt = prompt.replace("number  to ", "number 0 to ")
        target = "0"
    elif task == "caesar_cipher":
        prompt += f"\n\nThe text was encrypted by shifting A–Z forward by {metadata['rotation']} places."
    elif task == "cryptarithm":
        metadata["allow_leading_zero"] = config["allow_leading_zero"]
    elif task == "string_manipulation":
        for rule in metadata["selected_rules"]:
            if rule in _STRING_RULE_NOTES:
                prompt = prompt.replace(rule, _STRING_RULE_NOTES[rule])
        target = target or "[]"
    elif task == "ab":
        match = _AB_INPUT.search(prompt)
        if match is None:
            raise ValueError("The A::B source prompt is missing its input program.")
        metadata["initial_program"] = match[1].split()
        target = target or "[]"
    if not target:
        raise ValueError(f"Empty canonical target for {task} at seed {effective_seed}.")
    return {
        "id": f"{task}:{split}:{effective_seed}",
        "prompt": prompt + "\n\n" + _ANSWER_FORMATS[task],
        "target": target,
        "metadata": metadata,
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _priority(seed: int, purpose: str, item: str) -> str:
    return _sha256(f"crg-algorithmic-v1\0{seed}\0{purpose}\0{item}")


def _caesar_groups(sentences: Iterable[str], seed: int, caps: dict[str, int], rotations: int) -> dict[str, set[str]]:
    bank = sorted({text for text in sentences if _ASCII_PLAINTEXT.fullmatch(text)},
                  key=lambda text: (_priority(seed, "caesar_cipher/plaintext", text), text))
    minima = {split: (caps[split] + rotations - 1) // rotations for split in CANDIDATE_SPLITS}
    spare = len(bank) - sum(minima.values())
    if spare < 0:
        raise ValueError("The Caesar plaintext corpus is too small for the requested disjoint splits.")
    extra, remainder = divmod(spare, len(CANDIDATE_SPLITS))
    groups = {}
    start = 0
    for i, split in enumerate(CANDIDATE_SPLITS):
        end = start + minima[split] + extra + (i < remainder)
        groups[split] = set(bank[start:end])
        start = end
    return groups


def _select_calibration(rows: list[dict], task: str, seed: int, count: int) -> list[dict]:
    return sorted(rows, key=lambda row: (_priority(seed, f"{task}/calibration", row["id"]), row["id"]))[:count]


def matrix_size_quotas(count: int) -> dict[int, int]:
    """Keep the difficulty mix comparable within the unique 2×2 and 3×3 support."""
    small = {2: count // 200, 3: 3 * count // 20}
    each, remainder = divmod(count - sum(small.values()), 3)
    return small | {size: each + (size - 4 < remainder) for size in range(4, 7)}


def _generate_split(
    task: str, split: str, count: int, seed_start: int, generator: Generator,
    seen_prompts: set[str], seen_instances: set[tuple], caesar_plaintexts: set[str] | None,
) -> tuple[list[dict], dict]:
    records = []
    rejected = Counter()
    size_quota = matrix_size_quotas(count) if task == "binary_matrix" else None
    sizes = Counter()
    for index in range(CANDIDATE_LIMIT):
        entry = generator.entry(index)
        if caesar_plaintexts is not None:
            plaintext = entry["metadata"]["clear_text"]
            if not _ASCII_PLAINTEXT.fullmatch(plaintext) or score_crg_example(task, entry["answer"], entry) != (True, True):
                rejected["invalid_caesar_encoding"] += 1
                continue
            if plaintext not in caesar_plaintexts:
                rejected["different_caesar_plaintext_group"] += 1
                continue
        row = canonical_row(task, split, seed_start + index, entry, generator.config)
        if size_quota is not None:
            size = len(row["metadata"]["matrix"])
            if sizes[size] >= size_quota[size]:
                rejected["matrix_size_quota"] += 1
                continue
        prompt = _normalized(row["prompt"])
        instance = semantic_instance_key(task, row["metadata"])
        if prompt in seen_prompts:
            rejected["prompt_duplicate"] += 1
        elif instance in seen_instances:
            rejected["semantic_duplicate"] += 1
        else:
            seen_prompts.add(prompt)
            seen_instances.add(instance)
            records.append(row)
            if size_quota is not None:
                sizes[size] += 1
            if len(records) == count:
                audit = {"candidate_count": index + 1, "rejected": dict(rejected)}
                if size_quota is not None:
                    audit["matrix_size_quota"] = {str(n): quota for n, quota in size_quota.items()}
                return records, audit
    raise ValueError(
        f"{task}/{split} collected {len(records)} of {count} unique rows within {CANDIDATE_LIMIT} seeds. "
        f"Rejected candidates: {dict(rejected)}."
    )


def _difficulty_values(task: str, row: dict) -> dict:
    metadata = row["metadata"]
    if task == "base_conversion":
        return dict(source_base=metadata["source_base"], target_base=metadata["target_base"])
    if task == "binary_alternation":
        return dict(bits=len(metadata["string"]), solvable=row["target"] != "-1")
    if task == "binary_matrix":
        matrix = metadata["matrix"]
        return dict(size=len(matrix), zero_cells=sum(line.count(0) for line in matrix))
    if task == "caesar_cipher":
        return dict(words=metadata["num_words"], rotation=metadata["rotation"])
    if task == "cryptarithm":
        return dict(addends=len(metadata["words_letters"]), letters=len(metadata["letters"]))
    if task == "isomorphic_strings":
        return dict(string_length=len(metadata["words"][0]), isomorphic=row["target"] == "True")
    if task == "jugs":
        puzzle = metadata["puzzle"]
        return dict(max_capacity=max(puzzle["jug_capacities"]), min_moves=puzzle["min_moves"])
    if task == "rotate_matrix":
        return dict(size=len(metadata["matrix"]), rotations=metadata["num_rotations"] % 4)
    if task == "string_manipulation":
        return dict(string_length=len(metadata["string"]), rules=len(metadata["selected_rules"]),
                    rewrites=len(metadata["states"]) - 1)
    return dict(program_tokens=len(metadata["initial_program"]))


def _stats(task: str, records: list[dict]) -> dict:
    histograms: dict[str, Counter] = {}
    for row in records:
        for field, value in _difficulty_values(task, row).items():
            histograms.setdefault(field, Counter())[str(value).lower()] += 1
    stats = {
        "difficulty_histograms": {field: dict(histogram) for field, histogram in histograms.items()},
        "explicit_empty_targets": sum(row["target"] == "[]" for row in records),
        "zero_targets": sum(row["target"] == "0" for row in records),
    }
    for field in ("prompt", "target"):
        lengths = [len(row[field]) for row in records]
        stats[f"{field}_characters"] = {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)}
    return stats


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _ids_sha256(rows: list[dict]) -> str:
    return _sha256(json.dumps([row["id"] for row in rows], separators=(",", ":")))


def _write_split(path: Path, task: str, records: list[dict], source_split: str) -> dict:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    return {
        "count": len(records), "sha256": _file_sha256(path), "ids_sha256": _ids_sha256(records),
        "source_split": source_split, "statistics": _stats(task, records),
    }


def _validate_counts(caps: dict[str, int]) -> None:
    if caps.keys() != DEFAULT_COUNTS.keys() or any(type(count) is not int or count <= 0 for count in caps.values()):
        raise ValueError("Each CRG split requires a positive integer sample count.")
    if caps["calibration"] > caps["train"]:
        raise ValueError("The calibration split cannot be larger than train.")
    if max(caps.values()) > CANDIDATE_LIMIT:
        raise ValueError(f"Split counts may not exceed the {CANDIDATE_LIMIT}-candidate seed window.")


def prepare_dataset(
    output_dir: Path, seed: int = DEFAULT_DATA_SEED, *,
    train_cap: int = DEFAULT_COUNTS["train"], calibration_cap: int = DEFAULT_COUNTS["calibration"],
    dev_cap: int = DEFAULT_COUNTS["dev"], test_cap: int = DEFAULT_COUNTS["test"],
) -> dict:
    """Generate and audit the dataset before publishing the output directory."""
    caps = {"train": train_cap, "dev": dev_cap, "test": test_cap, "calibration": calibration_cap}
    _validate_counts(caps)
    effective_seed_start(seed, CRG_TASKS[0], "train")
    _require_generator()
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": MANIFEST_VERSION,
        "suite": "crg",
        "profile": "benchmark" if caps == DEFAULT_COUNTS else "smoke",
        "seed": seed,
        "orders": {"algorithmic": list(CRG_TASKS)},
        "caps": caps,
        "source": {
            "crg_revision": CRG_REVISION,
            "crg_config": CRG_CONFIG_URL,
            "generator": "reasoning-gym",
            "generator_version": GENERATOR_VERSION,
            "generator_release": f"https://pypi.org/project/reasoning-gym/{GENERATOR_VERSION}/",
            "generator_wheel_sha256": REASONING_GYM_WHEEL_SHA256,
            "python_version": platform.python_version(),
        },
        "seed_policy": {
            "version": 1,
            "candidate_window": CANDIDATE_LIMIT,
            "split_order": list(CANDIDATE_SPLITS),
            "formula": "((data_seed * task_count + task_index) * 3 + split_index) * candidate_window + source_index",
        },
        "split_policy": {
            "dedupe_priority": list(DEDUPE_PRIORITY),
            "prompt_normalization": "Unicode NFKC with collapsed whitespace",
            "calibration": {"source_split": "train", "selection": "v1 SHA-256 rank of row IDs with data seed and task",
                            "identity": "same rows and IDs as train; disjoint from dev and test"},
        },
        "tasks": {},
    }
    seen_prompts: set[str] = set()
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}.") as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        for task in CRG_TASKS:
            task_dir = stage / task
            task_dir.mkdir()
            task_info = {"published_overrides": PUBLISHED_OVERRIDES[task], "input_identity": INPUT_IDENTITY[task],
                         "metric": "pass@1", "splits": {}}
            manifest["tasks"][task] = task_info
            seen_instances: set[tuple] = set()
            groups: dict[str, set[str]] = {}
            for split in DEDUPE_PRIORITY:
                start = effective_seed_start(seed, task, split)
                source = _create_generator(task, start)
                task_info["config"] = source.config
                if task == "jugs":
                    task_info["source_adjustment"] = (
                        "Sample unique sorted capacity multisets and targets from the expanded 3–6 move tier "
                        "using the pinned BFS, then permute jug labels."
                    )
                    task_info["eligible_instances"] = len(_jug_instances())
                    if sum(caps[part] for part in CANDIDATE_SPLITS) > task_info["eligible_instances"]:
                        raise ValueError(f"Requested more jugs rows than the {task_info['eligible_instances']} unique instances.")
                elif task == "isomorphic_strings":
                    task_info["source_adjustment"] = "Sort alphabet choices before sampling to fix Python set iteration."
                elif task == "binary_matrix":
                    task_info["source_adjustment"] = "Match size proportions across splits within the unique small-grid support."
                elif task == "caesar_cipher" and not groups:
                    rotations = source.config["max_rotation"] - source.config["min_rotation"] + 1
                    groups = _caesar_groups(source.caesar_sentences, seed, caps, rotations)
                    task_info["source_adjustment"] = "Expose the cipher shift and require an ASCII roundtrip."
                    task_info["plaintext_groups"] = {
                        part: {"count": len(texts), "sha256": sorted(map(_sha256, texts))}
                        for part, texts in groups.items()
                    }
                    task_info["plaintext_group_policy"] = "SHA-256-rank valid plaintexts, reserve ceil(rows / rotations) " \
                        "for each split, then divide remaining plaintexts evenly in train/dev/test order."
                records, attempts = _generate_split(
                    task, split, caps[split], start, source, seen_prompts, seen_instances, groups.get(split)
                )
                info = _write_split(task_dir / f"{split}.jsonl", task, records, split)
                task_info["splits"][split] = {
                    **info, **attempts, "seed_start": start, "seed_stop": start + CANDIDATE_LIMIT,
                }
                if split == "train":
                    calibration = _select_calibration(records, task, seed, caps["calibration"])
                    task_info["splits"]["calibration"] = _write_split(
                        task_dir / "calibration.jsonl", task, calibration, "train"
                    )
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        verify_dataset(manifest_path)
        try:
            stage.rename(output_dir)
        except OSError:
            existing = output_dir / "manifest.json"
            if not existing.is_file() or existing.read_bytes() != manifest_path.read_bytes():
                raise
            verify_dataset(existing)
    return manifest


def verify_dataset(manifest_path: Path) -> dict:
    """Check split files, row provenance, canonical targets and isolation."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("version") != MANIFEST_VERSION or manifest.get("suite") != "crg"
            or manifest.get("orders") != {"algorithmic": list(CRG_TASKS)}
            or set(manifest.get("tasks", ())) != set(CRG_TASKS)):
        raise ValueError(f"Unsupported CRG manifest at {path}.")
    seed, caps = manifest["seed"], manifest["caps"]
    _validate_counts(caps)
    all_prompts: set[str] = set()
    for task in CRG_TASKS:
        task_info = manifest["tasks"][task]
        if set(task_info["splits"]) != set(DEFAULT_COUNTS):
            raise ValueError(f"Missing or unexpected splits for {task}.")
        groups = task_info.get("plaintext_groups", {})
        if task == "caesar_cipher":
            if set(groups) != set(CANDIDATE_SPLITS):
                raise ValueError("Missing or unexpected Caesar plaintext groups.")
            hashes = [digest for part in groups.values() for digest in part["sha256"]]
            if len(hashes) != len(set(hashes)) or any(group["count"] != len(group["sha256"]) for group in groups.values()):
                raise ValueError("Caesar plaintext groups overlap or have incorrect counts.")
        instances: set[tuple] = set()
        train = None
        for split in (*DEDUPE_PRIORITY, "calibration"):
            location = f"{task}/{split}"
            info = task_info["splits"][split]
            split_path = path.parent / task / f"{split}.jsonl"
            if _file_sha256(split_path) != info["sha256"]:
                raise ValueError(f"Split SHA-256 differs from the manifest for {location}.")
            with split_path.open(encoding="utf-8") as source:
                rows = [json.loads(line) for line in source]
            if len(rows) != caps[split] or len(rows) != info["count"] or _ids_sha256(rows) != info["ids_sha256"]:
                raise ValueError(f"Split count or ID digest differs for {location}.")
            if split == "calibration":
                if info["source_split"] != "train" or rows != _select_calibration(train, task, seed, caps[split]):
                    raise ValueError(f"The {task} calibration split differs from the deterministic train subset.")
            else:
                _verify_generated(task, split, seed, rows, info, all_prompts, instances, groups.get(split))
                if task == "binary_matrix":
                    quotas = matrix_size_quotas(len(rows))
                    sizes = Counter(len(row["metadata"]["matrix"]) for row in rows)
                    declared = {str(size): quota for size, quota in quotas.items()}
                    if info.get("matrix_size_quota") != declared or sizes != Counter(quotas):
                        raise ValueError(f"Matrix size counts differ from the split quotas for {location}.")
                if split == "train":
                    train = rows
            if _stats(task, rows) != info["statistics"]:
                raise ValueError(f"Split statistics differ from the manifest for {location}.")
    return manifest


def _verify_generated(
    task: str, split: str, seed: int, rows: list[dict], info: dict,
    prompts: set[str], instances: set[tuple], caesar_group: dict | None,
) -> None:
    start = effective_seed_start(seed, task, split)
    stop = start + CANDIDATE_LIMIT
    if info["source_split"] != split or (info["seed_start"], info["seed_stop"]) != (start, stop):
        raise ValueError(f"Invalid seed window for {task}/{split}.")
    last_index = -1
    eligible_plaintexts = set(caesar_group["sha256"]) if caesar_group is not None else None
    for row in rows:
        metadata = row["metadata"]
        index = metadata["source_index"]
        if (
            set(row) != {"id", "prompt", "target", "metadata"}
            or metadata["source_dataset"] != task
            or type(index) is not int
            or not last_index < index < CANDIDATE_LIMIT
            or row["id"] != f"{task}:{split}:{start + index}"
        ):
            raise ValueError(f"Invalid row identity for {task}/{split}.")
        prompt = _normalized(row["prompt"])
        instance = semantic_instance_key(task, metadata)
        if not prompt or prompt in prompts or instance in instances:
            raise ValueError(f"Blank or duplicate prompt or semantic instance for {row['id']}.")
        if eligible_plaintexts is not None:
            if _sha256(metadata["clear_text"]) not in eligible_plaintexts or metadata["clear_text"] != row["target"]:
                raise ValueError(f"Invalid Caesar plaintext group membership for {row['id']}.")
        if score_crg_example(task, row["target"], row) != (True, True):
            raise ValueError(f"Invalid canonical target for {row['id']}.")
        prompts.add(prompt)
        instances.add(instance)
        last_index = index
    rejected = info["rejected"]
    if (
        last_index + 1 != info["candidate_count"]
        or any(type(count) is not int or count <= 0 for count in rejected.values())
        or sum(rejected.values()) + len(rows) != info["candidate_count"]
    ):
        raise ValueError(f"Invalid rejection counts for {task}/{split}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Generate and audit the CRG JSONL splits and manifest")
    prepare.add_argument("--output-dir", required=True, type=Path)
    prepare.add_argument("--seed", type=int, default=DEFAULT_DATA_SEED)
    for split, count in DEFAULT_COUNTS.items():
        prepare.add_argument(f"--{split}-cap", type=int, default=count)
    verify = commands.add_parser("verify", help="Audit an existing CRG manifest and its split files")
    verify.add_argument("--manifest", required=True, type=Path)
    args = vars(parser.parse_args(argv))
    if args.pop("command") == "prepare":
        path = args["output_dir"] / "manifest.json"
        manifest = prepare_dataset(**args)
    else:
        path = args["manifest"]
        manifest = verify_dataset(path)
    counts = {
        task: {split: info["count"] for split, info in details["splits"].items()}
        for task, details in manifest["tasks"].items()
    }
    print(json.dumps({"manifest": str(path), "counts": counts}))


if __name__ == "__main__":
    main()
