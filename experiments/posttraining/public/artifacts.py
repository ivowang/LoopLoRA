"""Stable compact JSONL serialization and field-level schema metadata."""

import collections
import json

from ..common import atomic, sha
from .acquire import require

COUNT = {
    "math500": 500,
    "aime2024": 30,
    "aime2025": 30,
    "gsm8k": 1319,
    "ifbench": 300,
    "ifeval": 541,
    "arc_challenge_dev": 299,
    "arc_challenge_test": 1172,
    "mmlu_pro": 12032,
    "humanevalplus": 164,
    "mbppplus": 378,
    "livecodebench_v6": 182,
}


JSON_TYPES = {
    str: "string",
    int: "integer",
    float: "float",
    list: "array",
    dict: "object",
    bool: "boolean",
    type(None): "null",
}


def compact(r, sort=False):
    return json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=sort)


def file_record(root, path, n):
    return {"path": str(path.relative_to(root)), "rows": n, "bytes": path.stat().st_size, "sha256": sha(path)}


def write_rows(root, name, records, sort=False):
    path = root / (name + ".jsonl")
    fields = collections.defaultdict(set)
    n = 0
    with atomic(path) as t, t.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(compact(r, sort) + "\n")
            for k, v in r.items():
                fields[k].add(JSON_TYPES[type(v)])
            n += 1
        if name in COUNT:
            require(n == COUNT[name], f"Unexpected number of rows for {name}")
    return dict(file_record(root, path, n), schema={k: sorted(v) for k, v in fields.items()})
