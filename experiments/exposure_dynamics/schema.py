"""固定研究范围，复用仓库内公开清单。"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/empirical_study/exposure-dynamics"
ARCHIVE = ROOT / "docs/studies/motivation-handoff/archive"
MOTIVATION = ROOT / "docs/motivation/tables/ouro-crg"
TAG = "ouro-crg"
BUDGETS = tuple(1000 * 2**i for i in range(9))
WINDOWS = (*zip(BUDGETS, BUDGETS[1:]), (16000, 256000))
FULL = (4000, 16000, 64000, 128000, 256000)
TASKS = (
    "base_conversion",
    "binary_alternation",
    "binary_matrix",
    "caesar_cipher",
    "cryptarithm",
    "isomorphic_strings",
    "jugs",
    "rotate_matrix",
    "string_manipulation",
    "ab",
)
METHODS = ("plain", "inflora")
JOINT = (
    "mixed",
    "plain_immediate",
    "plain_final",
    "inflora_immediate",
    "inflora_final",
    "plain_invalid",
    "plain_length",
    "inflora_invalid",
    "inflora_length",
)
PAIR = (
    "left_immediate",
    "left_final",
    "right_immediate",
    "right_final",
    "left_invalid",
    "left_length",
    "right_invalid",
    "right_length",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(file, key, select=lambda row: True):
    rows = {}
    with file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if select(row):
                label = key(row)
                require(label not in rows, f"{file.name} 存在重复行 {label}")
                rows[label] = row
    return rows
