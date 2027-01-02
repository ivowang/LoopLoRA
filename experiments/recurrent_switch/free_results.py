"""Numeric free-generation results and immutable per-mask receipts. No Torch required."""
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from experiments.peft_replication.protocol import check
from . import BUDGETS, CHOICE, MASKS, MATRICES, ROWS, TASKS

ENDPOINTS = ("0000", "1111")
STATIC = {"index", "gold", "n_elements"}


def validate(data, spec):
    task = spec["task"]
    check(task in TASKS and spec["budget"] in BUDGETS and spec["batch"] == 50, "Unknown generation spec")
    fields = dict(index="i", correct="b", format_valid="b", stop="b", generated_tokens="i")
    if task == CHOICE:
        fields.update(choice="i", gold="i")
    if task in MATRICES:
        fields.update(n_elements="i", element_correct="i", element_fraction="f", aligned="b")
    check(data.keys() == fields.keys() and
          all(data[k].dtype.kind == dtype and data[k].shape == (ROWS,) for k, dtype in fields.items()),
          "Wrong result fields or shape")
    check(np.array_equal(data["index"], np.arange(ROWS)), "Wrong question index")
    valid, correct = data["format_valid"], data["correct"]
    check(np.all(valid | ~correct), "Correct output with invalid format")
    size = data["generated_tokens"]
    check(1 <= size.min() <= size.max() <= spec["cap"] and np.all(data["stop"] | (size == spec["cap"])),
          "Invalid answer length or termination")
    if task == CHOICE:
        choice, gold = data["choice"], data["gold"]
        check(np.isin(choice, [-1, 0, 1]).all() and np.isin(gold, [0, 1]).all()
              and np.array_equal(choice >= 0, valid) and np.array_equal(choice == gold, correct),
              "Incorrect binary choice outcome")
    if task in MATRICES:
        n, hits, rate = data["n_elements"], data["element_correct"], data["element_fraction"]
        check(n.min() > 0 and np.array_equal(valid, data["aligned"]) and
              np.all((hits[valid] >= 0) & (hits[valid] <= n[valid])) and np.all(hits[~valid] == -1)
              and np.array_equal(correct, n == hits) and np.isnan(rate[~valid]).all()
              and np.array_equal(rate[valid], hits[valid] / n[valid]), "Invalid element score")


def save_raw(folder, mask, spec, payload):
    file = folder / f"mask-{mask}.json.gz"
    check(mask in MASKS and not file.exists() and not (folder / f"mask-{mask}.json").exists(),
          "Refusing to overwrite existing generation evidence")
    raw = json.dumps(dict(mask=mask, spec=spec, payload=payload, payload_sha256=digest(payload)),
                     separators=(",", ":"), allow_nan=False).encode()
    with atomic(file) as tmp:
        tmp.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))


def raw(folder, mask, spec):
    with gzip.open(folder / f"mask-{mask}.json.gz", "rt", encoding="utf-8") as stream:
        packet = json.load(stream)
    check((packet["spec"], packet["mask"]) == (spec, mask)
          and digest(packet["payload"]) == packet["payload_sha256"], "Invalid raw payload spec or hash")
    return packet["payload"]


def status(mask, report, spec):
    diffs = report.get("differences")
    check(isinstance(diffs, dict) and set(diffs) == ({"primary", "replay"} if mask in ENDPOINTS else set())
          and all(isinstance(changes, list) for changes in diffs.values()),
          "Invalid endpoint comparison")
    if any(diffs.values()):
        return "mismatch"
    if mask in ENDPOINTS:
        expected = spec["checkpoints"][ENDPOINTS.index(mask)]["rows_sha256"]
        check(isinstance(expected, str) and len(expected) == 64 and report.get("rows_sha256") == expected,
              f"Historical endpoint {mask} row hash differs")
    return "passed"


def load_mask(folder, mask, spec, *, allow_failed=False):
    receipt = read(folder / f"mask-{mask}.json")
    check(mask in MASKS and (receipt["mask"], receipt["spec"]) == (mask, spec), "Wrong mask or spec")
    array = folder / f"mask-{mask}.npz"
    check(sha(array) == receipt["array_sha256"] and
          sha(folder / f"mask-{mask}.json.gz") == receipt["raw_sha256"], "Generation file hash differs")
    with np.load(array, allow_pickle=False) as saved:
        values = dict(saved)
    validate(values, spec)
    check(receipt["status"] == status(mask, receipt["report"], spec), "Invalid endpoint status")
    check(allow_failed or receipt["status"] == "passed", f"Historical endpoint {mask} mismatch")
    return values, receipt


def seal(folder, mask, spec, data, report):
    """A failed comparison is committed as evidence and never retried in place."""
    file = folder / f"mask-{mask}.json"
    array = folder / f"mask-{mask}.npz"
    check(mask in MASKS and not file.exists(), "Refusing to overwrite existing receipt")
    validate(data, spec)
    with atomic(array) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    write(file, dict(mask=mask, spec=spec, report=report, status=status(mask, report, spec),
                     array_sha256=sha(array), raw_sha256=sha(folder / f"mask-{mask}.json.gz")))
    load_mask(folder, mask, spec)


def read_cell(path):
    """Read a validated 256 × 16 panel. Static labels and counts remain [256]."""
    folder = Path(path)
    spec = read(folder / "mask-0000.json")["spec"]
    check((folder.name, folder.parent.name) == (spec["task"], str(spec["budget"])),
          "Wrong task or budget directory")
    columns = [load_mask(folder, mask, spec)[0] for mask in MASKS]
    out = {}
    for key, values in columns[0].items():
        if key in STATIC:
            check(all(np.array_equal(values, col[key]) for col in columns), "Changed row or gold order")
            out[key] = values
        else:
            out[key] = np.stack([col[key] for col in columns], axis=1)
    return out
