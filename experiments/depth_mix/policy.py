"""The public panel has no task-dependent choice of a snapshot."""
import gzip
import json
from pathlib import Path

from experiments.long_training_retention.catalog import require, sha

HERE = Path(__file__).resolve().parent
ARM = "lora-adam"
SOURCE = HERE.parent / "loop_adam" / "records" / f"{ARM}.json.gz"
ORIGINAL = "c08aa6bee7375c9ea8174ff88af840502d958ca3e77c1495fa19afa113d048d0"
CURRENT, OLD = "NNNN", "OOOO"
BINARY = tuple("".join("O" if (bits >> depth) & 1 else "N" for depth in range(4))
               for bits in range(16))
CONTROLS = ("U25", "U50", "U75")
POLICIES = BINARY + CONTROLS


def reference():
    require(sha(SOURCE) == ORIGINAL, "Changed LoRA trajectory")
    return json.loads(gzip.decompress(SOURCE.read_bytes()))


def fractions(label):
    require(label in POLICIES, f"Unknown placement {label}")
    if label in CONTROLS:
        return (int(label[1:]) / 100,) * 4
    return tuple(int(c == "N") for c in label)


def uniform(label):
    percent = int(25 * sum(fractions(label)))
    return {0: OLD, 100: CURRENT}.get(percent, f"U{percent}")


def stages(k):
    require(k in range(1, 11), "Unexpected stage")
    return max(k - 1, 1), k


def jobs():
    # Each row is a single atomic job for all ten tasks. Anchors come first.
    priority = (CURRENT, OLD, "NNNO", "ONNN", "U75", "NNOO", "OONN", "U50", "NOOO", "OOON", "U25")
    order = (*priority, *(s for s in BINARY if s not in priority))
    return [(k, label) for group in (order[:2], order[2:5], order[5:8], order[8:11], order[11:])
            for k in (10, 2, 8, 7, 3, 6, 9, 4, 5) for label in group] + [(1, CURRENT)]
