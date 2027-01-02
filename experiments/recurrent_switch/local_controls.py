"""Receipt-level checks for the separate on-device generation experiment."""

from pathlib import Path

from experiments.ouro_crg_full_sft.common import read, sha
from experiments.peft_replication.protocol import check
from . import MASKS, ROWS, TASKS, BUDGETS
from .free_results import ENDPOINTS

PROTOCOL = "a800-native-and-null-switch-v1"
DEVICE = "NVIDIA A800-SXM4-40GB"
FOUR = ("0000", "1111", "1100", "0011")
KINDS = ("native", "null")


def location(root, phase, n, task):
    check(
        phase in ("acquisition", "later") and task in TASKS and n in BUDGETS,
        "Unexpected experiment",
    )
    return Path(root) / "local-generation" / phase / str(n) / task


def historical(spec):
    check(
        spec["protocol"] == PROTOCOL and spec["phase"] in ("acquisition", "later"),
        "Not the local control experiment",
    )
    task = spec["task"]
    own = spec["phase"] == "acquisition"
    first = TASKS[task][0] - 1 if own else TASKS[task][1]
    old = spec["historical_checkpoints"]
    check(
        tuple(spec["masks"]) == (FOUR if own else MASKS)
        and spec["budget"] in BUDGETS
        and [c["k"] for c in old] == [first, first + 1]
        and len(spec["checkpoints"]) == 2,
        "Unexpected boundary or mask list",
    )
    for m, a, b in zip(ENDPOINTS, old, spec["checkpoints"], strict=True):
        check(
            a == dict(b, rows_sha256=a["rows_sha256"])
            and b["rows_sha256"] == spec["controls"][m]["rows_sha256"],
            "Different checkpoint or local output",
        )
    return old


def audit(folder, spec):
    """Local controls and the two untouched 5090 histories remain distinguishable."""
    old = historical(spec)
    out = {}
    indices = set()
    for m, history in zip(ENDPOINTS, old, strict=True):
        control = spec["controls"][m]
        check(
            control["historical_rows"] == history["rows_sha256"],
            "Different archived rows",
        )
        for kind in KINDS:
            check(
                control[kind] == sha(folder / kind / f"mask-{m}.json.gz"),
                "Control hash changed",
            )
        p = folder / "comparisons" / f"mask-{m}.json"
        check(control["comparison"] == sha(p), "Comparison hash changed")
        report = read(p)
        dr = report["differences"]
        check(
            report["rows_sha256"] == control["rows_sha256"]
            and set(dr) == {"primary", "replay"}
            and dr["primary"] == dr["replay"],
            "Other historical results",
        )
        diffs = dr["primary"]
        ix = {x["index"] for x in diffs}
        indices |= ix
        check(
            len(ix) == len(diffs)
            and ix <= set(range(ROWS))
            and all(
                "token_ids" in x["fields"]
                and x["expected"]["token_ids"] != x["observed"]["token_ids"]
                for x in diffs
            ),
            "Bad cross-device differences",
        )
        lost = sum(
            x["expected"]["correct"] and not x["observed"]["correct"] for x in diffs
        )
        gained = sum(
            not x["expected"]["correct"] and x["observed"]["correct"] for x in diffs
        )
        matched = report["correct"]
        check(
            0 <= matched - gained <= ROWS - lost - gained,
            "Inconsistent transition counts",
        )
        out[m] = dict(
            changes=len(ix),
            lost=lost,
            gained=gained,
            local=matched,
            original=matched + lost - gained,
        )
    out["same"] = ROWS - len(indices)
    out["indices"] = sorted(set(range(ROWS)) - indices)
    return out


def check_device(spec, stats):
    check(
        stats["device"] == DEVICE
        and stats["uuid"] == spec["device_uuid"]
        and stats["seconds"] > 0,
        "Different device or invalid time",
    )
