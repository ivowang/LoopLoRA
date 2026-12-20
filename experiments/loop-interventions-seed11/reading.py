"""Read the published CSVs without model dependencies and verify cross-table identities."""

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .schema import ARMS, BASE, DIRECTIONS, GROUPS, HEAD, HERE

OUT = HERE / "report"
NAMES = dict(zip(GROUPS, ("Ouro TRACE", "Ouro CRG", "Inkling TRACE", "Inkling CRG"), strict=True))
METHODS = dict(zip(ARMS, ("无 Fisher", "LoRA", "O-LoRA", "SD-LoRA", "InfLoRA", "Multi-depth Fisher"), strict=True))
CUTS = dict(
    zip(
        HEAD,
        (
            "原更新",
            "旧 A",
            "激活",
            "末轮局部",
            "多读出局部",
            "逐次平方和",
            "末轮完整",
            "多读出联合",
            "平均预测",
        ),
        strict=True,
    )
)


def select(table, **filters):
    return [item for item in table if all(item[k] == str(v) for k, v in filters.items())]


def one(table, **filters):
    found = select(table, **filters)
    if len(found) != 1:
        raise ValueError(f"Expected one record for {filters}, got {len(found)}.")
    return found[0]


def defined(rows, key):
    values = [float(row[key]) for row in rows if row[key] not in ("", None)]
    if not np.isfinite(values).all():
        raise ValueError("Invalid numeric column.")
    return values


def score_balance(rows, goal):
    """Return [original, joint] gross losses, gross gains and paired net effect, on one support."""
    by_metric = {
        k: one(rows, left="joint", right="raw", support="pair", goal=goal, metric=k)
        for k in ("old", "loss", "new", "L")
    }
    old = by_metric["old"]
    switches = old["switches"].split()
    n = int(old["n"])
    if (
        any(row["n"] != old["n"] or row["switches"] != old["switches"] for row in by_metric.values())
        or len(switches) != n
        or len(set(switches)) != n
    ):
        raise ValueError("Different transitions for loss and recovery.")
    if not n:
        return None
    means = {}
    for key, row in by_metric.items():
        right, left = means[key] = np.array([float(row[k]) for k in ("right_value", "left_value")])
        require_equal(left - right, row["mean"])
    require_equal(*means["new"])
    recovery = means["loss"] + means["old"]
    effect = [float(old[k]) for k in ("mean", "lo", "hi")]
    if (
        min(means["loss"]) < -1.0e-10
        or min(recovery) < -1.0e-10
        or min(means["L"]) < -1.0e-10
        or min(means["new"]) <= 0
        or not np.isfinite([*means.values(), recovery]).all()
        or not np.isfinite(effect).all()
        or effect[1] > effect[2]
    ):
        raise ValueError("Invalid matched scores.")
    return dict(
        n=n, target=means["new"][0], kl=means["L"], loss=means["loss"], recovery=recovery, effect=effect
    )


def inventory(sizes, depth):
    k = len(sizes) - 1
    roles = sum(sizes[:-1]) + sum(sizes[1:])
    # The zero and real endpoints of the no-Fisher arm are reused across the sign and main suites.
    calls = 6 * (2**depth - 1 + depth) + 10
    per_pair = 42 + 123 + 42 + 8 * depth + (32 if depth == 4 else 0) + calls
    numbers = dict(directions=k, forced=k * per_pair + (k - 1) * 42, generation=44 * k, tangent=14 * k)
    return numbers, 44 * roles, 19 * roles


def require_equal(a, b):
    if not np.isclose(float(a), float(b), rtol=1.0e-9, atol=1.0e-12):
        raise ValueError(f"Expected equal statistics, got {a} and {b}.")


def check_product(row, k):
    if int(row["n"]) + int(row["omitted"]) != k:
        raise ValueError("Unexpected support for KL factorization.")
    if int(row["n"]):
        require_equal(
            np.prod([float(row[name]) for name in ("U", "per_energy", "rho", "residual")]), row["L"]
        )


class Panel:
    def __init__(self, name, base=OUT):
        self.name = name
        self.title = NAMES[name]
        self.path = Path(base) / name
        self.proof = json.loads((self.path / "verification.json").read_bytes())
        self.transfer = json.loads((self.path / "transfer_verification.json").read_bytes())
        self.score = json.loads((self.path / "score_verification.json").read_bytes())
        self.audit = audit = self.proof["audit"]
        self.depth = audit["depth"]
        self.order = audit["order"]
        self.n = k = len(self.order) - 1
        sizes = [self.proof["tasks"][task]["n"] for task in self.order]
        counts, completions, self.transferred = inventory(sizes, self.depth)
        sizes_ok = all(
            size == (41 if task == "NumGLUE-cm" else 128)
            for task, size in zip(self.order, sizes, strict=True)
        )
        if (
            self.proof["group"] != name
            or f"{audit['model']}-{audit['bench']}" != name
            or self.depth != (4 if name.startswith("ouro-") else 3)
            or k != (7 if name.endswith("-trace") else 9)
            or len(set(self.order)) != k + 1
            or not sizes_ok
            or counts != audit["counts"]
            or completions != audit["completions"]
            or self.transfer["source"] != audit["manifest"]
            or self.transfer["checked"] != k * 19
            or self.transfer["repeated_endpoints"] != k * 2
            or self.score["source"] != audit["manifest"]
            or self.score["conditions"] != 125 * k
            or self.score["completions"] != 125 * completions // 44
            or len(self.score["repeats"]) != 4 * k
            or self.score["tables"]
            != dict(
                score_points=245 * k,
                score_hits=234 * k,
                score_matched=832,
                score_heldout=52 * k,
                score_crossfit=52,
            )
        ):
            raise ValueError(f"Unexpected merged inventory in {self.name}.")
        tables = (
            self.proof["tables"]
            | self.score["tables"]
            | dict(transfer_switches=k * 18, transfer_macro=18, transfer_paired=135)
        )
        self.data = {}
        if {p.stem for p in self.path.glob("*.csv")} != set(tables):
            raise ValueError("Missing or stale table.")
        for table, size in tables.items():
            with (self.path / f"{table}.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != size or not rows:
                raise ValueError(f"Bad size in {name} {table}.")
            self.data[table] = rows
        self.check()

    def get(self, table, **conditions):
        return one(self.data[table], **conditions)

    def rows(self, table, **conditions):
        return select(self.data[table], **conditions)

    def macro(self, label, scheme="adjacent"):
        return self.get("macro", scheme=scheme, label=label)

    def comparison(self, left, right, metric, scheme="adjacent"):
        return self.get("contrasts", scheme=scheme, left=left, right=right, metric=metric)

    def check_score_grid(self):
        curves = {(z["i"], z["label"], z["alpha"]): z for z in self.data["curves"]}
        effects = {(z["i"], z["label"]): z for z in self.rows("effects", scheme="adjacent")}
        for row in self.data["score_points"]:
            i = int(row["i"])
            if [row["old_task"], row["new_task"]] != self.order[i - 1 : i + 1]:
                raise ValueError("Mismatched greedy score task names.")
            require_equal(row["L"], curves[row["i"], row["label"], row["alpha"]]["L"])
            if float(row["alpha"]) == 1.0:
                original = effects[row["i"], row["label"]]
                for k, field in (("old", "old_score_change"), ("new", "new_score_change"), ("loss", "loss")):
                    require_equal(row[k], original[field])
        for row in self.data["score_matched"]:
            if len(row["switches"].split()) != int(row["n"]):
                raise ValueError("Greedy support mismatch.")
            if int(row["n"]):
                require_equal(float(row["left_value"]) - float(row["right_value"]), row["mean"])
                if (
                    row["metric"] == "new"
                    and row["support"] != "same_nll"
                    and abs(float(row["mean"])) > 3.0e-10
                ):
                    raise ValueError("Greedy target mismatch.")
            if row["support"] == "both":
                nll = self.get(
                    "score_matched",
                    left=row["left"],
                    right=row["right"],
                    goal=row["goal"],
                    metric=row["metric"],
                    support="same_nll",
                )
                if nll["switches"] != row["switches"]:
                    raise ValueError("Unequal common NLL and greedy support.")

    def check(self):
        k = self.n
        for table, count in {
            "factors": k * 14,
            "calibration": k,
            "adjacent_test": k * 6,
            "additivity": 6 * k,
            "audit_repeats": 4 * k,
            "generation_continuity": k - 1,
            "continuity": 6 * (k - 1),
            "generation": 88 * k,
            "new_task": len(HEAD) * k,
            "signs": k * 6 * 2**self.depth,
        }.items():
            if len(self.data[table]) != count:
                raise ValueError(f"Incomplete {self.name} {table}.")
        for row in self.data["factor_ratios"]:
            check_product(row, k)
        for label in (*HEAD, *(d + ".r" for d in DIRECTIONS)):
            point = self.macro(label)
            stages = self.rows("effects", scheme="adjacent", label=label)
            if sorted(int(x["i"]) for x in stages) != list(range(1, k + 1)):
                raise ValueError("Missing or duplicated transition.")
            for metric in ("L", "G", "first", "old_score", "new_score", "loss", "recovery"):
                require_equal(np.mean(defined(stages, metric)), point[metric])
            require_equal(float(point["recovery"]) - float(point["loss"]), point["old_score_change"])
            if label.endswith(".r"):
                label = label[:-2]
                for metric in ("L", "G", "old_score", "new_score"):
                    contrast = self.comparison(label, label + ".r", metric)
                    reference = np.mean([float(self.macro(label + f".r{i}")[metric]) for i in range(1, 5)])
                    require_equal(reference, point[metric])
                    require_equal(float(self.macro(label)[metric]) - reference, contrast["mean"])
        self.check_score_grid()
        for row in self.data["new_task"]:
            current = self.get("effects", scheme="adjacent", i=row["i"], label=row["label"])
            require_equal(row["delta_pp"], current["new_score_difference"])
            require_equal(row["G_delta"], -float(current["new_nll_difference"]))
            require_equal(float(row["G_raw"]) + float(row["G_delta"]), current["G"])
            if self.audit["bench"] == "crg":
                require_equal(
                    float(row["delta_pp"]), 100 * (int(row["up"]) - int(row["down"])) / int(row["n"])
                )
                if (
                    not 0
                    <= int(row["format_loss"])
                    <= min(int(row["down"]), int(row["n"]) - int(row["valid"]))
                ):
                    raise ValueError("Inconsistent format loss count.")
        for row in self.data["cross"]:
            require_equal(float(row["S"]) + float(row["X"]), row["J"])
            require_equal(row["L"], row["together"])
            if row["label"] == "raw":
                require_equal(float(row["symmetric_excess"]) + float(row["asymmetry"]), row["excess_signs"])
            if row["arm"] == BASE:
                for metric in ("L", "G"):
                    require_equal(row[metric], self.macro(row["label"])[metric])
        for goal in (0.5, 0.8):
            common = self.rows("matched_common", goal=goal)
            if not common or len({row["switches"] for row in common}) != 1:
                raise ValueError("Matched support changed across common comparisons.")
            for row in [*common, *self.rows("matched", goal=goal)]:
                if len(row["switches"].split()) != int(row["n"]):
                    raise ValueError("Inconsistent matched support.")
                if int(row["n"]):
                    require_equal(float(row["L_left"]) - float(row["L_right"]), row["mean"])
        for i in range(1, k + 1):
            for mode in ("global", "layer"):
                equal = self.rows("transfer_switches", i=i, mode=mode)
                if Counter(x["arm"] for x in equal) != Counter(ARMS):
                    raise ValueError("Mismatched transfer method set.")
                for x in equal:
                    require_equal(equal[0]["energy"], x["energy"])
                    if not 0 < float(x["min_scale"]) <= float(x["max_scale"]) <= 1 + 1.0e-12:
                        raise ValueError("Matched condition amplified the update.")
            reference = self.get("transfer_switches", i=i, arm=BASE, mode="natural")
            for field in ("L", "G", "old_nll_change"):
                require_equal(
                    reference[field], self.get("effects", i=i, label="raw", scheme="unfolded")[field]
                )


def load(base=OUT):
    panels = [Panel(group, base) for group in GROUPS]
    for left, right in zip(panels[:2], panels[2:], strict=True):
        if left.order != right.order or left.proof["tasks"] != right.proof["tasks"]:
            raise ValueError("Unequal task or question panels across backbones.")
    return panels
