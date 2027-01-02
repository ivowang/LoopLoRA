"""Matched panels and reversible frequency compression, without prompts or IDs."""

from dataclasses import dataclass
from collections import defaultdict, Counter
import csv
from pathlib import Path
import io
import numpy as np
from .design import Run, SEEDS, EXTRA, FULL, step_owner, training

DOC = Path(__file__).resolve().parents[2] / "docs" / "empirical_study" / "order-scale"
PUBLIC = DOC / "tables"
OBJECTIVES = ("sft", "rl")
BUDGETS = (48, 96, 192)
INTERNAL = ("math", "code", "if")
MMLU = "mmlu_pro"
ARC = "arc_challenge_dev"
SUITES = (*INTERNAL, ARC, MMLU)
SIZES = dict(zip(SUITES, (96, 96, 96, 297, 12032), strict=True))


def stage(seed, obj, order, t):
    r = Run(seed, obj, order)
    if t not in series(r):
        raise ValueError("Missing panel")
    return f"{step_owner(r, t).key}@{t:03}"


def series(r):
    if r.steps < 192:
        return (r.steps,)
    return (48, 64, 96, 128, 192) if r.order in ("MIX", "RR") else (64, 128, 192)


def ref(seed, obj, order, n):
    if n not in BUDGETS or order not in (FULL if n == 192 else ("MCI", "RR", "MIX")):
        raise ValueError("Invalid budget arm")
    return stage(seed, obj, EXTRA[n] if order == "MCI" and n != 192 else order, n)


def registry(seeds=SEEDS, objectives=OBJECTIVES):
    keys = [
        stage(r.seed, r.objective, r.order, t)
        for r in training()
        if r.seed in seeds and r.objective in objectives
        for t in series(r)
    ]
    if not keys or (len(set(keys)) != len(seeds) * len(objectives) * 27):
        raise ValueError("Invalid training collection")
    return ["start", *dict.fromkeys(keys)]


def canonical_bits(v):
    x = np.asarray(v)
    if x.ndim != 1 or not len(x) or not np.isin(x, [0, 1]).all():
        raise ValueError("Nonbinary outcomes")
    return np.packbits(x.astype(np.uint8), bitorder="little").tobytes().hex()


def read_bits(text, n):
    v = np.frombuffer(bytes.fromhex(text), dtype="u1")
    x = np.unpackbits(v, bitorder="little")[:n]
    if len(x) != n or np.packbits(x, bitorder="little").tobytes().hex() != text:
        raise ValueError("Non-canonical packed outcome")
    return x


@dataclass
class QuestionPanel:
    name: str
    categories: list
    ids: list
    success: np.ndarray  # distinct model × question
    aux: np.ndarray  # A selections for multiple choice, length-capped for generations
    first_gold: np.ndarray  # -1 for open answers

    def validate(self):
        m, n = self.success.shape
        if (
            not n
            or not m
            or self.aux.shape != (m, n)
            or self.first_gold.shape != (n,)
            or len(self.ids) != n
            or len(self.categories) != n
        ):
            raise ValueError("Columns misaligned")
        if not (
            np.isin(self.success, [0, 1]).all() and np.isin(self.aux, [0, 1]).all()
        ):
            raise ValueError("Nonbinary scores")
        if self.name in (MMLU, ARC):
            if (
                not np.isin(self.first_gold, [0, 1]).all()
                or np.any((self.success != self.first_gold) & (self.aux == 1))
                or np.any((self.aux != self.success) & (self.first_gold == 1))
            ):
                raise ValueError("Inconsistent first choice")
        elif self.name not in INTERNAL or (self.first_gold != -1).any():
            raise ValueError("Unknown panel type")


def encode(panel):
    panel.validate()
    families = defaultdict(list)
    for i, key in enumerate(panel.ids):
        tag = panel.categories[i]
        if (
            "|" in tag
            or not tag
            or len(tag) > 64
            or not all(c.isascii() and (c.isalnum() or c in " _-") for c in tag)
        ):
            raise ValueError("Unsafe group tag")
        families[key].append(
            (
                tag,
                str(panel.first_gold[i]),
                canonical_bits(panel.success[:, i]),
                canonical_bits(panel.aux[:, i]),
            )
        )
    patterns = Counter(tuple(sorted(v)) for v in families.values())
    result = []
    for group, n in sorted(patterns.items()):
        fields = ["|".join(c) for c in zip(*group, strict=True)]
        result.append(
            dict(
                suite=panel.name,
                n=n,
                category=fields[0],
                first_gold=fields[1],
                score=fields[2],
                aux=fields[3],
            )
        )
    return result


def decode(name, rows, m):
    tags, groups, ys, aux, gold = [], [], [], [], []
    for row in rows:
        if row["suite"] != name or not 1 <= int(row["n"]) <= SIZES[name]:
            raise ValueError("Invalid frequency")
        entries = list(
            zip(
                *(
                    str(row[k]).split("|")
                    for k in ("category", "first_gold", "score", "aux")
                ),
                strict=True,
            )
        )
        if not 1 <= len(entries) <= (2 if name == MMLU else 1):
            raise ValueError("Unknown family size")
        for _ in range(int(row["n"])):
            key = len(groups)
            for tag, first, y, a in entries:
                tags.append(tag)
                groups.append(key)
                ys.append(read_bits(y, m))
                aux.append(read_bits(a, m))
                gold.append(int(first))
    # Signed types protect downstream differences.
    z = QuestionPanel(
        name,
        tags,
        groups,
        np.column_stack(ys).astype(np.int16),
        np.column_stack(aux).astype(np.int16),
        np.array(gold),
    )
    z.validate()
    return z


def emit(folder, name, items, check):
    if not items:
        raise ValueError("No export")
    with io.StringIO(newline="") as f:
        keys = list(dict.fromkeys(k for item in items for k in item))
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(items)
        data = f.getvalue().encode("utf8")
    dst = Path(folder) / (name + ".csv")
    if check:
        if dst.read_bytes() != data:
            raise ValueError("Stale table " + name)
    else:
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_bytes(data)


def read_csv(folder, name):
    with (Path(folder) / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def recover(folder, keys):
    manifest = read_csv(folder, "states")
    if [(int(r["index"]), r["key"]) for r in manifest] != list(enumerate(keys)):
        raise ValueError("Wrong state mapping")
    records = read_csv(folder, "anonymous-items")
    if set(x["suite"] for x in records) != set(SUITES):
        raise ValueError("Incomplete panel list")
    panels = {}
    for name in SUITES:
        rows = [r for r in records if r["suite"] == name]
        z = decode(name, rows, len(keys))
        if len(z.ids) != SIZES[name] or len(set(z.ids)) != (
            11874 if name == MMLU else len(z.ids)
        ):
            raise ValueError("Missing items or questions")
        if [{**r, "n": str(r["n"])} for r in encode(z)] != rows:
            raise ValueError("Non-canonical frequency table")
        panels[name] = z
    table = read_csv(folder, "scores")
    if [(r["key"], r["suite"]) for r in table] != [
        (key, name) for key in keys for name in SUITES
    ]:
        raise ValueError("Wrong ordering")
    for idx, row in enumerate(table):
        p = panels[row["suite"]]
        i = idx // len(SUITES)
        if (int(row["n"]), int(row["hit"]), int(row["aux"])) != (
            len(p.ids),
            p.success[i].sum(),
            p.aux[i].sum(),
        ):
            raise ValueError("Changed anonymous distribution")
    return panels
