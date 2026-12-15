"""Secondary item-level retention on the five TRACE tasks scored by accuracy."""

from functools import cache
import math

from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task
from ..audit import require
from ..common import digest, read
from .trace_data import EXT, ORDER, rows
from .trace_io import read_examples, write_examples

ACCURACY = tuple(t for t in ORDER if t.casefold() in TRACE_EXACT_MATCH_TASKS or t == "ScienceQA")
FILE = EXT/"trace-preflight/test-labels.jsonl.gz"


def observed(task, text):
    return text[:1] if task == "ScienceQA" else text


def anchors(root):
    result = []
    for task in ACCURACY:
        refs = rows(root, task, "test")
        labels = [observed(task, x["target"]) for x in refs]
        result.append(dict(task=task, ids_sha256=digest([x["id"] for x in refs]),
                           exact=[digest(t) for t in labels],
                           trimmed=[digest(t if task == "ScienceQA" else t.strip()) for t in labels]))
    return result


def freeze(root):
    result = anchors(root)
    if not FILE.exists():
        write_examples(FILE, result)
    require(read_examples(FILE) == result, "Changed label hashes")


@cache
def load(data):
    records = read_examples(FILE)
    require(tuple(x["task"] for x in records) == ACCURACY, "Missing accuracy task")
    if data is not None:
        require(anchors(data) == records, "Label hashes disagree with references")
    plan = read(FILE.parent/"trace-inputs.json")
    for row in records:
        spec = plan["tasks"][row["task"]]["test"]
        require(row["ids_sha256"] == spec["ids_sha256"]
                and len(row["exact"]) == len(row["trimmed"]) == spec["count"], "Missing labels")
    return {row["task"]: row for row in records}


def matches(task, records, point, labels):
    require(point["ids_sha256"] == labels["ids_sha256"] == digest([x["id"] for x in records]),
            "Unpaired accuracy labels")
    answers = [observed(task, x["prediction"]) for x in records]

    def hits(key, score):
        values = [x.strip() if key == "trimmed" and task != "ScienceQA" else x for x in answers]
        correct = frozenset(i for i, (value, target) in enumerate(zip(values, labels[key], strict=True))
                            if value and digest(value) == target)
        require(math.isclose(len(correct)/len(answers), point[score], rel_tol=0., abs_tol=1e-12),
                f"{task} {score} differs from item-level decisions")
        return correct

    correct = hits("exact", "score")
    require(correct <= hits("trimmed", "trimmed"), "Whitespace treatment removed a correct match")
    return correct


def science_format(records, labels, correct, refs=None):
    """Exploratory only. Compare the first non-whitespace character with the original answer letter."""
    ids = [r["id"] for r in records]
    letters = {digest(x) for x in "ABCD"}
    require(labels["task"] == "ScienceQA" and labels["ids_sha256"] == digest(ids)
            and len(records) == len(labels["exact"]) and set(labels["exact"]) <= letters,
            "Unpaired ScienceQA labels or unexpected reference letter")
    texts = [r["prediction"] for r in records]
    cleaned = [text.lstrip() for text in texts]
    aligned = {i for i, (s, h) in enumerate(zip(cleaned, labels["exact"], strict=True))
               if s and digest(s[0]) == h}
    leading = {i for i, s in enumerate(texts) if s[:1].isspace()}
    require(correct <= aligned and (aligned-correct) <= leading, "Unexplained change in first-letter matches")
    if refs is not None:
        require([x["id"] for x in refs] == ids and
                math.isclose(score_task("ScienceQA", cleaned, refs), len(aligned)/len(ids), abs_tol=1e-12),
                "Non-whitespace diagnostic disagrees with the reference scorer")
    return dict(count=len(texts), leading=len(leading), initial_lf=sum(s.startswith("\n") for s in texts),
                initial_space=sum(s.startswith(" ") for s in texts), strict_correct=len(correct),
                extra_correct=len(aligned-correct), adjusted_correct=len(aligned))
