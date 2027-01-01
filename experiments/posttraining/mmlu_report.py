"""Rebuild prompts and decode saved single-option tokens. Aggregate without text or IDs."""

import math
import os

from .common import root, digest, verified_corpus, sha
from .formatting import table, one
from .records import read, panel_scores, uncompress
from .mmlu_check import (
    ENDS,
    N,
    SIZES,
    SUITE,
    controls,
    source,
    inputs,
    make_panel,
    decode_tokens,
    receipt,
)
from .mmlu_stats import (
    average,
    grouping,
    measurements,
    contrasts,
    split_on_a,
    positions,
)
from .numeric_report import verify_events
from .mmlu_origins import records
from .report import emit


def verify_lengths(items, choices):
    for x, p in zip(items, choices, strict=True):
        if len(x["options"]) != len(p) or any(i not in range(len(p)) for i in p):
            raise ValueError("Missing or malformed predictions")


def collect_shard(choices, parts, slots, actual, expected):
    if actual["point"] != expected["point"] or actual["qkv"] != expected["qkv"]:
        raise ValueError("Wrong checkpoint or QKV")
    for j, (rows, batch, tokens, seconds) in enumerate(
        zip(parts, slots, actual["tokens"], actual["elapsed"], strict=True)
    ):
        if seconds <= 0 or not math.isfinite(seconds):
            raise ValueError("Invalid generation duration")
        for i, c in zip(batch, decode_tokens(rows, tokens), strict=True):
            if len(choices[i]) != j:
                raise ValueError("Missing or repeated rotation")
            choices[i].append(c)


def load_shards(tok, raw, rows, config):
    timings = []
    pred = {point: [[] for _ in raw] for point in ENDS}
    for shard in range(4):
        parts, slots, cfg = make_panel(tok, raw, rows, config, shard)
        path = receipt(shard)
        record = read(path)
        data = record["data"]
        if (
            record["sha"] != digest(data)
            or data["settings"] != cfg
            or data["device"] != str(shard)
            or not all(e.get("verified_at_exit") is True for e in data["events"])
        ):
            raise ValueError("Wrong MMLU diagnostic receipt")
        verify_events(data["events"], controls(), 0)
        for expected, panel in zip(config, data["panels"], strict=True):
            point = expected["point"]
            collect_shard(pred[point], parts, slots, panel, expected)
            timings.append(
                dict(
                    shard=shard,
                    point=point,
                    n=len(parts[0]),
                    answers=SIZES[shard],
                    input_tokens=sum(len(x["p"]) for batch in parts for x in batch),
                    seconds=sum(panel["elapsed"]),
                    qkv=expected["qkv"],
                    receipt=sha(path),
                )
            )
        del parts
        print("checked", shard, flush=True)
    for x in pred.values():
        verify_lengths(raw, x)
    return pred, timings


def reference(rows, point, version):
    if version not in ("primary", "fixed"):
        raise ValueError("Unexpected reference")
    sub = root() if version == "primary" else root() / "fixed-reduction"
    p = sub / "eval" / point / "d4" / "external" / SUITE
    scores, info = panel_scores(p)
    original = root() / "eval" / point / "d4" / "external" / SUITE
    if (
        read(p / "generated.json")["settings"]
        != read(original / "generated.json")["settings"]
    ):
        raise ValueError("Settings mismatch")
    source_table = "evaluations" if version == "primary" else "fixed-decode"
    key = one(table(source_table), point=point, suite=SUITE, depth=4, mode="external")
    if any(key[k] != info[k] for k in ("score_sha", "draw_sha")):
        raise ValueError(f"{version} reference changed")
    result = []
    for x, y, z in zip(
        rows, scores, uncompress(p / "generations.json.gz"), strict=True
    ):
        label = y["choice"]
        if (
            x["uid"] != y["uid"]
            or not 0 <= label < len(x["allow"])
            or z["ids"] != [x["allow"][label]]
            or (label == x["truth"]["answer"]) != y["score"]
        ):
            raise ValueError("Choice or score not verifiable")
        result.append(label)
    return result


def run():
    from transformers import AutoTokenizer

    verified_corpus()
    tok = AutoTokenizer.from_pretrained(
        os.environ["BASE_MODEL"], trust_remote_code=True
    )
    raw = source()
    rows, config = inputs(tok, raw)
    pred, timings = load_shards(tok, raw, rows, config)
    gold = [x["answer_index"] for x in raw]
    sizes = [len(x["options"]) for x in raw]
    origins = []
    ten = [i for i, x in enumerate(raw) if len(x["options"]) == 10]
    facts, angles, choices, descriptive, effects = [], [], [], [], []
    series = {}
    for point, answers in pred.items():
        series[point] = measurements(gold, answers)
        for row in positions([gold[i] for i in ten], [answers[i] for i in ten], 10):
            angles.append(dict(point=point, **row))
    for version in ("primary", "fixed", "unshifted"):
        chosen = {}
        for p in ENDS:
            baseline = [r[0] for r in pred[p]]
            x = baseline if version == "unshifted" else reference(rows, p, version)
            chosen[p] = x
            choices.append(
                dict(
                    version=version,
                    point=p,
                    n=N,
                    select_A=x.count(0),
                    correct=sum(u == g for u, g in zip(x, gold, strict=True)),
                    changed=sum(u != v for u, v in zip(x, baseline, strict=True)),
                    binary_changed=sum(
                        (u == g) != (v == g)
                        for u, v, g in zip(x, baseline, gold, strict=True)
                    ),
                )
            )
        origins.extend(records(version, gold, sizes, chosen))
        for obj in ("sft", "rl"):
            first, second = [chosen[f"{a}-{obj}-192"] for a in ("seq", "mixed")]
            for r in split_on_a(gold, first, second):
                facts.append(dict(version=version, objective=obj, **r))
    origins.extend(records("cyclic", gold, sizes, pred))
    for view, count in (
        ("all", N),
        ("ten", 9981),
        ("screened", 10456),
        ("grouped", 11874),
    ):
        groups = grouping(raw, view)
        if len(groups) != count:
            raise ValueError("Changed analysis set")
        summaries = {p: average(items, groups) for p, items in series.items()}
        for p, values in summaries.items():
            descriptive.append(
                dict(
                    subset=view,
                    point=p,
                    n=count,
                    **{k: float(100 * v.mean()) for k, v in values.items()},
                )
            )
        for obj in ("sft", "rl"):
            a, b = [summaries[f"{q}-{obj}-192"] for q in ("seq", "mixed")]
            for metric, entry in contrasts(a, b).items():
                effects.append(dict(subset=view, objective=obj, metric=metric, **entry))
    for tag, data in (
        ("timing", timings),
        ("split", facts),
        ("positions", angles),
        ("original", choices),
        ("summary", descriptive),
        ("effects", effects),
        ("start-patterns", origins),
    ):
        emit("mmlu-" + tag, data)
        print(tag, len(data))


if __name__ == "__main__":
    run()
