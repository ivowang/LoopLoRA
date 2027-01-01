"""Replay the fixed scorers on immutable saved generations. Never replace original scores."""

import argparse
from itertools import islice
from pathlib import Path
import os

from .common import digest, root, write, verified_corpus
from .evaluate import (
    ensure_weights,
    parse,
    validate_draw,
    verify_order,
    options_check,
    group_size,
    panel,
    suites,
    path,
)
from .external import DEV, MC
from .records import DEV as INTERNAL
from .records import read, uncompress, panel_scores
from .report import coverage, emit
from .proofs import confirm_replay, version_hash
from .scoring import score


def verify_protocol(cfg, n):
    mode, suite = cfg["mode"], cfg["suite"]
    parse(cfg["point"], mode, cfg["depth"])
    if (
        suite not in suites(mode)
        or cfg["n"] != n
        or cfg["length"] != (1 if suite in (*MC, DEV) else 1024)
        or cfg["group"] != group_size(mode)
        or cfg["temperature"] != float(mode == "sample")
    ):
        raise ValueError("Draw settings differ from fixed protocol")


def check_tokens(reply, mc):
    token_ids = reply["ids"]
    end = reply["end"]
    if mc:
        ok = end == "choice" and len(token_ids) == 1
    else:
        ok = (
            0 < len(token_ids) <= 1024
            and not any(t in (0, 2) for t in token_ids[:-1])
            and (
                (end == "stop" and token_ids[-1] in (0, 2))
                or (end == "length" and len(token_ids) == 1024)
            )
        )
    if not ok:
        raise ValueError("Wrong answer boundary")


def recount(expected, actual, row):
    if (
        expected["uid"] != row["uid"]
        or expected["domain"] != row["domain"]
        or expected["n_tokens"] != len(actual["ids"])
        or any(expected[k] != actual[k] for k in ("uid", "sample", "end"))
    ):
        raise ValueError("Differing item or generation")
    for k in ("source", "rate", "category", "difficulty"):
        if expected.get(k) != row.get(k):
            raise ValueError("Changed stratum")
    extra = set(expected) - {"domain", "n_tokens", "source", "rate", "category", "difficulty"}
    if extra != set(actual) - {"ids"}:
        raise ValueError("Changed fields")
    return (expected["score"] != actual["score"], any(expected[k] != actual[k] for k in extra))


def replay(tok, key, counts, version, force):
    point, d, mode, suite = key
    folder = path(point, mode, d, suite)
    cfg = read(folder / "generated.json")["settings"]
    verify_protocol(cfg, counts[suite])
    validate_draw(cfg, ensure_weights(*parse(point, mode, d)), suite)
    prior, totals = panel_scores(folder)
    fingerprint = digest([version, cfg, totals["draw_sha"], totals["score_sha"]])
    out = root() / "regrade" / point / f"d{d}" / mode / (suite + ".json")
    if out.is_file() and not force and (saved := read(out))["signature"] == fingerprint:
        confirm_replay(saved, cfg, totals, fingerprint)
        return saved
    draws = uncompress(folder / "generations.json.gz")
    g = cfg["group"]
    labels = panel(suite, tok, True)
    keys = []
    mismatches = changed = count = successes = 0
    mc = suite in (*MC, DEV)
    while rows := list(islice(labels, 4 if suite == "livecodebench_v6" else 96)):
        subset = draws[count : count + len(rows) * g]
        verify_order(rows, subset, g)
        for x in subset:
            check_tokens(x, mc)
        keys.extend([[r["uid"], r["p"]] for r in rows])
        if mc:
            for row, x in zip(rows, subset, strict=True):
                x.update(options_check(row, x))
        else:
            score(rows, subset, tok, g)
        for i, x in enumerate(subset):
            flipped, different = recount(prior[count], x, rows[i // g])
            mismatches += int(flipped)
            changed += int(different)
            successes += int(x["score"])
            count += 1
    if (
        count != len(prior)
        or digest(keys) != cfg["prompt_sha256"]
        or len(set(k[0] for k in keys)) != len(keys)
        or g * sum(len(k[1]) for k in keys) != totals["prompt_tokens"]
    ):
        raise ValueError("Incomplete or misaligned prompts")
    record = dict(
        point=point,
        depth=d,
        mode=mode,
        suite=suite,
        questions=len(keys),
        n=count,
        primary=totals["success"],
        replayed=successes,
        changed_score=mismatches,
        changed_any=changed,
        signature=fingerprint,
    )
    write(out, record)
    print(point, d, mode, suite, count, mismatches, changed, flush=True)
    confirm_replay(record, cfg, totals, fingerprint)
    return record


def selection(keys, points, only, complete):
    if complete and (points or only):
        raise ValueError("A partial check cannot publish a complete report")
    selected = {k for k in keys if (not points or k[0] in points) and (not only or k[3] in only)}
    if (
        not selected
        or set(points or ()).difference(x[0] for x in selected)
        or set(only or ()).difference(x[3] for x in selected)
    ):
        raise ValueError("Unknown panel selection")
    return selected


def main(force=False, complete=False, points=None, only=None):
    from transformers import AutoTokenizer

    verified_corpus()
    package = Path(__file__).parent
    version = version_hash()
    counts = {k: v["rows"] for k, v in read(package / "public/manifest.json")["suites"].items()}
    counts.update({k: 96 for k in INTERNAL[:3]})
    counts[DEV] = 297
    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    required = selection(coverage(), points, only, complete)
    keys = sorted(k for k in required if (path(k[0], k[2], k[1], k[3]) / "complete.json").is_file())
    if complete and set(keys) != required:
        raise ValueError("Missing evaluation panels")
    records = [replay(tok, key, counts, version, force) for key in keys]
    if complete:
        emit("regrade", records)
    print(
        "panels",
        len(keys),
        "answers",
        sum(x["n"] for x in records),
        "score changes",
        sum(x["changed_score"] for x in records),
        "any change",
        sum(x["changed_any"] for x in records),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--complete", action="store_true")
    p.add_argument("--points", nargs="+")
    p.add_argument("--only", nargs="+")
    main(**vars(p.parse_args()))
