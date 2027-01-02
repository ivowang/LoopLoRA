"""Fail closed on training regrade differences. A separate CPU review can attest
one exact code-status change, never a change of a score or empty-answer flag.
Metadata consumers do not load torch, candidates or the question corpus.
"""

import argparse
import gzip
import json
import re
from experiments.posttraining.common import digest, sha, write
from .design import Run, path

FAILURES = {"wrong", "execution_failed"}
REPEATS = 8


def check(condition):
    if not condition:
        raise ValueError("Unresolved replay variance or invalid status review")


def failure(label):
    return (
        type(label) is list
        and len(label) == 3
        and label[0] is False
        and label[2] is False
        and type(label[1]) is str
        and label[1] in FAILURES
    )


def inspect_difference(run, src):
    check(run.rl and src.is_file() and src.parent == run.folder / "replay-variance")
    diff = json.loads(src.read_bytes())
    check(type(diff) is list and len(diff) == 1)
    row = diff[0]
    check(type(row) is dict and row.keys() == {"step", "index", "before", "after"})
    step = row["step"]
    check(
        type(step) is int
        and run.shared < step <= run.steps
        and type(row["index"]) is int
        and 0 <= row["index"] < 96
        and src.name == f"{step:03d}-{digest(diff)}.json"
        and failure(row["before"])
        and failure(row["after"])
        and row["before"] != row["after"]
    )
    return row


def binding(run, seal, item, src):
    step = json.loads(path(run, item["step"]).read_bytes())
    check(step["step"] == item["step"] and seal["signature"]["arm"] == run.key)
    return dict(
        arm=run.key,
        trajectory=seal["steps"],
        verifier=seal["signature"]["verifier"],
        rollout=step["rollout"],
        difference=sha(src),
    )


def validate_evidence(source, evidence):
    check(
        type(evidence) is dict
        and evidence.keys()
        == (source.keys() | {"domain", "advantages_equal", "repeats", "wins"})
        and all(evidence[k] == v for k, v in source.items())
        and evidence["domain"] == "code"
        and evidence["advantages_equal"] is True
        and type(evidence["wins"]) is int
        and 0 <= evidence["wins"] <= 7
        and type(evidence["repeats"]) is list
        and len(evidence["repeats"]) == REPEATS
        and all(map(failure, evidence["repeats"]))
    )


def replay_receipts(run, seal):
    original = {p.name: p for p in (run.folder / "replay-variance").glob("*.json")}
    reviewed = {p.name: p for p in (run.folder / "status-review").glob("*.json")}
    check(original.keys() == reviewed.keys())
    result = {}
    for name, src in sorted(original.items()):
        item = inspect_difference(run, src)
        target = reviewed[name]
        validate_evidence(
            binding(run, seal, item, src), json.loads(target.read_bytes())
        )
        result[name] = sha(target)
    return result


def confirm_replay(run, seal, proof):
    receipts = replay_receipts(run, seal)
    check(proof.get("status_reviews", {}) == receipts)
    if receipts:
        check(proof.get("verified_advantage_groups") == 12 * (run.steps - run.shared))


def confirm_prior(run, seal, proof):
    # A new, individually reviewed incident can only be added by a full re-audit.
    # All previously attested evidence must remain identical.
    prior = proof.get("status_reviews", {})
    check(prior.items() <= replay_receipts(run, seal).items())
    if prior:
        check(proof.get("verified_advantage_groups") == 12 * (run.steps - run.shared))


def match_group(run, step, receipts, groups, tags):
    for name, expected in receipts.items():
        if not name.startswith(f"{step:03d}-"):
            continue
        item = inspect_difference(run, run.folder / "replay-variance" / name)
        dest = run.folder / "status-review" / name
        check(sha(dest) == expected)
        evidence = json.loads(dest.read_bytes())
        i = item["index"]
        group = groups[i // 8]
        check(
            group["domain"] == evidence["domain"] == "code"
            and group["wins"] == evidence["wins"]
            and failure(list(tags[i]))
            and list(tags[i]) == item["before"]
        )


def regrade_difference(run, diff, receipts):
    step = diff[0]["step"]
    dest = run.folder / "replay-variance" / f"{step:03d}-{digest(diff)}.json"
    if dest.name in receipts:
        check(dest.is_file() and digest(json.loads(dest.read_bytes())) == digest(diff))
        return
    if not dest.exists():
        write(dest, diff)
    raise ValueError(f"Regrading mismatch {run.key} step {step}")


def equal_advantages(before, after):
    import torch
    from experiments.posttraining.policy import advantages

    check(len(before) == len(after) and len(before) % 8 == 0)
    check(all(type(x) is bool for x in before + after))

    def compute(scores):
        return advantages(torch.tensor(scores).view(-1, 8))

    return before == after and torch.equal(compute(before), compute(after))


def examine(item, q, replies, decode, grade, record=None):
    i = item["index"]
    x = replies[i]
    check(
        q["domain"] == "code"
        and x["uid"] == q["uid"]
        and x["sample"] == i % 8
        and x["empty"] is False
        and x["score"] is False
        and [x["score"], x["status"], x["empty"]] == item["before"]
    )
    text = decode(x["ids"])
    check(text.strip())
    start = i // 8 * 8
    scores = [y["score"] for y in replies[start : start + 8]]
    check(len(scores) == 8)

    def compare(score):
        return equal_advantages(scores, [*scores[: i % 8], score, *scores[i % 8 + 1 :]])

    check(compare(item["after"][0]))
    repeats = []
    for _ in range(REPEATS):
        result = grade(text, q)
        repeats.append([result["score"], result["status"], False])
        if record:
            record(repeats)
    check(all(failure(label) and compare(label[0]) for label in repeats))
    return dict(domain="code", repeats=repeats, wins=sum(scores), advantages_equal=True)


def review(run, name):
    from experiments.posttraining.common import verified_corpus, subset
    from experiments.posttraining.scoring import answer, grade
    from .audit import (
        batches,
        tokenizer,
        require_sealed,
        signature,
        start_hash,
        prompt_order,
        summarize_groups,
    )

    check(re.fullmatch(r"[0-9]{3}-[a-f0-9]{64}\.json", name))
    src = run.folder / "replay-variance" / name
    item = inspect_difference(run, src)
    receipt = verified_corpus()
    seal = require_sealed(run)
    schedule = batches(run, subset("train"))
    check(
        signature(run, receipt, prompt_order(schedule), start_hash(run.seed))
        == seal["signature"]
    )
    step = item["step"]
    batch = schedule[step - 1]
    entry = json.loads(path(run, step).read_bytes())
    source = binding(run, seal, item, src)
    file = path(run, step, "replies")
    check(
        source["rollout"] == sha(file) and entry["prompts"] == [x["uid"] for x in batch]
    )
    with gzip.open(file, "rt") as f:
        replies = json.load(f)
    summarize_groups(batch, replies, entry)
    tok = tokenizer()
    dest = run.folder / "status-review" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Any interruption or failed check leaves a non-valid receipt and blocks resampling.
    with dest.open("x") as f:
        json.dump(dict(**source, repeats=[]), f)

    def record(repeats):
        write(dest, dict(**source, repeats=repeats))

    evidence = dict(
        **source,
        **examine(
            item,
            batch[item["index"] // 8],
            replies,
            lambda ids: answer(tok, ids),
            grade,
            record,
        ),
    )
    validate_evidence(source, evidence)
    write(dest, evidence)
    print(
        run.key,
        step,
        item["index"],
        "group wins",
        evidence["wins"],
        "repeats",
        [x[1] for x in evidence["repeats"]],
        "review",
        sha(dest),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Run.parse)
    parser.add_argument("filename")
    args = parser.parse_args()
    review(args.run, args.filename)
