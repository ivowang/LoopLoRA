"""Fail-closed data and run audit. Recompute every reward using the archived IDs."""

from collections import Counter
import argparse
import gzip
import json
import math
import os
from statistics import mean

from .common import digest, manifest, root, sha, subset, write, verifier_hash
from .data import CodeIndex, exclusions, fingerprint, prepared_prompt, SPLITS, turns
from .decode import prompt_ids, seed_for
from .policy import DOMAINS
from .scoring import score
from .sources import files
from .train import ARMS, GROUP, STEPS, checkpoint, read_state, recipe, run_dir, schedule


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)


def verify_data():
    import pyarrow.parquet as pq
    import torch

    tok = tokenizer()
    report = manifest()
    index, hashes = exclusions()
    require(hashes == report["external_sha256"], "Changed exclusion pool")
    rows = []
    for split, n in SPLITS.items():
        batch = subset(split)
        require(Counter(r["domain"] for r in batch) == {d: n for d in DOMAINS}, "Split counts")
        rows.extend(batch)
    require(len(set(r["uid"] for r in rows)) == len(rows), "Duplicated ids")
    require(
        len({seed_for("rl", r["uid"], j) for r in rows for j in range(GROUP)}) == len(rows) * GROUP,
        "Seed collision",
    )
    checks = {}
    code_index = CodeIndex.from_public()
    for domain in DOMAINS:
        ref = report["domains"][domain]
        require(
            sum(ref["excluded"].values()) + ref["unexamined"] + ref["selected"] == ref["candidates"],
            "Invalid screening totals",
        )
        text = {}
        for path, _, _ in files(domain):
            require(sha(path) == ref["source_sha256"][path.name], "Changed source")
            for raw in pq.read_table(path, columns=["custom_id", "messages"]).to_pylist():
                text[raw["custom_id"]] = raw
        group = [r for r in rows if r["domain"] == domain]
        for row in group:
            if domain == "code":
                require(code_index.match_or_add(row["truth"]) is None, "Overlapping function or cases")
            q = turns(text[row["key"]])
            require(digest(fingerprint(q)) == row["prompt_hash"], "Incorrect raw question")
            require(index.match(q) is None, "Duplicate or public question")
            index.add(q, domain)
            expected = prepared_prompt(domain, q, row["truth"].get("function"))
            require(prompt_ids(tok, expected) == row["p"], "Question changed")
            require(
                row["a"][-1] == 2 and not set(tok.all_special_ids).intersection(row["a"][:-1]),
                "Special token in demonstration",
            )
            require(len(row["a"]) <= 1024 and len(row["p"]) <= 896, "Invalid example size")
        answers = [dict(ids=r["a"]) for r in group]
        score(group, answers, tok)
        failures = [
            (r["uid"], x["status"]) for r, x in zip(group, answers, strict=True) if not x["score"]
        ]
        checks[domain] = dict(count=len(group), failures=len(failures))
        print(domain, checks[domain], failures[:3], flush=True)
        require(not failures, "A demonstration failed regrading")
    model_sha = sha(os.path.join(os.environ["BASE_MODEL"], "model.safetensors"))
    require(
        model_sha == "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af", "Wrong model"
    )
    out = dict(
        manifest=digest(report),
        verifier=verifier_hash(),
        checks=checks,
        base_weights=model_sha,
        trainable_parameters=24 * 2 * 2 * 2048 * 8,
        torch=str(torch.__version__),
    )
    write(root() / "corpus" / "audit.json", out)
    return out


def confirm_batch(ids, replies, tokens, reward):
    require(len(replies) == len(ids) * GROUP, "Missing sample")
    require(sum(len(x["ids"]) for x in replies) == tokens, "Token count changed")
    require(sum(x["score"] for x in replies) / len(replies) == reward, "Incorrect batch reward")
    for i, reply in enumerate(replies):
        require((reply["uid"], reply["sample"]) == (ids[i // GROUP], i % GROUP), "Group order")
        require(0 < len(reply["ids"]) == len(reply["old"]) <= 1024, "Tokens vs behavior scores")
        require(all(math.isfinite(x) and x <= 1.0e-4 for x in reply["old"]), "Invalid logprob")
        require(reply["score"] == (reply["status"] == "pass"), "Inconsistent label")
        require(
            (reply["end"] == "stop" and reply["ids"][-1] in (0, 2))
            or (reply["end"] == "length" and len(reply["ids"]) == 1024),
            "Unexpected end",
        )


def summary(rows):
    out = {
        key: sum(r[key] for r in rows)
        for key in (
            "tokens",
            "inputs",
            "learn_s",
            "generate_s",
            "judge_s",
            "sync_s",
            "reference_s",
            "forward_s",
            "backward_s",
            "optimizer_s",
        )
        if key in rows[0]
    }
    out.update(
        {
            key: mean(r[key] for r in rows)
            for key in (
                "loss",
                "token_ce",
                "grad",
                "mixed",
                "all_wrong",
                "all_right",
                "reward",
                "truncation",
                "empty",
                "malformed",
                "sampled_entropy",
                "kl",
                "clipped",
                "behavior_mae",
            )
            if key in rows[0]
        }
    )
    out.update(
        seconds=rows[-1]["timestamp"] - rows[0]["timestamp"] + rows[0]["step_s"],
        active_s=sum(r["step_s"] for r in rows),
        peak_gib=max(r["peak_gib"] for r in rows),
        completed=len(rows),
    )
    return out


def audit_run(arm):
    folder = run_dir(arm)
    end = json.loads((folder / "complete.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    require(end["signature"] == config and config["settings"] == recipe(arm), "Bad metadata")
    require(config["corpus"] == digest(manifest()), "Different corpus")
    warm = arm == "warm"
    rl = arm.endswith("-rl")
    if not warm:
        require(config["warm"] == sha(checkpoint("warm", 96)), "Different warm-up")
    expected = schedule(arm, subset("warm" if warm else "train"))
    rows = [
        json.loads((folder / "steps" / f"{i:03d}.json").read_text()) for i in range(1, len(expected) + 1)
    ]
    require(digest(rows) == end["steps"], "Modified history")
    require(config["order"] == digest([r["prompts"] for r in rows]), "Order hash")
    final = read_state(folder / "latest.pt")
    require(
        final["step"] == len(expected)
        and all(int(s["step"]) == len(expected) for s in final["optimizer"]["state"].values()),
        "Missing optimizer state",
    )
    require(end["checkpoint"] == sha(checkpoint(arm, len(rows))), "Different final checkpoint")
    if rl:
        tok = tokenizer()
    for b, step in enumerate(rows, 1):
        prompts = expected[b - 1]
        require(step["step"] == b and step["prompts"] == [p["uid"] for p in prompts], "Training IDs")
        require(
            step["lr"] == config["settings"]["lr"] * min(1.0, b / config["settings"]["warmup"]),
            "Schedule",
        )
        if (b in STEPS and not warm) or b == len(rows):
            require(step["checkpoint"] == sha(checkpoint(arm, b)), "Different saved adapter")
        if rl:
            path = folder / "replies" / f"{b:03d}.json.gz"
            require(sha(path) == step["rollout"], "Rollout checksum")
            with gzip.open(path, "rt") as f:
                replies = json.load(f)
            confirm_batch(step["prompts"], replies, step["tokens"], step["reward"])
            old = [(x["score"], x["status"]) for x in replies]
            score(prompts, replies, tok, GROUP)
            require(old == [(x["score"], x["status"]) for x in replies], f"Unstable reward {arm} {b}")
        else:
            require(sum(len(p["a"]) for p in prompts) == step["tokens"], "CE labels changed")
    report = dict(
        arm=arm,
        common_start=config["warm"],
        initial=config["initial"],
        order=config["order"],
        trajectory=end["steps"],
        **summary(rows),
    )
    write(folder / "audit.json", report)
    print(report, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("targets", nargs="+", choices=("data", "warm", *ARMS))
    for task in p.parse_args().targets:
        if task == "data":
            verify_data()
        else:
            audit_run(task)
