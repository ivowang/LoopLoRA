"""CPU verification of committed suffixes. No policy or verifier is updated here."""

import argparse
from types import SimpleNamespace
import gzip
import json

import torch
from experiments.posttraining.audit import tokenizer, summary, confirm_batch, require
from experiments.posttraining.common import digest, subset, write, sha, verified_corpus
from experiments.posttraining.train import (
    read_state,
    fingerprint,
    GROUP,
    batches as flags_summary,
)
from experiments.posttraining.policy import RANK
from experiments.posttraining.records import read
from experiments.posttraining.scoring import score
from .design import Run, path, batches, prompt_order, DOMAINS, fork_at, timeline
from .train import require_sealed, read_journal, verify_rows, signature, check_state
from .replay_review import (
    confirm_prior,
    confirm_replay,
    equal_advantages,
    match_group,
    replay_receipts,
    regrade_difference,
)


def snapshot(state):
    require(
        set(state) == {"a", "b"}
        and all(
            x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values()
        ),
        "Invalid adapter",
    )
    return fingerprint(SimpleNamespace(**state))


def start_hash(seed):
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    s = 2048**-0.5
    a = torch.empty(24, 2, RANK, 2048).uniform_(-s, s, generator=gen)
    return snapshot({"a": a, "b": torch.zeros(24, 2, 2048, RANK)})


def verify_optimizer(file, cfg, rows):
    state = read_state(file)
    check_state(state, cfg, len(rows))
    require(
        state["ledger"] == digest(rows)
        and snapshot(state["adapter"]) == rows[-1]["adapter"],
        "Optimizer version",
    )
    opt = state["optimizer"]
    (h,) = opt["param_groups"]
    settings = cfg["settings"]
    require(
        h["lr"] == rows[-1]["lr"]
        and h["weight_decay"] == settings["wd"]
        and list(h["betas"]) == settings["betas"]
        and h["eps"] == settings["eps"]
        and h["params"] == [0, 1]
        and list(opt["state"]) == [0, 1],
        "AdamW settings changed",
    )
    require(
        all(
            x[k].dtype == torch.float32
            for k in ("exp_avg", "exp_avg_sq")
            for x in opt["state"].values()
        ),
        "Optimizer precision",
    )


def validate_sessions(rows, cfg, sessions, events):
    # The training journal is written before the context manager adds its final verification bit.
    d = (
        None
        if events is None
        else digest(
            [{k: v for k, v in ev.items() if k != "verified_at_exit"} for ev in events]
        )
    )
    last = None
    seen = set()
    for i, row in enumerate(rows, rows[0]["step"]):
        key = row["session"]
        s = sessions[key]
        if last != key:
            require(
                digest(s) == key
                and s["settings"] == digest(cfg)
                and s["start"] == i
                and key not in seen
                and s["device"] in ("0", "1", "2", "3"),
                "Wrong process",
            )
            seen.add(key)
            last = key
        require(
            row["step"] == i and row.get("choices") == s["choices"] == d,
            "Reduction history",
        )
    require(seen == set(sessions), "Unaccounted session")
    return len(seen)


def summarize_groups(prompts, replies, row):
    confirm_batch(row["prompts"], replies, row["tokens"], row["reward"])
    require(
        row["inputs"] == row["tokens"] + GROUP * sum(len(r["p"]) - 1 for r in prompts),
        "Prompt tokens",
    )
    flags = [x["score"] for x in replies]
    domains = {
        d: flags_summary(
            [f for i, f in enumerate(flags) if prompts[i // GROUP]["domain"] == d]
        )
        for d in {x["domain"] for x in prompts}
    }
    require(
        domains == row["domains"]
        and all(row[k] == v for k, v in flags_summary(flags).items()),
        "Grouped rewards",
    )
    for k, v in dict(
        empty=sum(x["empty"] for x in replies),
        malformed=sum(x["status"] == "invalid_answer" for x in replies),
        truncation=sum(x["end"] == "length" for x in replies),
    ).items():
        require(v / len(replies) == row[k], "Reply diagnostics")
    groups = []
    for i, x in enumerate(prompts):
        block = replies[i * GROUP : (i + 1) * GROUP]
        groups.append(
            dict(
                uid=x["uid"],
                domain=x["domain"],
                wins=sum(r["score"] for r in block),
                tokens=sum(len(r["ids"]) for r in block),
                limit=sum(r["end"] == "length" for r in block),
            )
        )
    return groups


def labels(replies):
    return [(x["score"], x["status"], x["empty"]) for x in replies]


def verify_parent(r):
    end = require_sealed(r)
    audit = read(r.folder / "audit.json")
    confirm_replay(r, end, audit)
    require(
        audit["trajectory"] == end["steps"]
        and audit["signature"] == digest(end["signature"]),
        "Upstream audit",
    )
    if r.rl:
        require(
            sha(r.folder / "groups.json") == audit["groups"]
            and audit["replayed"] == 96 * r.steps,
            "Missing parent replay",
        )
    return audit


def audit(r, receipt, corpus, tok):
    end = require_sealed(r)
    folder = r.folder
    reviews = replay_receipts(r, end)
    if (folder / "audit.json").exists():
        confirm_prior(r, end, read(folder / "audit.json"))
    verified_groups = 0
    repeated = 0
    cfg = end["signature"]
    schedule = batches(r, corpus)
    ids = prompt_order(schedule)
    rows = read_journal(r, r.steps)
    verify_rows(r, rows, ids)
    require(
        signature(r, receipt, ids, start_hash(r.seed)) == cfg,
        "Source, data or settings changed",
    )
    if r.parent:
        parent = verify_parent(r.parent)
        require(parent["initial"] == cfg["initial"], "Mismatch at fork")
        require(
            sha(path(r, r.shared, "branch"))
            == read(r.parent.folder / "complete.json")["branches"][str(r.shared)],
            "Modified shared state",
        )
        verify_optimizer(
            path(r, r.shared, "branch"),
            read(r.parent.folder / "config.json"),
            rows[: r.shared],
        )
    verify_optimizer(folder / "latest.pt", cfg, rows)
    for t in fork_at(r):
        name = path(r, t, "branch")
        require(end["branches"][str(t)] == sha(name), "Branch hash mismatch")
        verify_optimizer(name, cfg, rows[:t])
    for t in timeline(r):
        require(
            snapshot(read_state(path(r, t, "checkpoint"))) == rows[t - 1]["adapter"],
            "Adapter hash mismatch",
        )
    private = rows[r.shared :]
    events = read(folder / "engine.json")["events"] if r.rl else None
    sessions = {
        k: read(folder / "sessions" / (k + ".json"))
        for k in {x["session"] for x in private}
    }
    processes = validate_sessions(private, cfg, sessions, events)
    if r.rl:
        require(
            read(folder / "engine.json")["device"]
            == sessions[private[-1]["session"]]["device"],
            "Sampling device mismatch",
        )
    settings = cfg["settings"]
    groups = (
        read(r.parent.folder / "groups.json")[: r.shared * 12]
        if r.rl and r.parent
        else []
    )
    for step in private:
        t = step["step"]
        block = schedule[t - 1]
        require(
            step["lr"] == settings["lr"] * min(1, t / settings["warmup"]),
            "Learning rate changed",
        )
        counts = {d: sum(x["domain"] == d for x in block) for d in DOMAINS.values()}
        require(counts == step["counts"], "Domain counts")
        if not r.rl:
            require(
                sum(len(x["a"]) for x in block) == step["tokens"]
                and sum(len(x["a"]) + len(x["p"]) - 1 for x in block) == step["inputs"],
                "CE tokens",
            )
            continue
        data = path(r, t, "replies")
        require(sha(data) == step["rollout"], "Rollout changed")
        with gzip.open(data, "rt") as f:
            outs = json.load(f)
        current_groups = summarize_groups(block, outs, step)
        groups += current_groups
        original = labels(outs)
        match_group(r, t, reviews, current_groups, original)
        score(block, outs, tok, GROUP)
        again = labels(outs)
        if again != original:
            diff = [
                dict(step=t, index=i, before=x, after=y)
                for i, (x, y) in enumerate(zip(original, again, strict=True))
                if x != y
            ]
            regrade_difference(r, diff, reviews)
            repeated += len(diff)
        require(
            equal_advantages([x[0] for x in original], [y[0] for y in again]),
            "Ordered rewards or group advantages changed",
        )
        verified_groups += len(original) // GROUP
    totals = summary(rows)
    totals.pop(
        "seconds"
    )  # Prefix and suffix need not be in the same wall-clock interval.
    report = dict(
        arm=r.key,
        signature=digest(cfg),
        initial=cfg["initial"],
        order=cfg["order"],
        trajectory=end["steps"],
        sessions=processes,
        shared=r.shared,
        physical=summary(private),
        **totals,
    )
    if r.rl:
        require([g["uid"] for g in groups] == sum(ids, []), "Group order")
        require(verified_groups == len(private) * 12, "Incomplete advantage check")
        if reviews:
            report.update(
                status_reviews=reviews,
                verified_advantage_groups=verified_groups,
                repeated_status_differences=repeated,
            )
        confirm_replay(r, end, report)
        write(folder / "groups.json", groups)
        report.update(groups=sha(folder / "groups.json"), replayed=GROUP * len(groups))
    write(folder / "audit.json", report)
    print(
        "verified",
        r.key,
        len(rows),
        processes,
        "sessions",
        report.get("replayed", 0),
        "logical responses",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Run.parse)
    runs = p.parse_args().runs
    receipt = verified_corpus()
    corpus = subset("train")
    tok = tokenizer() if any(r.rl for r in runs) else None
    for r in runs:
        audit(r, receipt, corpus, tok)


if __name__ == "__main__":
    main()
