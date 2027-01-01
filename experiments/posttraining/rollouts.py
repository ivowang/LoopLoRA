"""Recount online GRPO rewards by prompt and align domain exposures across schedules.

Private question keys are used to enforce order. Only group totals are exported.
"""

from collections import Counter

from .common import root, sha, subset, digest
from .records import DEV, ledger, read, uncompress


def schedule_check(trajectories, domain):
    prior = {}
    for steps in trajectories:
        ids = [uid for s in steps for uid in s["prompts"]]
        if Counter(ids) != Counter(domain.keys()):
            raise ValueError("Training question multiset changed")
        for task in set(domain.values()):
            seq = [i for i in ids if domain[i] == task]
            if prior.setdefault(task, seq) != seq:
                raise ValueError("Within-domain order changed")
    return {k: digest(v) for k, v in prior.items()}


def condense(uid, domain, step, items):
    if [(x["uid"], x["sample"]) for x in items] != [(uid, j) for j in range(8)]:
        raise ValueError("Incorrect rollout order")
    if any(r["score"] != (r["status"] == "pass") for r in items):
        raise ValueError("Invalid outcome label")
    k = sum(x["score"] for x in items)
    capped = sum(x["score"] and x["end"] == "length" for x in items)
    return dict(
        uid=uid,
        domain=domain,
        step=step,
        correct=k,
        capped_pass=capped,
        variable=0 < k < 8,
        variable_if_reject_cap=0 < k - capped < 8,
        all_zero=k == 0,
        all_one=k == 8,
        truncated=sum(x["end"] == "length" for x in items),
        malformed=sum(x["status"] == "invalid_answer" for x in items),
        empty=sum(x["empty"] for x in items),
        tokens=sum(len(x["ids"]) for x in items),
    )


def stats(groups):
    if not groups or len({x["uid"] for x in groups}) != len(groups):
        raise ValueError("Need nonempty disjoint groups")
    n = len(groups)
    out = dict(prompts=n, replies=8 * n, first_step=groups[0]["step"], last_step=groups[-1]["step"])
    for k in (
        "tokens",
        "correct",
        "truncated",
        "capped_pass",
        "malformed",
        "empty",
        "variable",
        "all_zero",
        "all_one",
        "variable_if_reject_cap",
    ):
        out[k] = sum(g[k] for g in groups)
    out.update(
        mean_reward=out["correct"] / (8 * n),
        mean_reward_if_reject_cap=(out["correct"] - out["capped_pass"]) / (8 * n),
        lost_variable=sum(g["variable"] and not g["variable_if_reject_cap"] for g in groups),
        became_variable=sum(not g["variable"] and g["variable_if_reject_cap"] for g in groups),
    )
    return out


def compare(seq, mix):
    if [(x["uid"], x["domain"]) for x in seq] != [(x["uid"], x["domain"]) for x in mix]:
        raise ValueError("Require same domain IDs in the same order")
    a, b = stats(seq), stats(mix)
    pairs = list(zip(seq, mix, strict=True))
    return dict(
        prompts=len(seq),
        seq_first=a["first_step"],
        seq_last=a["last_step"],
        mixed_first=b["first_step"],
        mixed_last=b["last_step"],
        mean_reward_diff=a["mean_reward"] - b["mean_reward"],
        better_seq=sum(x["correct"] > y["correct"] for x, y in pairs),
        better_mixed=sum(x["correct"] < y["correct"] for x, y in pairs),
        seq_only_variable=sum(x["variable"] and not y["variable"] for x, y in pairs),
        mixed_only_variable=sum(y["variable"] and not x["variable"] for x, y in pairs),
        both_variable=sum(x["variable"] and y["variable"] for x, y in pairs),
        neither_variable=sum(not x["variable"] and not y["variable"] for x, y in pairs),
    )


def reconstruct(row, outs, domain):
    if len(outs) != len(row["prompts"]) * 8:
        raise ValueError("Truncated set of samples")
    groups = [
        condense(u, domain[u], row["step"], outs[8 * i : 8 * (i + 1)])
        for i, u in enumerate(row["prompts"])
    ]
    if set(g["domain"] for g in groups) != set(row["domains"]):
        raise ValueError("Incorrect domains")

    def check(view, source):
        s = stats(view)
        observed = dict(
            reward=s["mean_reward"],
            mixed=s["variable"] / s["prompts"],
            all_right=s["all_one"] / s["prompts"],
            all_wrong=s["all_zero"] / s["prompts"],
        )
        if any(source[k] != v for k, v in observed.items()):
            raise ValueError("Group counters do not match trajectory")
        return s

    s = check(groups, row)
    if s["tokens"] != row["tokens"] or any(
        row[k] != s[metric] / len(outs)
        for k, metric in (("truncation", "truncated"), ("malformed", "malformed"), ("empty", "empty"))
    ):
        raise ValueError("Completion counters do not match trajectory")
    for key, record in row["domains"].items():
        view = [g for g in groups if g["domain"] == key]
        check(view, record)
        if "counts" in row and row["counts"][key] != len(view):
            raise ValueError("Group counts do not match schedule")
    return groups


def replay_steps(arm, steps, domain):
    outputs = {k: [] for k in DEV[:3]}
    for row in steps:
        path = root() / "runs" / arm / "replies" / f"{row['step']:03d}.json.gz"
        if sha(path) != row["rollout"]:
            raise ValueError("Changed rollout")
        for g in reconstruct(row, uncompress(path), domain):
            outputs[g["domain"]].append(g)
    return outputs


def exposure_ranges():
    """Thirds match mixed 64-step boundaries, quarters match whole batches in both schedules."""
    return [
        ("all", 0, 768),
        *[(f"q{i + 1}", 192 * i, 192 * (i + 1)) for i in range(4)],
        *[(f"t{i + 1}", 256 * i, 256 * (i + 1)) for i in range(3)],
    ]


def summarize(audits):
    train = subset("train")
    domain = {x["uid"]: x["domain"] for x in train}
    if len(domain) != 2304:
        raise ValueError("Expected 2304 unique training questions")
    all_runs = {}
    for record in audits:
        arm = record["arm"]
        if arm == "warm":
            continue
        steps = ledger(arm)
        if read(root() / "runs" / arm / "audit.json") != record or digest(steps) != record["trajectory"]:
            raise ValueError("Unverified steps")
        all_runs[arm] = steps
    keys = schedule_check(all_runs.values(), domain)
    receipts = [
        dict(
            domain=k,
            prompts=sum(v == k for v in domain.values()),
            matched_arms=len(all_runs),
            order_sha256=keys[k],
        )
        for k in sorted(keys)
    ]
    totals, paired = [], []
    series = {a: replay_steps(a, v, domain) for a, v in all_runs.items() if a.endswith("-rl")}
    ranges = exposure_ranges()
    for k in DEV[:3]:
        for label, start, end in ranges:
            data = {arm: tasks[k][start:end] for arm, tasks in series.items()}
            for arm, groups in data.items():
                if len(groups) != end - start:
                    raise ValueError("Incomplete domain window")
                totals.append(dict(arm=arm, domain=k, window=label, **stats(groups)))
            if len(data) == 2:
                paired.append(dict(domain=k, window=label, **compare(data["seq-rl"], data["mixed-rl"])))
    return receipts, totals, paired
