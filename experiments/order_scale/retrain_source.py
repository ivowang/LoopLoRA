"""Check the frozen main and duplicate roots independently before aligning item trajectories."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from experiments.posttraining.records import read, panel_scores, uncompress
from experiments.posttraining.common import digest, sha
from experiments.posttraining.audit import require, tokenizer
from .design import out, Run, path
from .audit import validate_sessions
from .replay_review import confirm_replay
from .evaluate import training_proof, panels, folder
from .extract import export, scored, descriptors
from .panels import emit, encode, QuestionPanel, read_csv, SUITES
from .retrain import COPY, FOLDER, points, run


@contextmanager
def namespace(root):
    before = os.environ["OS_ROOT"]
    training_proof.cache_clear()
    os.environ["OS_ROOT"] = str(root)
    try:
        yield
    finally:
        os.environ["OS_ROOT"] = before
        training_proof.cache_clear()


def compare_steps(one, two):
    require(len(one) == len(two) == 192, "Incomplete duplicate")
    require(
        not ({r["session"] for r in one} & {r["session"] for r in two}),
        "Same training process",
    )
    first = 0
    for t, (x, y) in enumerate(zip(one, two, strict=True), 1):
        require(
            x["step"] == y["step"] == t
            and x["prompts"] == y["prompts"]
            and len(x["prompts"]) == 12
            and x["lr"] == y["lr"],
            "Unmatched training",
        )
        if not first and x["adapter"] != y["adapter"]:
            first = t
    return dict(
        matched_steps=len(one),
        matched_prompts=sum(len(r["prompts"]) for r in one),
        first_loss_equal=int(one[0]["loss"] == two[0]["loss"]),
        first_loss_primary=one[0]["loss"],
        first_loss_repeat=two[0]["loss"],
        first_grad_primary=one[0]["grad"],
        first_grad_repeat=two[0]["grad"],
        first_weight_difference=first,
        primary_tokens=sum(x["tokens"] for x in one),
        repeat_tokens=sum(x["tokens"] for x in two),
    )


def response_cmp(x, y):
    require(len(x) == len(y) == 96, "Missing draws")
    d = dict(tokens=0, stop=0, reward=0, logp=0, any=0)
    for r, s in zip(x, y, strict=True):
        require(
            (r["uid"], r["sample"]) == (s["uid"], s["sample"]),
            "Misaligned online responses",
        )
        diff = False
        for k, a in (
            ("tokens", "ids"),
            ("stop", "end"),
            ("reward", "score"),
            ("logp", "old"),
        ):
            changed = r[a] != s[a]
            d[k] += int(changed)
            diff = diff or changed
        d["any"] += int(diff)
    return d


def training_state(root, r):
    with namespace(root):
        p = r.folder
        rows = [read(path(r, t)) for t in range(1, 193)]
        report = read(p / "audit.json")
        seal = read(p / "complete.json")
        confirm_replay(r, seal, report)
        cfg = read(p / "config.json")
        require(
            report["trajectory"] == seal["steps"] == digest(rows)
            and report["signature"] == digest(cfg)
            and seal["signature"] == cfg,
            "Bad audit",
        )
        sessions = {
            k: read(p / "sessions" / (k + ".json"))
            for k in {x["session"] for x in rows}
        }
        events = read(p / "engine.json")["events"] if r.rl else None
        require(
            validate_sessions(rows, cfg, sessions, events) == report["sessions"],
            "Session mismatch",
        )
        devices = {s["device"] for s in sessions.values()}
        if r.rl:
            require(
                devices == {read(p / "engine.json")["device"]}, "Different rollout GPU"
            )
        require(len(devices) == 1, "Changed physical training device")
        return dict(
            rows=rows,
            cfg=cfg,
            device=devices.pop(),
            sha=sha(path(r, 192, "checkpoint")),
            replies=[path(r, t, "replies") for t in range(1, 193)] if r.rl else [],
        )


def rollout(paths, records, i):
    p = paths[i]
    require(sha(p) == records[i]["rollout"], "Reply changed")
    return uncompress(p)


def paired_trajectory(roots, key):
    r = Run.parse(key.split("@")[0])
    x, y = (training_state(root, r) for root in roots)
    require(
        x["cfg"] == y["cfg"] and x["device"] == y["device"] == ("0" if r.rl else "3"),
        "Changed training environment",
    )
    stats = compare_steps(x["rows"], y["rows"])
    meta = dict(
        key=key,
        config=digest(x["cfg"]),
        device=x["device"],
        primary_sha=x["sha"],
        repeat_sha=y["sha"],
        **stats,
    )
    if not r.rl:
        require(
            stats["primary_tokens"] == stats["repeat_tokens"], "Unmatched supervision"
        )
        return meta, []
    swaps = []
    for i in range(192):
        record = response_cmp(*(rollout(v["replies"], v["rows"], i) for v in (x, y)))
        swaps.append(dict(key=key, step=i + 1, **record))
    meta.update(responses=192 * 96)
    for field in ("tokens", "stop", "reward", "logp", "any"):
        meta["first_diff_" + field] = next((q["step"] for q in swaps if q[field]), 0)
        meta["changed_" + field] = sum(q[field] for q in swaps)
    return meta, swaps


def build(target, check):
    base = out()
    roots = (base, base / "technical-repeat")
    require(
        base.name != "technical-repeat" and roots[1].is_dir(), "Run at primary root"
    )
    states, scores, hist, configs, swaps = [], [], [], [], []
    y = {k: [] for k in SUITES}
    m = descriptors(panels(tokenizer(), True))
    for root, name in zip(roots, COPY, strict=True):
        with namespace(root), TemporaryDirectory(dir=base / "audits") as temp:
            export(points(), Path(temp), False)
            for state in read_csv(temp, "states"):
                states.append(
                    dict(state, key=name + "/" + state["key"], index=len(states))
                )
            for row in read_csv(temp, "scores"):
                p, k = row["key"], row["suite"]
                d = folder(p, k)
                data, _ = panel_scores(d)
                require(sha(d / "scores.json.gz") == row["graded"], "Changed grades")
                ids, _, _, gold = m[k]
                y[k].append(scored(data, k, ids, gold))
                scores.append(dict(row, key=name + "/" + p))
    for k in SUITES:
        _, groups, tags, gold = m[k]
        first = (
            (np.asarray(gold) == 0).astype(int)
            if gold is not None
            else np.full(len(tags), -1)
        )
        z = np.asarray(y[k], dtype=np.int16)
        hist.extend(encode(QuestionPanel(k, tags, groups, z[:, 0], z[:, 1], first)))
    for p in points():
        row, changes = paired_trajectory(roots, p)
        configs.append(row)
        swaps += changes
    for name, rows in (
        ("states", states),
        ("scores", scores),
        ("anonymous-items", hist),
        ("training", configs),
        ("rollouts", swaps),
    ):
        emit(target, name, rows, check)
    run(target, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    build(args.folder, args.check)
