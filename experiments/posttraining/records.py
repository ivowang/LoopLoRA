"""Read local journals and evaluation receipts. Export only aggregate data."""

from collections import Counter
import gzip
import json
from statistics import mean

import numpy as np

from .common import digest, root, sha
from .analytics import aggregate, group_metrics

ARMS = ("seq-sft", "mixed-sft", "seq-rl", "mixed-rl")
DEV = ("math", "code", "if", "arc_challenge_dev")
PUBLIC = (
    "math500",
    "gsm8k",
    "aime2024",
    "aime2025",
    "humanevalplus",
    "mbppplus",
    "livecodebench_v6",
    "ifeval",
    "ifbench",
    "mmlu_pro",
    "arc_challenge_test",
)


def read(p):
    return json.loads(p.read_text())


def uncompress(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def panel_scores(folder):
    point, depth, mode, suite = folder.parts[-4:]
    summary = read(folder / "complete.json")
    generated = read(folder / "generated.json")
    cfg = generated["settings"]
    if (cfg["point"], cfg["depth"], cfg["mode"], cfg["suite"]) != (point, int(depth[1:]), mode, suite):
        raise ValueError(f"Wrong path for {folder}")
    draws, results = folder / "generations.json.gz", folder / "scores.json.gz"
    if (
        generated["sha256"] != summary["draw"]
        or summary["draw"] != sha(draws)
        or summary["scores"] != sha(results)
        or summary["inputs"] != digest(cfg)
    ):
        raise ValueError(f"Modified evidence {folder}")
    rows = uncompress(results)
    if len(rows) != summary["n"] or len(rows) != cfg["n"] * cfg["group"]:
        raise ValueError("Unexpected number of answers")
    if len({(r["uid"], r["sample"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate answers")
    tokens = uncompress(draws)
    for reply, row in zip(tokens, rows, strict=True):
        if (reply["uid"], reply["sample"], reply["end"], len(reply["ids"])) != (
            row["uid"],
            row["sample"],
            row["end"],
            row["n_tokens"],
        ) or row["score"] != (row["status"] == "pass"):
            raise ValueError(f"Misaligned generation in {folder}")
    scores = aggregate(rows)
    if (
        scores["success"] != summary["successes"]
        or sum(r["end"] == "length" for r in rows) != summary["truncated"]
        or generated["tokens"] != sum(z["n_tokens"] for z in rows)
    ):
        raise ValueError("Inconsistent totals")
    return rows, dict(
        point=point,
        depth=cfg["depth"],
        mode=mode,
        suite=suite,
        **scores,
        tokens=generated["tokens"],
        prompt_tokens=generated["prompt_tokens"],
        generate_s=generated["seconds"],
        judge_s=summary["seconds"],
        prompt_sha=cfg.get("prompt_sha256"),
        draw_sha=summary["draw"],
        score_sha=summary["scores"],
    )


def collect(base=None):
    base = base or root()
    panels = {}
    totals = []
    hashes = {}
    for p in sorted((base / "eval").glob("*/*/*/*/complete.json")):
        rows, result = panel_scores(p.parent)
        key = tuple(result[k] for k in ("point", "depth", "mode", "suite"))
        if key in panels:
            raise ValueError(f"Repeated readout {key}")
        suite = result["suite"]
        if result["prompt_sha"] != hashes.setdefault(suite, result["prompt_sha"]):
            raise ValueError("Unpaired prompts")
        totals.append(result)
        panels[key] = rows
    return panels, totals


def aligned(*series):
    ids = [r["uid"] for r in series[0]]
    if len(set(ids)) != len(ids) or any([r["uid"] for r in row] != ids for row in series):
        raise ValueError("Paired evaluation requires identical question order and no duplicates")
    return np.array([[r["score"] for r in row] for row in series], dtype=np.float64)


def stage_scores(panels, arm, depth, task):
    return aligned(
        *(panels[p, depth, "dev", task] for p in ("start", f"{arm}-064", f"{arm}-128", f"{arm}-192"))
    )


def replicate_order(rows):
    ids = [x for r in rows for x in r["prompts"]]
    if len(set(ids)) != len(ids) or [r["step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Duplicate or discontinuous trajectory")
    return digest([r["prompts"] for r in rows])


def ledger(arm):
    folder = root() / "runs" / arm
    rows = [read(f) for f in sorted((folder / "steps").glob("*.json"))]
    if (folder / "complete.json").exists():
        summary = read(folder / "complete.json")
        if digest(rows) != summary["steps"] or summary["signature"]["order"] != replicate_order(rows):
            raise ValueError(f"Changed completed run {arm}")
    return rows


def blocks(rows, length=16):
    out = []
    for start in range(0, len(rows), length):
        group = rows[start : start + length]
        if not group:
            continue
        metrics = {
            k: mean(r[k] for r in group)
            for k in (
                "step_s",
                "loss",
                "token_ce",
                "grad",
                "mixed",
                "reward",
                "all_wrong",
                "all_right",
                "malformed",
                "truncation",
                "behavior_mae",
                "clipped",
                "kl",
                "sampled_entropy",
                "generate_s",
                "judge_s",
                "learn_s",
                "forward_s",
                "backward_s",
                "optimizer_s",
                "reference_s",
                "empty",
            )
            if k in group[0]
        }
        counts = Counter()
        for row in group:
            counts.update(row["counts"])
        out.append(
            dict(
                first=group[0]["step"],
                last=group[-1]["step"],
                tokens=sum(r["tokens"] for r in group),
                **metrics,
                **dict(counts),
            )
        )
    return out


def status():
    for arm in ("warm", *ARMS):
        rows = ledger(arm)
        if not rows:
            continue
        block = blocks(rows[-16:])[0]
        print(
            arm,
            len(rows),
            "last",
            {
                k: round(block[k], 4)
                for k in (
                    "loss",
                    "grad",
                    "reward",
                    "mixed",
                    "truncation",
                    "kl",
                    "clipped",
                    "behavior_mae",
                    "step_s",
                )
                if k in block
            },
        )
    for f in sorted((root() / "eval").glob("*/*/*/*/complete.json")):
        data = read(f)
        metric = str(data["successes"]) + "/" + str(data["n"])
        if f.parts[-3] == "sample":
            z = group_metrics(uncompress(f.parent / "scores.json.gz"))
            metric += f" pass8 {z['pass8']:.1f} mixed {z['variable']:.1f}"
        print(*f.parts[-5:-1], metric, "length_cap", data["truncated"])


if __name__ == "__main__":
    status()
