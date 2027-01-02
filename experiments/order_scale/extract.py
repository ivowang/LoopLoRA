"""Release verified paired outcomes only. No item keys, question text or model responses."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import digest, sha, verified_corpus, verifier_hash
from experiments.posttraining.mmlu_check import source
from experiments.posttraining.records import read, panel_scores
from .evaluate import verified_draw, model_settings, home, folder, version, panels, mode
from .panels import (
    registry,
    PUBLIC,
    QuestionPanel,
    ARC,
    MMLU,
    INTERNAL,
    SIZES,
    SUITES,
    encode,
    emit,
    recover,
    SEEDS,
    OBJECTIVES,
)


def scored(records, name, ids, gold):
    if [r["uid"] for r in records] != ids:
        raise ValueError("Unmatched question order")
    y = [r["score"] for r in records]
    if name in (MMLU, ARC):
        a = [r["choice"] == 0 for r in records]
        require(
            y == [r["choice"] == g for r, g in zip(records, gold, strict=True)],
            "Choice scoring",
        )
    else:
        a = [r["end"] == "length" for r in records]
    return y, a


def proof_check(p, name, w, check, checksum, meta, hits):
    wanted = dict(
        weights=w,
        point=p,
        suite=name,
        depth=4,
        mode=mode(name),
        group=1,
        temperature=0.0,
        length=1024 if name in INTERNAL else 1,
    )
    require(check == dict(n=SIZES[name], success=hits, hash=checksum), "Missing replay")
    require(
        all(meta["settings"][k] == v for k, v in wanted.items()), "Incorrect settings"
    )
    return True


def verify_reorders(raw, pairs=158, with_a=27):
    groups = [(r["question"].strip(), tuple(sorted(r["options"]))) for r in raw]
    cells = defaultdict(list)
    for k, v in zip(groups, raw, strict=True):
        cells[k].append(v)
    count = first = 0
    for group in cells.values():
        if len(group) == 1:
            continue
        require(len(group) == 2, "Unexpected family multiplicity")
        a, b = group
        u, v = a["answer_index"], b["answer_index"]
        require(
            a["options"] != b["options"]
            and u != v
            and a["options"][u] == b["options"][v],
            "Gold text or reorder changed",
        )
        count += 1
        first += int(0 in (u, v))
    require((count, first) == (pairs, with_a), "Different repeated-question panel")
    return groups


def descriptors(data):
    raw = source()
    out = {}
    for name, (rows, _) in data.items():
        ids = [r["uid"] for r in rows]
        groups = ids
        categories = ["all"] * len(rows)
        if name == MMLU:
            require(
                ids == ["mmlu_pro/" + str(r["question_id"]) for r in raw],
                "Wrong MMLU-Pro reference",
            )
            groups = verify_reorders(raw)
            categories = [r["category"] for r in raw]
        if name == "if":
            categories = [f"rules-{len(r['truth']['instruction_id'])}" for r in rows]
        if name in (ARC, MMLU):
            gold = [r["truth"]["answer"] for r in rows]
        else:
            gold = None
        out[name] = ids, groups, categories, gold
    return out


def export(keys, dest, check):
    from .audit import verify_parent
    from .design import Run

    verified_corpus()
    for key in sorted({k.split("@")[0] for k in keys if k != "start"}):
        verify_parent(Run.parse(key))
    data = panels(tokenizer(), True)
    meta = descriptors(data)
    states = []
    scores = []
    observations = {n: [] for n in SUITES}
    for index, p in enumerate(keys):
        proof = verified_draw(p)
        w = model_settings(p)
        approved = read(home(p) / "checked.json")
        require(
            approved["draw"] == digest(proof)
            and approved["version"] == version()
            and set(approved["panels"]) == set(SUITES)
            and approved["verifier"] == verifier_hash(),
            "Unverified result",
        )
        states.append(
            dict(
                index=index,
                key=p,
                warm=w["warm"],
                adapter=w["adapter"] or "",
                qkv=w["qkv"],
                session=proof["session"],
                evaluator=approved["version"],
                replay=digest(approved),
                verifier=approved["verifier"],
            )
        )
        for n in SUITES:
            d = folder(p, n)
            records, summary = panel_scores(d)
            spec = read(d / "generated.json")
            proof_check(
                p,
                n,
                w,
                approved["panels"][n],
                sha(d / "complete.json"),
                spec,
                summary["success"],
            )
            require(
                spec["settings"] == dict(data[n][1], weights=w, point=p),
                "Different prompt/layout",
            )
            ids, _, _, gold = meta[n]
            y, a = scored(records, n, ids, gold)
            observations[n].append((y, a))
            scores.append(
                dict(
                    key=p,
                    suite=n,
                    n=len(y),
                    hit=sum(y),
                    aux=sum(a),
                    tokens=spec["tokens"],
                    input_tokens=spec["prompt_tokens"],
                    seconds=round(spec["seconds"], 4),
                    invalid=sum(x["status"] == "invalid_answer" for x in records),
                    empty=sum(x["empty"] for x in records),
                    constraints=round(
                        100 * np.mean([x["fraction"] for x in records]), 6
                    )
                    if n == "if"
                    else "",
                    prompts=spec["settings"]["prompt_sha256"],
                    draw=spec["sha256"],
                    graded=sha(d / "scores.json.gz"),
                )
            )
        print("read", index + 1, len(keys), p, flush=True)
    anonymous = []
    for name in SUITES:
        _, groups, categories, gold = meta[name]
        first = (
            (np.asarray(gold) == 0).astype(int)
            if gold is not None
            else np.full(len(groups), -1)
        )
        items = np.asarray(observations[name], dtype=np.int16)
        anonymous += encode(
            QuestionPanel(name, categories, groups, items[:, 0], items[:, 1], first)
        )
    emit(dest, "states", states, check)
    emit(dest, "scores", scores, check)
    emit(dest, "anonymous-items", anonymous, check)
    recover(dest, keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    p.add_argument("--targets", nargs="+", default=list(OBJECTIVES), choices=OBJECTIVES)
    p.add_argument("--output", type=Path, default=PUBLIC)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.output.resolve() == PUBLIC.resolve() and (
        args.seeds != list(SEEDS) or args.targets != list(OBJECTIVES)
    ):
        raise ValueError("Specify a different output path for incomplete panels")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Extract on CPU")
    export(registry(args.seeds, args.targets), args.output, args.check)
