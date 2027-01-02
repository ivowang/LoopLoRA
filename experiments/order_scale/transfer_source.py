"""Export verified order-scale transfer observations, without prompts, item IDs or code."""

import argparse
import os
from pathlib import Path
import numpy as np

from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import digest, sha, verified_corpus, verifier_hash
from experiments.posttraining.records import read, panel_scores
from .design import Run
from .audit import verify_parent
from .evaluate import (
    OTHER,
    folder,
    home,
    model_settings,
    panels,
    verified_draw,
    version,
)
from .transfer import ART, EXTERNAL, SIZES, endpoint_keys, packed, verify
from .panels import emit


def extract_values(name, rows, scored):
    require(
        name in OTHER and [r["uid"] for r in rows] == [r["uid"] for r in scored],
        "Unmatched external questions",
    )
    values = [r["score"] for r in scored]
    require(set(values) <= {0, 1}, "Invalid score")
    if name == ART:
        for r, q in zip(rows, scored, strict=True):
            require(
                q["end"] == "choice"
                and 0 <= q["choice"] < len(r["allow"])
                and q["score"] == (q["choice"] == r["truth"]["answer"]),
                "Unexpected external answer",
            )
        aux = [r["choice"] == 0 for r in scored]
    else:
        aux = [r["end"] == "length" for r in scored]
    return values, aux


def receipt_check(p, name, w, cfg, settings, proof, checksum, hits):
    require(
        proof == dict(n=SIZES[name], success=hits, hash=checksum),
        "Incomplete external replay",
    )
    require(
        settings == dict(cfg, weights=w, point=p)
        and cfg["suite"] == name
        and cfg["mode"] == "external"
        and cfg["depth"] == 4
        and cfg["group"] == 1
        and cfg["temperature"] == 0
        and cfg["length"] == (1 if name == ART else 1024),
        "Incorrect evaluation settings",
    )
    return True


def export(dest, check):
    verified_corpus()
    require(list(SIZES.items()) == list(OTHER.items()), "Transfer suite drift")
    keys = endpoint_keys()
    for p in keys[1:]:
        verify_parent(Run.parse(p.split("@")[0]))
    data = panels(tokenizer(), False, True)
    states, scores = [], []
    obs = {n: [] for n in SIZES}
    for i, p in enumerate(keys):
        proof = verified_draw(p, True)
        w = model_settings(p)
        approved = read(home(p, True) / "checked.json")
        require(
            approved["draw"] == digest(proof)
            and approved["version"] == version()
            and set(approved["panels"]) == set(SIZES)
            and approved["verifier"] == verifier_hash(),
            "Invalid replay receipt",
        )
        states.append(
            dict(
                index=i,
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
        for n, (rows, cfg) in data.items():
            d = folder(p, n)
            records, summary = panel_scores(d)
            meta = read(d / "generated.json")
            receipt_check(
                p,
                n,
                w,
                cfg,
                meta["settings"],
                approved["panels"][n],
                sha(d / "complete.json"),
                summary["success"],
            )
            y, a = extract_values(n, rows, records)
            obs[n].append((y, a))
            scores.append(
                dict(
                    key=p,
                    suite=n,
                    n=len(y),
                    hit=sum(y),
                    aux=sum(a),
                    tokens=meta["tokens"],
                    input_tokens=meta["prompt_tokens"],
                    seconds=round(meta["seconds"], 4),
                    judge_s=round(summary["judge_s"], 4),
                    invalid=sum(r["status"] == "invalid_answer" for r in records),
                    empty=sum(r["empty"] for r in records),
                    prompts=cfg["prompt_sha256"],
                    draw=meta["sha256"],
                    graded=sha(d / "scores.json.gz"),
                )
            )
        print("read", i + 1, len(keys), p, flush=True)
    rows = []
    for n, v in obs.items():
        m = np.asarray(v, dtype=np.int16)
        rows.extend(packed(n, m[:, 0], m[:, 1]))
    emit(dest, "states", states, check)
    emit(dest, "scores", scores, check)
    emit(dest, "anonymous-items", rows, check)
    verify(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=EXTERNAL)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU only")
    export(args.output, args.check)
