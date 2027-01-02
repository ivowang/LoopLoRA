"""Bind anonymous completion bins to replayed evaluator records and training states."""

import os
import argparse
import numpy as np

from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import digest, sha, verified_corpus, verifier_hash
from experiments.posttraining.records import read, panel_scores
from . import answer_budget as ab, evaluate as ev, transfer_source as tr, extract
from .audit import verify_parent
from .design import Run
from .panels import INTERNAL, SUITES, emit


def join(name, rows, keys):
    if (
        len(rows) != ab.SUITES[name]
        or [r["uid"] for r in rows] != keys
        or len(set(keys)) != len(keys)
        or any(r["sample"] != 0 for r in rows)
    ):
        raise ValueError("Question or endpoint mismatch")
    if name not in ("code", "humanevalplus", "mbppplus", "livecodebench_v6") and any(
        r["status"] == "execution_failed" for r in rows
    ):
        raise ValueError("Wrong judge")
    return [ab.code(r) for r in rows]


def export(check):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    verified_corpus()
    tok = tokenizer()
    proof_rows = []
    values = {n: [] for n in ab.SUITES}
    for p in ab.KEYS:
        verify_parent(Run.parse(p.split("@")[0]))
    for extra in (False, True):
        data = ev.panels(tok, False, extra)
        suites = set(ev.OTHER if extra else SUITES)
        require(set(data) == suites, "Missing split")
        for p in ab.KEYS:
            receipt = ev.verified_draw(p, extra)
            w = ev.model_settings(p)
            verified = read(ev.home(p, extra) / "checked.json")
            require(
                verified["draw"] == digest(receipt)
                and verified["version"] == ev.version()
                and set(verified["panels"]) == suites
                and verified["verifier"] == verifier_hash(),
                "Replay evidence missing or stale",
            )
            for name, (raw, cfg) in data.items():
                if name not in ab.SUITES:
                    continue
                d = ev.folder(p, name)
                records, summary = panel_scores(d)
                meta = read(d / "generated.json")
                settings = meta["settings"]
                require(
                    settings == dict(cfg, weights=w, point=p),
                    "Wrong policy, prompts or settings",
                )
                rec = verified["panels"][name]
                checksum = sha(d / "complete.json")
                hits = summary["success"]
                if name in INTERNAL:
                    extract.proof_check(p, name, w, rec, checksum, meta, hits)
                else:
                    tr.receipt_check(p, name, w, cfg, settings, rec, checksum, hits)
                flags = join(name, records, [r["uid"] for r in raw])
                require(
                    int(ab.right(np.asarray(flags)).sum()) == hits,
                    "Pass partition failure",
                )
                proof_rows.append(
                    dict(
                        suite=name,
                        key=p,
                        n=len(flags),
                        hit=hits,
                        input=cfg["prompt_sha256"],
                        draw=meta["sha256"],
                        graded=sha(d / "scores.json.gz"),
                        replay=digest(verified),
                    )
                )
                values[name].append(flags)
            print("verified", p, "external" if extra else "internal", flush=True)
    rows = [
        r for name, data in values.items() for r in ab.encode(name, np.asarray(data))
    ]
    emit(ab.FOLDER, "patterns", rows, check)
    emit(ab.FOLDER, "proofs", proof_rows, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    export(parser.parse_args().check)
