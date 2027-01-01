"""Check local publication evidence without GPU libraries or service credentials."""

import hashlib
from pathlib import Path

from .common import digest, root, sha
from .records import read
from .tracking import series


def confirm_tracking(proof, arm, config, rows):
    stream = series(rows)
    name = f"ouro-posttraining-101-{arm}"
    signature = digest([name, config, stream])
    rid = "looplora_" + hashlib.sha256(signature.encode()).hexdigest()[:20]
    expected = dict(
        name=name,
        project="loora",
        run_id=rid,
        signature=signature,
        steps=len(rows),
        metrics=len({k for r in stream.values() for k in r}),
        scalars=sum(map(len, stream.values())),
        data=digest(stream),
        state="FINISHED",
    )
    if config["arm"] != arm or config["steps"] != len(rows) or proof != expected:
        raise ValueError(f"Mismatched SwanLab evidence for {arm}")


def version_hash():
    package = Path(__file__).parent
    return digest(
        [
            sha(package / name)
            for name in ("regrade.py", "evaluate.py", "external.py", "decode.py", "proofs.py")
        ]
    )


def confirm_replay(record, cfg, totals, signature):
    expected = {k: cfg[k] for k in ("point", "depth", "mode", "suite")}
    expected.update(
        questions=cfg["n"],
        n=totals["n"],
        primary=totals["success"],
        replayed=totals["success"],
        changed_score=0,
        changed_any=0,
        signature=signature,
    )
    if cfg["n"] * cfg["group"] != totals["n"] or record != expected:
        raise ValueError(
            "Different replay metadata or outcomes. Inspect original and replay side by side."
        )


def replay_proofs(totals):
    version = version_hash()
    records = []
    for row in totals:
        path = Path(row["point"]) / ("d" + str(row["depth"])) / row["mode"]
        cfg = read(root() / "eval" / path / row["suite"] / "generated.json")["settings"]
        signature = digest([version, cfg, row["draw_sha"], row["score_sha"]])
        proof = read(root() / "regrade" / path / (row["suite"] + ".json"))
        confirm_replay(proof, cfg, row, signature)
        records.append(proof)
    return records
