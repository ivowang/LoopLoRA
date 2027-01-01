import hashlib

import pytest

from .common import digest
from .proofs import confirm_replay, confirm_tracking
from .tracking import series


def test_receipt_matches_actual_steps():
    rows = [dict(step=1, counts={"math": 12}, loss=0.0)]
    config = dict(arm="seq-sft", steps=1)
    stream = series(rows)
    name = "ouro-posttraining-101-seq-sft"
    sig = digest([name, config, stream])
    rid = "looplora_" + hashlib.sha256(sig.encode()).hexdigest()[:20]
    proof = dict(
        name=name,
        project="loora",
        run_id=rid,
        signature=sig,
        steps=1,
        metrics=2,
        scalars=2,
        data=digest(stream),
        state="FINISHED",
    )
    confirm_tracking(proof, "seq-sft", config, rows)
    for key in proof:
        with pytest.raises(ValueError):
            confirm_tracking(dict(proof, **{key: "wrong"}), "seq-sft", config, rows)
    with pytest.raises(ValueError):
        confirm_tracking(proof, "seq-sft", config, [dict(rows[0], loss=1.0)])
    with pytest.raises(ValueError):
        confirm_tracking(proof, "seq-rl", config, rows)


def test_replay_bound_to_scores():
    cfg = dict(group=8, suite="math", mode="sample", point="start", depth=3, n=2)
    totals = dict(n=16, success=12)
    row = {k: cfg[k] for k in ("suite", "mode", "point", "depth")}
    row.update(questions=2, n=16, primary=12, replayed=12, changed_score=0, changed_any=0, signature="a")
    confirm_replay(row, cfg, totals, "a")
    for key in row:
        with pytest.raises(ValueError):
            confirm_replay(dict(row, **{key: "wrong"}), cfg, totals, "a")
    for field in ("changed_score", "changed_any"):
        with pytest.raises(ValueError):
            confirm_replay(dict(row, **{field: 1}), cfg, totals, "a")
    with pytest.raises(ValueError):
        confirm_replay(row, dict(cfg, n=5), totals, "a")
