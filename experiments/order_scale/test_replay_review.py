"""Only unchanged zero rewards can undergo an explicit execution-status review."""

from copy import deepcopy
import pytest

from experiments.posttraining.common import digest, write, sha
from .design import Run, path


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    run = Run(307, "rl", "MIX")
    before = [False, "execution_failed", False]
    after = [False, "wrong", False]
    changes = [dict(step=192, index=86, before=before, after=after)]
    seal = dict(steps="T", signature=dict(arm=run.key, verifier="V"))
    step = dict(step=192, rollout="R")
    write(path(run, 192), step)
    return run, seal, changes


def install(case):
    from .replay_review import inspect_difference, binding, replay_receipts

    run, seal, changes = case
    src = run.folder / "replay-variance" / f"192-{digest(changes)}.json"
    write(src, changes)
    item = inspect_difference(run, src)
    evidence = dict(
        **binding(run, seal, item, src),
        domain="code",
        repeats=[[False, "wrong", False]] * 8,
        wins=2,
        advantages_equal=True,
    )
    dest = run.folder / "status-review" / src.name
    write(dest, evidence)
    proof = {
        "status_reviews": replay_receipts(run, seal),
        "verified_advantage_groups": 2304,
    }
    assert proof["status_reviews"] == {src.name: sha(dest)}
    return src, dest, evidence, proof


def test_unreviewed_or_deleted_difference_blocks(case):
    from .replay_review import confirm_replay, replay_receipts

    run, seal, changes = case
    assert replay_receipts(run, seal) == {}
    confirm_replay(run, seal, {})
    src, dest, _, proof = install(case)
    confirm_replay(run, seal, proof)
    with pytest.raises(ValueError, match="replay"):
        confirm_replay(run, seal, {})
    dest.unlink()
    with pytest.raises(ValueError, match="replay"):
        replay_receipts(run, seal)
    src.unlink()
    with pytest.raises(ValueError, match="replay"):
        confirm_replay(run, seal, proof)


@pytest.mark.parametrize(
    "bad",
    [
        {"before": [True, "pass", False]},
        {"after": [True, "pass", False]},
        {"after": [0, "wrong", False]},
        {"before": [False, "execution_failed", True]},
        {"after": [False, "invalid_answer", False]},
        {"after": [False, "execution_failed", False]},
        {"step": 0},
        {"step": 191},
        {"index": -1},
        {"index": 96},
        {"index": True},
        {"extra": None},
    ],
)
def test_bad_difference_rejected_even_with_correct_filename_digest(case, bad):
    case[2][0].update(bad)
    with pytest.raises(ValueError, match="replay"):
        install(case)


@pytest.mark.parametrize(
    "bad",
    [
        dict(domain="math"),
        dict(repeats=[[False, "wrong", False]] * 7),
        dict(repeats=[[True, "pass", False]] * 8),
        dict(repeats=[[False, "invalid_answer", False]] * 8),
        dict(advantages_equal=False),
        dict(wins=8),
        dict(trajectory="different"),
        dict(rollout="changed"),
        dict(verifier="changed"),
        dict(arm="other"),
        dict(extra=1),
    ],
)
def test_status_review_must_be_complete_and_match_original(case, bad):
    from .replay_review import replay_receipts

    _, dest, evidence, _ = install(case)
    write(dest, {**evidence, **bad})
    with pytest.raises(ValueError, match="replay"):
        replay_receipts(case[0], case[1])


def test_unseen_disagreement_or_changed_receipt_cannot_reuse_approval(case):
    from .replay_review import confirm_replay, regrade_difference

    run, seal, changes = case
    src, dest, evidence, proof = install(case)
    old = sha(src)
    regrade_difference(run, changes, proof["status_reviews"])
    assert sha(src) == old
    modified = deepcopy(evidence)
    modified["repeats"][2][1] = "execution_failed"
    write(dest, modified)
    with pytest.raises(ValueError, match="replay"):
        confirm_replay(run, seal, proof)
    other = [dict(**{**changes[0], "index": 85})]
    with pytest.raises(ValueError, match="Regrading mismatch"):
        regrade_difference(run, other, proof["status_reviews"])
    assert len(list(src.parent.glob("*.json"))) == 2
    assert sha(src) == old


def test_no_sft_or_shared_prefix(case):
    from .replay_review import inspect_difference

    run, seal, changes = case
    src, *_ = install(case)
    with pytest.raises(ValueError, match="replay"):
        inspect_difference(Run(307, "sft", "MIX"), src)
    changes[0]["step"] = 30
    child = Run(307, "rl", "MIC")
    src = child.folder / "replay-variance" / f"030-{digest(changes)}.json"
    write(src, changes)
    with pytest.raises(ValueError, match="replay"):
        inspect_difference(child, src)


def test_repeat_checks_unchanged_program_and_group(case):
    from .replay_review import examine

    changes = case[2]
    q = dict(domain="code", uid="test")
    replies = [
        dict(
            uid="test",
            sample=i % 8,
            ids=[1],
            score=i % 8 in (0, 2),
            status="pass" if i % 8 in (0, 2) else "wrong",
            empty=False,
        )
        for i in range(96)
    ]
    replies[86]["status"] = "execution_failed"
    observed = []

    def grade(text, row):
        observed.append((text, row))
        return dict(score=False, status="wrong")

    out = examine(changes[0], q, replies, lambda ids: "text", grade)
    assert out["advantages_equal"] is True and out["wins"] == 2
    assert observed == [("text", q)] * 8 and replies[86]["status"] == "execution_failed"
    for bad in (
        dict(sample=5),
        dict(uid="x"),
        dict(empty=True),
        dict(status="wrong"),
        dict(score=True),
    ):
        changed = deepcopy(replies)
        changed[86].update(bad)
        with pytest.raises(ValueError, match="replay"):
            examine(changes[0], q, changed, lambda ids: "text", grade)
    with pytest.raises(ValueError, match="replay"):
        examine(changes[0], dict(q, domain="if"), replies, lambda ids: "text", grade)
    with pytest.raises(ValueError, match="replay"):
        examine(changes[0], q, replies, lambda ids: " ", grade)
    with pytest.raises(ValueError, match="replay"):
        examine(
            changes[0],
            q,
            replies,
            lambda ids: "text",
            lambda t, r: dict(score=True, status="pass"),
        )


def test_same_total_with_different_rank_order_is_not_same_signal():
    from .replay_review import equal_advantages

    a = [True] + [False] * 7
    assert equal_advantages(a, a)
    assert not equal_advantages(a, list(reversed(a)))
    with pytest.raises(ValueError, match="replay"):
        equal_advantages(a, [1] + [False] * 7)


def test_old_audit_or_missing_review_never_publishes(case, monkeypatch):
    from . import tracking
    from .replay_review import confirm_replay

    run, seal, _ = case
    src, dest, ev, proof = install(case)
    write(run.folder / "config.json", seal["signature"])
    write(run.folder / "complete.json", seal)
    old = {"status_reviews": proof["status_reviews"]}
    write(run.folder / "audit.json", old)
    monkeypatch.setattr(tracking, "publish", lambda *a: pytest.fail("published"))
    with pytest.raises(ValueError, match="replay"):
        tracking.send(run, False)
    src.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="replay"):
        confirm_replay(run, seal, proof)
    src.unlink()
    with pytest.raises(ValueError, match="replay"):
        confirm_replay(run, seal, proof)


def test_first_full_audit_rechecks_group_from_original_rollout(case):
    from .replay_review import match_group, confirm_prior

    run, seal, changes = case
    src, dest, evidence, proof = install(case)
    groups = [dict(domain="code", wins=2) for _ in range(12)]
    tags = [tuple(changes[0]["before"])] * 96
    receipts = proof["status_reviews"]
    confirm_prior(run, seal, {"trajectory": "T"})
    confirm_prior(run, seal, proof)
    match_group(run, 192, receipts, groups, tags)
    groups[10]["wins"] = 1
    with pytest.raises(ValueError, match="replay"):
        match_group(run, 192, receipts, groups, tags)
    groups[10].update(wins=2, domain="if")
    with pytest.raises(ValueError, match="replay"):
        match_group(run, 192, receipts, groups, tags)
    groups[10]["domain"] = "code"
    tags[86] = (False, "wrong", False)
    with pytest.raises(ValueError, match="replay"):
        match_group(run, 192, receipts, groups, tags)
    write(dest, {**evidence, "wins": 1})
    with pytest.raises(ValueError, match="replay"):
        confirm_prior(run, seal, proof)
