"""Tests for delivery budgets and outcome transitions."""

import numpy as np
import pytest
from . import answer_budget as ab


def row(length, status="pass", end="stop"):
    return dict(n_tokens=length, score=status == "pass", status=status, end=end)


def test_inclusive_budget_and_raw_status():
    assert [
        ab.code(row(v)) for v in (1, 128, 129, 256, 257, 512, 513, 768, 769, 1024)
    ] == list("ppqqrrsstt")
    assert ab.code(row(1024, "pass", "length")) == "T"
    assert ab.code(row(1024, "invalid_answer", "length")) == "I"
    for item in (
        row(0),
        row(1025),
        row(100, "pass", "length"),
        row(3, "unknown"),
        dict(row(5), score=False),
    ):
        with pytest.raises(ValueError):
            ab.code(item)


def test_both_right_early_and_wrong_at_cap():
    a = np.array([list("pTpirTw")])
    b = np.array([list("tpIepep")])
    x = ab.paired(a, b)
    assert x["final"][0].tolist() == [0, 0, 1, 0, 0, 1, -1]
    assert x["net_512"][0].tolist() == [1, -1, 1, 0, 0, 0, -1]
    assert x["both_512"][0].tolist() == [1, -1, 0, 0, 0, 0, 0]
    assert x["cap_win"].sum() == 1 and x["invalid_win"].sum() == 0
    assert x["execution_win"].sum() == 1
    assert x["wrong_loss"].sum() == 1
    assert x["short_minus_final"].sum() == -1
    assert x["both_1024"].sum() == 0
    # Capital T is a scored pass and never a capped *failure*.
    assert x["cap_loss"].sum() == 0


def test_exhaustive_additive_accounting():
    x = np.array(list("pqrstTiIeEwW"))
    a = np.repeat(x, len(x))[None]
    b = np.tile(x, len(x))[None]
    result = ab.paired(a, b)
    assert sum(result[k + "_win"].sum() for k in ab.CAUSES) == 36
    assert sum(result[k + "_loss"].sum() for k in ab.CAUSES) == 36
    for n in ab.LIMITS:
        assert np.array_equal(
            result[f"net_{n}"],
            result[f"win_{n}"] - result[f"loss_{n}"] + result[f"both_{n}"],
        )
        assert result[f"net_{n}"].sum() == 0
    with pytest.raises(ValueError):
        ab.paired(a, b[:, 1:])
    with pytest.raises(ValueError):
        ab.paired(a, np.full_like(a, "x"))


def test_joint_compression_and_flags():
    x = np.array(
        [
            list("ptpwwwwwwwwwwwwwww"),
            list("ptpwwwwwwwwwwwwwww"),
            list("pTpiiiiiiiiiiiiiii"),
        ]
    ).T
    counts = ab.encode("code", x)
    y = ab.decode(counts, "code", 3)
    assert ab.encode("code", y) == counts
    assert sorted(y[1].tolist()) == ["T", "t", "t"]
    assert ab.right(y).sum() == 9 and ab.limit(y).sum() == 1
    with pytest.raises(ValueError):
        ab.decode(counts[:-1], "code", 3)
    with pytest.raises(ValueError):
        ab.decode(counts, "math", 3)
    with pytest.raises(ValueError):
        ab.decode([dict(r, bits="Z" * 18) for r in counts], "code", 3)


def test_per_seed_and_paired_domain_means_distinguish_item_counts():
    z = np.array([[0, 1, 0], [1, 0, 1], [1, 1, 1]])
    result = ab.summary([z, -z, z], True)
    assert np.isclose(result["change"], 100 * 6 / 27)
    assert np.isclose(result["s211"], 100 / 9)
    assert result["low"] <= result["change"] <= result["high"]
    assert result["count"] == 6 and result["n"] == 27
    assert ab.summary([z, -z], False)["change"] == 0


def test_proofs_cross_verify_counts_digests_and_keys():
    z = {k: np.full((18, n), "p") for k, n in ab.SUITES.items()}
    proofs = [
        dict(
            key=key,
            suite=s,
            n=n,
            hit=n,
            input="a" * 64,
            graded="b" * 64,
            draw="c" * 64,
            replay="d" * 64,
        )
        for s, n in ab.SUITES.items()
        for key in ab.KEYS
    ]
    ab.validate_proofs(z, proofs)
    for change in (
        dict(hit=1),
        dict(input="f" * 64),
        dict(draw="bad"),
        dict(key="unknown"),
    ):
        with pytest.raises(ValueError):
            ab.validate_proofs(z, [dict(proofs[0], **change), *proofs[1:]])
    with pytest.raises(ValueError):
        ab.validate_proofs(z, proofs + [proofs[-1]])
    with pytest.raises(ValueError):
        ab.validate_proofs(z, proofs[1:])


def test_only_code_can_have_a_failed_execution():
    rows = [dict(suite="math", bits="E" * 18, n=96)]
    with pytest.raises(ValueError):
        ab.decode(rows, "math", 96)
