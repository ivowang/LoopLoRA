import pytest
import numpy as np
from .analytics import paired, decompose, group_metrics, transfer, stage, aggregate


def test_paired():
    a = np.array([1, 0, 1, 0], float)
    b = 1 - a
    q = paired(a, b)
    assert q["diff"] == 0 and q["win"] == 2 and q["loss"] == 2 and q["tie"] == 0
    assert paired(a, a)["low"] == paired(a, a)["high"] == 0.0
    with pytest.raises(ValueError):
        paired(a, b[:2])


def test_stages():
    assert [stage(k) for k in ("math", "code", "if")] == [1, 2, 3]
    seq = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    mix = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    result = decompose(seq, mix, 1)
    assert result["pre_diff"] == 0
    assert result["gain_diff"] == 100
    assert result["remaining_diff"] == -150
    assert result["final_diff"] == -50
    assert transfer(seq, 1)["forgotten"] == 1
    assert transfer(seq, 3)["forgotten"] == 0


def test_sampling():
    rows = [
        dict(
            score=int(i % 8 == 1 if i < 8 else i >= 16),
            sample=i % 8,
            uid=str(i // 8),
            end="stop",
            empty=False,
            status="wrong",
            n_tokens=4,
        )
        for i in range(24)
    ]
    data = group_metrics(rows)
    assert data["groups"] == 3 and data["pass1"] == 37.5
    assert data["pass8"] == pytest.approx(2 / 3 * 100)
    assert data["variable"] == pytest.approx(1 / 3 * 100)
    assert data["all_zero"] == pytest.approx(1 / 3 * 100)
    with pytest.raises(ValueError):
        group_metrics(rows[:-1])


def test_metrics():
    rows = [
        dict(score=True, end="stop", empty=False, status="pass", n_tokens=5),
        dict(score=False, end="length", empty=False, status="wrong", n_tokens=12),
    ]
    result = aggregate(rows)
    assert result["n"] == 2 and result["success"] == 1 and result["score"] == 50.0
    assert result["length"] == 8.5 and result["truncated"] == 50.0
    assert result["without_truncated_passes"] == 50 and result["truncated_passes"] == 0
    rows[1].update(score=True, status="pass")
    trunc = aggregate(rows)
    assert (
        trunc["score"] == 100
        and trunc["without_truncated_passes"] == 50
        and trunc["truncated_passes"] == 1
    )


def test_product_terms():
    from .analytics import product_terms

    r = product_terms(620, 172, 689, 211, 768)
    assert abs(r["frequency"] + r["conditional"] - 100 * 39 / 768) < 1.0e-9
    assert r["frequency"] > 0 and r["conditional"] > 0
    with pytest.raises(ValueError):
        product_terms(0, 3, 50, 2, 100)
