import pytest
from .evaluate import OTHER
from .transfer import SIZES, ART
from .transfer_source import extract_values, receipt_check


def test_source_matches_registration():
    assert SIZES == OTHER
    rows = [dict(uid=str(j), truth=dict(answer=j % 2), allow=[5, 8]) for j in range(4)]
    correct = [
        dict(uid=str(j), choice=0, score=j % 2 == 0, end="choice") for j in range(4)
    ]
    z, a = extract_values(ART, rows, correct)
    assert z == [1, 0, 1, 0] and a == [1] * 4
    for bad in (
        correct[1:],
        correct[::-1],
        [dict(correct[0], score=False), *correct[1:]],
        [correct[0], dict(correct[1], choice=7), *correct[2:]],
    ):
        with pytest.raises(ValueError):
            extract_values(ART, rows, bad)
    v = [
        dict(uid=str(j), end="length" if j == 3 else "stop", score=j == 1)
        for j in range(4)
    ]
    assert extract_values("gsm8k", rows, v) == ([0, 1, 0, 0], [0, 0, 0, 1])


def test_receipt_binds_settings():
    proof = dict(n=1172, hash="digest", success=936)
    cfg = dict(mode="external", suite=ART, depth=4, group=1, length=1, temperature=0)
    w = {"qkv": "sample"}
    point = "start"
    settings = dict(cfg, point=point, weights=w)
    assert receipt_check(point, ART, w, cfg, settings, proof, "digest", 936)
    for bad in [
        dict(settings, point="x"),
        dict(settings, depth=2),
        dict(settings, weights={}),
    ]:
        with pytest.raises(ValueError):
            receipt_check(point, ART, w, cfg, bad, proof, "digest", 936)
    for bad in [dict(proof, n=0), dict(proof, hash="other"), dict(proof, success=935)]:
        with pytest.raises(ValueError):
            receipt_check(point, ART, w, cfg, settings, bad, "digest", 936)
