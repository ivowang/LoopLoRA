from .regrade import recount, verify_protocol, check_tokens
import pytest


def test_protocol():
    row = dict(
        point="seq-sft-192",
        depth=4,
        mode="external",
        suite="math500",
        length=1024,
        group=1,
        temperature=0.0,
        n=500,
    )
    verify_protocol(row, 500)
    for key, bad in (
        ("length", 3),
        ("group", 8),
        ("temperature", 1.0),
        ("depth", 1),
        ("point", "seq-sft-128"),
        ("n", 499),
    ):
        with pytest.raises(ValueError):
            verify_protocol(dict(row, **{key: bad}), 500)
    verify_protocol(
        dict(row, point="start", mode="sample", suite="math", n=96, group=8, temperature=1.0), 96
    )
    with pytest.raises(ValueError):
        verify_protocol(dict(row, mode="dev", suite="math"), 96)
    with pytest.raises(ValueError):
        verify_protocol(dict(row, mode="dev", suite="math500"), 500)


def test_tokens():
    check_tokens(dict(ids=[1, 2], end="stop"), False)
    check_tokens(dict(ids=[10], end="choice"), True)
    check_tokens(dict(ids=[10] * 1024, end="length"), False)
    for ids, end, mc in (
        ([], "stop", False),
        ([2, 1], "length", False),
        ([1, 0, 2], "stop", False),
        ([10, 11], "choice", True),
        ([1], "length", False),
        ([25], "stop", False),
    ):
        with pytest.raises(ValueError):
            check_tokens(dict(ids=ids, end=end), mc)


def test_recount():
    row = dict(
        uid="A", sample=0, end="stop", n_tokens=3, domain="code", empty=False, status="pass", score=True
    )
    raw = dict(uid="A", sample=0, end="stop", ids=[8, 9, 2], empty=False, status="pass", score=True)
    item = dict(uid="A", domain="code")
    assert recount(row, raw, item) == (False, False)
    assert recount(row, dict(raw, score=False, status="wrong"), item) == (True, True)
    assert recount(row, dict(raw, empty=True), item) == (False, True)
    with pytest.raises(ValueError):
        recount(dict(row, n_tokens=2), raw, item)
    with pytest.raises(ValueError):
        recount(dict(row, uid="B"), raw, item)


def test_partial_checks_cannot_report_completion():
    from .regrade import selection

    keys = {("start", 4, "dev", "code"), ("seq-rl-192", 4, "external", "mbppplus")}
    assert selection(keys, None, None, True) == keys
    assert selection(keys, ["start"], None, False) == {("start", 4, "dev", "code")}
    with pytest.raises(ValueError):
        selection(keys, None, ["code"], True)
    with pytest.raises(ValueError):
        selection(keys, ["typo"], None, False)
