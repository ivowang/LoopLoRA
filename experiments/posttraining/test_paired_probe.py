import pytest

from .paired_probe import order, workspace, comparisons
from .common import root


def test_scopes_and_independence(tmp_path, monkeypatch):
    a = order("early", "forward")
    b = order("end", "reverse")
    assert len(a) == 11 and len(b) == 2 and not set(a).intersection(b)
    assert b == order("end", "forward")[::-1]
    assert order("early", "reverse") == a[::-1]
    assert set(b) == {"seq-rl-192", "mixed-rl-192"}
    monkeypatch.setenv("PS_ROOT", str(tmp_path))
    for key in ("runs", "corpus"):
        (tmp_path / key).mkdir()
    with workspace("early", "forward") as stage:
        assert root() == stage and (root() / "runs").resolve() == tmp_path / "runs"
        assert root() != tmp_path
    assert root() == tmp_path
    with pytest.raises(ValueError):
        with workspace("early", "../outside"):
            pass


def test_diff_counts_include_ties_and_stops():
    a = [dict(uid=str(i), sample=0, end="stop", ids=[i]) for i in range(2)]
    x = [dict(uid=str(i), sample=0, status="pass", score=True) for i in range(2)]
    z = comparisons(a, x, a, x)
    assert not z["scores_changed"] and z["success"] == 2
    y = [x[0], {**x[1], "score": False, "status": "wrong"}]
    q = comparisons(a, x, [a[0], {**a[1], "ids": [99]}], y)
    assert q["lost"] == q["tokens_changed"] == q["scores_changed"] == 1
    with pytest.raises(ValueError):
        comparisons(a, x, list(reversed(a)), y)
