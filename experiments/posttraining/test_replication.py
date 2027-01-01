import pytest

from .common import root
from .replication import separate_workspace, compare, expected


def test_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_ROOT", str(tmp_path))
    for name in ("corpus", "runs", "eval"):
        (tmp_path / name).mkdir()
    with separate_workspace() as folder:
        assert folder == root()
        assert (folder / "corpus").resolve() == tmp_path / "corpus"
        assert (folder / "runs").resolve() == tmp_path / "runs"
        assert (folder / "eval").resolve() != tmp_path / "eval"
        assert not (folder / "eval").is_symlink()
    assert root() == tmp_path
    assert len(expected()) == 52
    (folder / "eval").rmdir()
    (folder / "eval").symlink_to(tmp_path / "eval")
    with pytest.raises(ValueError):
        with separate_workspace():
            pass
    assert root() == tmp_path


def data():
    replies = [dict(uid=str(i), sample=0, ids=[i + 4, 2], end="stop") for i in range(3)]
    scores = [
        dict(uid=str(i), sample=0, status="pass" if not i else "wrong", score=i == 0) for i in range(3)
    ]
    return replies, scores


def test_compare():
    a, b = data()
    c, d = data()
    assert compare(a, b, c, d)["tokens_changed"] == 0
    c[1]["ids"][0] = 123
    d[1].update(status="pass", score=True)
    v = compare(a, b, c, d)
    assert v["tokens_changed"] == v["scores_changed"] == v["statuses_changed"] == 1 and v["gained"] == 1
    with pytest.raises(ValueError):
        compare(a, b, c, d[::-1])
    with pytest.raises(ValueError):
        compare(a, b, c[1:], d[1:])
