import pytest
from .evaluate import parse, group_size, verify_order, samples, options_check


def test_only_final_tests_native():
    assert parse("start", "external", 4) == ("start", 0)
    assert parse("mixed-sft-064", "dev", 1) == ("mixed-sft", 64)
    assert parse("seq-rl-192", "external", 4) == ("seq-rl", 192)
    for bad in (
        ("mixed-rl-128", "external", 4),
        ("seq-sft-192", "external", 3),
        ("seq-sft-000", "dev", 1),
        ("seq-sft-051", "dev", 4),
    ):
        with pytest.raises(ValueError):
            parse(*bad)
    assert group_size("sample") == 8 and group_size("dev") == 1


def test_order():
    rows = [{"uid": "1"}, {"uid": "2"}]
    out = [dict(ids=[1], end="stop") for _ in range(16)]
    z = samples(rows, out, 8)
    verify_order(rows, z, 8)
    z[8], z[6] = z[6], z[8]
    with pytest.raises(ValueError):
        verify_order(rows, z, 8)


def test_option():
    rows = [{"uid": "aaa", "allow": [13, 34, 98], "truth": {"answer": 1}}]
    assert options_check(rows[0], {"ids": [34]})["score"] is True
    for output in ([34, 13], [14], []):
        with pytest.raises(ValueError):
            options_check(rows[0], {"ids": output})


def test_scoring_requires_matching_frozen_inputs(tmp_path, monkeypatch):
    from . import evaluate
    from .common import digest

    monkeypatch.setenv("PS_DATA", str(tmp_path))
    folder = tmp_path / "external"
    folder.mkdir()
    (folder / "math500.jsonl").write_text("modified\n")
    with pytest.raises(ValueError, match="suite"):
        evaluate.label_hash("math500")
    cfg = dict(weights={"adapter": "new"}, corpus=digest({"same": True}), labels="label")
    monkeypatch.setattr(evaluate, "manifest", lambda: {"same": True})
    monkeypatch.setattr(evaluate, "label_hash", lambda name: "label")
    with pytest.raises(ValueError):
        evaluate.validate_draw(cfg, {"adapter": "old"}, "math500")
    evaluate.validate_draw(cfg, {"adapter": "new"}, "math500")
    cfg["corpus"] = "different"
    with pytest.raises(ValueError):
        evaluate.validate_draw(cfg, {"adapter": "new"}, "math500")
