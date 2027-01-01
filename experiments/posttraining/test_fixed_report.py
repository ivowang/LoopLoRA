import pytest
from .fixed_report import verify_receipt, comparison
from .fixed_decode import jobs
from .test_numeric_report import mock_events


def test_validate_each_generation_against_engine_and_matched_fold():
    events = mock_events()
    for e in events:
        e["verified_at_exit"] = True
    q = {p: "q" + p for p, m, k in jobs(1)}
    hashes = {(p, m, k): "d" + k for p, m, k in jobs(1)}
    panels = [dict(point=p, mode=m, suite=k, qkv=q[p], draw=hashes[p, m, k]) for p, m, k in jobs(1)]
    r = dict(shard=1, device="1", events=events, panels=panels)
    verify_receipt(r, 1, q, hashes, mock_events())
    for what in ("qkv", "draw"):
        panels[0][what] += "a"
        with pytest.raises(ValueError):
            verify_receipt(r, 1, q, hashes, mock_events())
        panels[0][what] = panels[0][what][:-1]
    bad = dict(r, panels=panels[::-1])
    with pytest.raises(ValueError):
        verify_receipt(bad, 1, q, hashes, mock_events())
    events[1].pop("verified_at_exit")
    with pytest.raises(ValueError):
        verify_receipt(r, 1, q, hashes, mock_events())


def test_delta_is_recomputed_from_complete_same_size_pairs():
    a = dict(n=96, first=55.0, second=50.0, diff=5.0, win=8, loss=3)
    b = dict(n=96, first=52.0, second=54.0, diff=-2.0, win=5, loss=7)
    assert comparison(a, b)["gap_change"] == -7
    for variant in (dict(b, diff=2), dict(b, n=100)):
        with pytest.raises(ValueError):
            comparison(a, variant)


def test_matched_gap_change_is_a_question_contrast():
    from .fixed_report import paired_change

    records = [
        [dict(uid=i, score=int(x)) for i, x in enumerate(a)]
        for a in ["10100", "01010", "11000", "00110"]
    ]
    r = paired_change([records])
    assert (r["first"], r["second"], r["diff"]) == (0, 0, 0)
    assert r["seq_stable"] == 1 and r["mix_stable"] == 1 and r["reversal"] == 2
    assert r["win"] == r["loss"] == 1 and r["tie"] == 3
    assert r["low"] < 0 < r["high"]
    r = paired_change([records, records, records])
    assert r["n"] == 15 and r["reversal"] == 6
    with pytest.raises(ValueError):
        paired_change([[*records[:3], records[3][::-1]]])
    with pytest.raises(ValueError):
        paired_change([[*records[:-1]]])
