import pytest

from .agreement import histogram, metrics, decompose, VERSIONS


def pair(first, second):
    return [[dict(uid=i, score=c) for i, c in enumerate(bits)] for bits in (first, second)]


def test_persistence_does_not_count_a_tie_or_reversal():
    same = pair([1, 0, 1, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0])
    alternate = pair([1, 0, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 0, 0])
    panels = {k: same for k in VERSIONS}
    panels["forward"] = alternate
    tab = histogram(panels)
    result = metrics(tab)
    assert result["n"] == 7
    assert result["primary_seq"] == 2 and result["primary_mixed"] == 1
    assert result["stable_seq"] == 1 and result["stable_mixed"] == 1
    assert result["stable_both"] == 0 and result["stable_neither"] == 1
    assert result["any_change"] == 4
    assert result["opposite"] == 1
    assert result["variable_tie"] == 1
    assert result["ever_different"] == 5
    assert result["min_net"] == 1 and result["max_net"] == 1
    assert metrics([dict(r, n=str(r["n"])) for r in tab]) == result
    with pytest.raises(ValueError):
        histogram({"primary": same})
    alternate[0].reverse()
    with pytest.raises(ValueError):
        histogram(panels)


def test_net_difference_and_opposing_effects():
    # 19 vs 18. There are 6 offsets between domains, 30 within domains.
    x = decompose([(12, 8), (1, 1), (6, 9)])
    assert x == dict(net=1, abs_by_domain=7, disagreements=37, across=6, within=30)
    assert decompose([(4, 4), (7, 7), (0, 0)])["within"] == 22
    with pytest.raises(ValueError):
        decompose([(1, -1)])
