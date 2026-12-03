import pytest

from looplora.frozen import combine_scores


def part(depth, primary):
    return {"meta": {"config": {"method": "frozen"},
                     "evaluation": {"depths": [depth], "primary_depths": primary, "model": "ouro"}},
            "scores": {"0": {str(depth): {"a": {"count": 12, "score": 0.2}}}}}


def test_combine_requires_comparable_disjoint_complete_depths():
    protocol = {"depths": [2, 4], "primary_depths": [4], "model": "ouro"}
    assert set(combine_scores(protocol, [part(2, []), part(4, [4])])) == {"2", "4"}
    with pytest.raises(ValueError, match="Missing"):
        combine_scores(protocol, [part(2, [])])
    with pytest.raises(ValueError, match="incompatible"):
        combine_scores(protocol, [part(2, [2]), part(4, [4])])
