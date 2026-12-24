import pytest


def test_singleton_mixed_first_divergence_uses_one_common_prefix():
    from experiments.shared_loop.batch_probe import divergence
    def out(tokens, rows):
        return {"response":[tokens, "length"], "scores":rows}
    shared = [[(1, -.1)]]
    a = out([1,2,4],shared + [[(2,-.5),(3,-.6)],[(4,-.1)]])
    b = out([1,3,5],shared + [[(3,-.7),(2,-1.)],[(5,-.3)]])
    result = divergence(a,b)
    assert result["position"] == 1 and result["prefix"] == [1]
    assert result["mixed_gap"] == pytest.approx(.1)
    assert result["single_gap"] == pytest.approx(.3)
    assert divergence(a,a) is None
    with pytest.raises(ValueError):
        divergence(a,out([1],shared))
