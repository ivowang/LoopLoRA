from copy import deepcopy
import pytest

from .numeric_report import verify_events, check_matches


def mock_events():
    opts = [dict(XBLOCK=2, R0_BLOCK=j, warps=8, stages=1) for j in (256, 512, 1024)]
    return [
        dict(
            kernel="triton_red_fused_rsqrt_" + str(i % 2),
            args=["*bf16"] * k,
            candidates=opts,
            chosen=opts[-1],
        )
        for i, k in enumerate((10, 14, 10, 15, 10, 13))
    ]


def test_events_match_required_intervention_and_manifest():
    refs = mock_events()
    es = deepcopy(refs)
    assert verify_events(es, refs, 0) == [1024] * 6
    es[1]["chosen"] = es[1]["candidates"][1]
    assert verify_events(es, refs, 2) == [1024, 512] + [1024] * 4
    with pytest.raises(ValueError):
        verify_events(es, refs, 0)
    es[1]["args"].append("*bf16")
    with pytest.raises(ValueError):
        verify_events(es, refs, 2)


def test_digest_equality_and_counts_must_agree():
    check_matches({"a": "p", "b": "q"}, "p", {"a": 0, "b": 2}, 3)
    for issue in ({"a": 2, "b": 0}, {"a": 0, "b": 4}, {"a": 0}):
        with pytest.raises(ValueError):
            check_matches({"a": "p", "b": "q"}, "p", issue, 3)
