from types import SimpleNamespace

import pytest

from .numeric_probe import signature, differences, observe


def mock_launcher(r):
    config = SimpleNamespace(kwargs=dict(XBLOCK=32, R0_BLOCK=r), num_warps=8, num_stages=1)
    return SimpleNamespace(config=config)


class Tuner:
    def __init__(self):
        self.fn = SimpleNamespace(__name__="triton_red_fused_rsqrt")
        self.triton_meta = {"signature": {"x": "*bf16", "y": "*fp32"}}
        self.launchers = [mock_launcher(256), mock_launcher(512)]

    def autotune_to_one_config(self, winner):
        self.launchers = [self.launchers[winner]]
        return 37


def test_observation_only():
    original = Tuner.autotune_to_one_config
    a = Tuner()
    with observe(Tuner) as entries:
        assert a.autotune_to_one_config(1) == 37
        assert entries[0]["chosen"] == signature(a.launchers[0])
        assert entries[0]["chosen"]["R0_BLOCK"] == 512
        assert len(entries[0]["candidates"]) == 2
    assert Tuner.autotune_to_one_config is original
    with pytest.raises(IndexError), observe(Tuner):
        a.autotune_to_one_config(2)
    assert Tuner.autotune_to_one_config is original


def test_differences_count_choices_not_correctness():
    rows = [dict(uid="a", allow=[11, 12, 13]), dict(uid="b", allow=[11, 12])]
    before = [dict(uid="a", choice=1), dict(uid="b", choice=0)]
    actual = [dict(ids=[13]), dict(ids=[11])]
    assert differences(rows, actual, {"orig": before}) == ([2, 0], {"orig": 1})
    for ref in (before[::-1], before[:1]):
        with pytest.raises(ValueError):
            differences(rows, actual, {"orig": ref})
    for broken in (
        [dict(ids=[99]), actual[-1]],
        [dict(ids=[13, 11]), actual[-1]],
        actual[:1],
    ):
        with pytest.raises(ValueError):
            differences(rows, broken, {"orig": before})
