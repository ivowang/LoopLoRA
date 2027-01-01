import pytest
from .numeric_control import restrict, compare_text
from .test_numeric_probe import Tuner, mock_launcher


def tuner():
    t = Tuner()
    t.launchers.append(mock_launcher(1024))
    return t


def test_control_keeps_candidate_set_and_restores_autotuning():
    prev = Tuner.autotune_to_one_config
    target = [{"kernel": "triton_red_fused_rsqrt", "args": ["*bf16", "*fp32"]}] * 6
    with restrict(Tuner, target, 2) as events:
        for i in range(6):
            t = tuner()
            t.autotune_to_one_config()
            assert len(t.launchers) == 1 and t.launchers[0].config.kwargs["R0_BLOCK"] == (
                512 if i == 1 else 1024
            )
    assert len(events) == 6 and Tuner.autotune_to_one_config is prev
    with pytest.raises(ValueError), restrict(Tuner, target, 0):
        Tuner().autotune_to_one_config()
    with pytest.raises(ValueError), restrict(Tuner, target, 1):
        t = tuner()
        t.fn.__name__ = "bad"
        t.autotune_to_one_config()
    assert Tuner.autotune_to_one_config is prev


def test_text_counts_are_by_question():
    rows = [dict(uid="a"), dict(uid="b")]
    replies = [dict(ids=[1, 2], end="stop"), dict(ids=[4], end="stop")]
    old = [
        dict(uid="a", sample=0, ids=[1, 3, 4], end="length"),
        dict(uid="b", sample=0, ids=[4], end="stop"),
    ]
    assert compare_text(rows, replies, old) == 1
    with pytest.raises(ValueError):
        compare_text(rows, replies, old[::-1])


def test_no_retuning_or_late_replacement():
    target = [{"kernel": "triton_red_fused_rsqrt", "args": ["*bf16", "*fp32"]}] * 6
    with pytest.raises(ValueError, match="retuning"), restrict(Tuner, target, 1):
        t = tuner()
        t.inductor_meta = {"coordinate_descent_tuning": True}
        t.autotune_to_one_config()
    with pytest.raises(ValueError, match="changed after"), restrict(Tuner, target, 1):
        for i in range(6):
            t = tuner()
            t.autotune_to_one_config()
        t.launchers = [mock_launcher(512)]
