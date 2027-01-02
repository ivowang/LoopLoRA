import pytest
from .retrain_source import compare_steps, response_cmp, namespace
from .design import out


def batch(t):
    return dict(
        step=t,
        prompts=[str(i) for i in range(12)],
        lr=0.1,
        loss=1.0,
        grad=0.03,
        tokens=71,
        adapter="hash",
        session="session1",
    )


def test_same_batch_later_grad():
    one = [batch(i) for i in range(1, 193)]
    two = [dict(v, session="session2") for v in one]
    two[2]["adapter"] = "changed"
    two[0]["grad"] = 0.021
    x = compare_steps(one, two)
    assert (
        x["first_weight_difference"] == 3
        and x["first_loss_equal"] == 1
        and x["matched_prompts"] == 2304
    )
    assert x["first_grad_primary"] == 0.03
    assert (
        compare_steps(one, [dict(v, session="other") for v in one])[
            "first_weight_difference"
        ]
        == 0
    )
    for fld, val in [
        ("prompts", ["missing"]),
        ("step", 3),
        ("lr", 0.2),
        ("session", "session1"),
    ]:
        with pytest.raises(ValueError):
            compare_steps(one, [dict(two[0], **{fld: val}), *two[1:]])


def test_draw_comparison_can_separate_first_reward_flip():
    x = [
        dict(
            uid=str(i // 8),
            sample=i % 8,
            ids=[1, 2],
            old=[1.0, 2.0],
            end="stop",
            score=True,
        )
        for i in range(96)
    ]
    y = [dict(r) for r in x]
    y[0]["ids"] = [4, 2]
    y[1]["score"] = False
    y[2]["end"] = "length"
    y[3]["old"] = [1.0, 2.01]
    assert response_cmp(x, y) == dict(tokens=1, stop=1, reward=1, logp=1, any=4)
    with pytest.raises(ValueError):
        response_cmp(x, y[::-1])


def test_restore_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError):
        with namespace(tmp_path / "technical-repeat"):
            assert out() == tmp_path / "technical-repeat"
            raise RuntimeError("leave")
    assert out() == tmp_path
