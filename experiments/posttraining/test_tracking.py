import pytest

from .tracking import series


def test_keep_only_scalar_training_values():
    sample = dict(
        prompts=["secret"],
        counts={"math": 12, "if": 0, "code": 0},
        step=1,
        grad=0.5,
        tokens=10,
        timestamp=1000.0,
        optimizer_s=1.0,
        mixed=0.33,
        domains={"math": {"all_wrong": 0.25, "reward": 0.5}},
        old=[1.0],
        arm="seq-rl",
        fake="foo",
    )
    output = series([sample])
    assert output["step-1"]["learn/grad"] == 0.5
    assert output["step-1"]["math/reward"] == 0.5
    assert not any(k in repr(output) for k in ("secret", "fake", "old", "timestamp", "prompts"))
    with pytest.raises(ValueError):
        series([sample, sample])
    with pytest.raises(ValueError):
        series([dict(sample, grad=float("nan"))])
