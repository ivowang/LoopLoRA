import pytest

from .audit import confirm_batch, summary


def test_order_and_recompute():
    replies = [
        dict(
            uid="p",
            sample=i,
            score=(i == 7),
            ids=[1, 2],
            old=[-1.0, -0.5],
            end="stop",
            status="pass" if i == 7 else "wrong",
        )
        for i in range(8)
    ]
    confirm_batch(["p"], replies, 16, 0.125)
    with pytest.raises(ValueError):
        confirm_batch(["p"], replies, 16, 0.25)
    with pytest.raises(ValueError):
        confirm_batch(["p"], replies[::-1], 16, 0.125)
    replies[1]["old"].append(0.0)
    with pytest.raises(ValueError):
        confirm_batch(["p"], replies, 16, 0.125)


def test_overlap_metrics_per_arm():
    rows = [
        dict(
            prompts=["q"],
            tokens=100,
            inputs=120,
            step_s=2.0,
            learn_s=0.5,
            peak_gib=31.0,
            grad=0.5,
            generate_s=1.0,
            judge_s=0.1,
            sync_s=0.02,
            behavior_mae=0.05,
            clipped=0.1,
            kl=0.002,
            reward=0.5,
            all_wrong=0.5,
            all_right=0.0,
            mixed=0.5,
            truncation=0.1,
            empty=0.01,
            malformed=0.5,
            sampled_entropy=1.0,
            loss=0.03,
            token_ce=1.0,
            step=i,
            timestamp=100.0 + 2 * i,
        )
        for i in range(1, 4)
    ]
    out = summary(rows)
    assert out["seconds"] == 6.0 and out["tokens"] == 300 and out["generate_s"] == 3.0
