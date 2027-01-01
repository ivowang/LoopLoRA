from .figures import coordinates, domain_curves
import pytest


def test_trajectory_coordinates():
    rows = [
        dict(suite="math", point=p, depth="4", mode="dev", score=str(j + 5))
        for j, p in enumerate(["start", "seq-rl-064", "seq-rl-128", "seq-rl-192"])
    ]
    assert coordinates(rows, "seq-rl", "math").tolist() == [5.0, 6.0, 7.0, 8.0]
    with pytest.raises(ValueError):
        coordinates(rows[:-1], "seq-rl", "math")


def test_equal_prompt_bins():
    rows = [
        dict(
            arm="seq-rl",
            domain="code",
            step=str(i),
            groups="12",
            reward=".5",
            all_wrong=".5",
            mixed=".5",
            all_right="0",
        )
        for i in range(64)
    ]
    x = domain_curves(rows, "seq-rl", "code")
    assert x.shape == (16, 4)
    assert (x[:, 0] == 0.5).all()
    with pytest.raises(ValueError):
        domain_curves(rows[:-1], "seq-rl", "code")
