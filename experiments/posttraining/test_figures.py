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


def test_paired_intervals_and_decomposition():
    from .figures import interval, contributions

    cells = [dict(suite="if", objective="rl", mode="dev", depth=4, low=-3, high=5, diff=2)]
    assert interval(cells, "if", "rl", "dev", 4) == (-3, 2, 5)
    with pytest.raises(ValueError):
        interval(cells, "if", "rl", "dev", 3)
    cells[0]["diff"] = 7
    with pytest.raises(ValueError):
        interval(cells, "if", "rl", "dev", 4)
    rows = [
        dict(
            suite="if", objective="rl", depth=4, pre_diff=2, gain_diff=3, remaining_diff=0, final_diff=5
        )
    ]
    assert contributions(rows, "if", "rl") == [2, 3, 0, 5]
    rows[0]["gain_diff"] = -2
    with pytest.raises(ValueError):
        contributions(rows, "if", "rl")


def test_gaps_by_time_and_depth():
    from .figures import gap_grid

    rows = []
    for d in range(1, 5):
        rows.append(dict(point="start", depth=d, mode="dev", suite="math", score=20))
        for i, j in enumerate(("064", "128", "192"), 1):
            for order in ("seq", "mixed"):
                rows.append(
                    dict(
                        point=f"{order}-sft-{j}",
                        depth=d,
                        mode="dev",
                        suite="math",
                        score=20 + (d * i if order == "seq" else 0),
                    )
                )
    a = gap_grid(rows, "math", "sft")
    assert a.shape == (4, 3)
    assert a.tolist() == [[1, 2, 3], [2, 4, 6], [3, 6, 9], [4, 8, 12]]
    with pytest.raises(ValueError):
        gap_grid(rows[:-1], "math", "sft")
