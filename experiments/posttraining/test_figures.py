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
            suite="if",
            objective="rl",
            depth=4,
            pre_diff=2,
            gain_diff=3,
            remaining_diff=0,
            final_diff=5,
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


def test_warm_start_intervals():
    from .figures import gain_arrays
    from .records import PUBLIC, DEV

    rows = [
        dict(
            suite=k,
            arm="seq-sft",
            mode="dev" if k in DEV else "external",
            depth=4,
            first=51,
            second=50,
            diff=1,
            low=-3,
            high=6,
        )
        for k in (*DEV[:3], *PUBLIC)
    ]
    data = gain_arrays(rows, "seq-sft")
    assert data.shape == (3, 14) and data[0, 0] == -3 and data[1, 5] == 1
    rows[0]["first"] = 17
    with pytest.raises(ValueError):
        gain_arrays(rows, "seq-sft")


def test_arc_plot_uses_full_rotations_only():
    from .figures import arc_coordinates

    rows = [
        dict(point=p, depth=d, subset=sub, n=n, accuracy=50.0, four_correct=n * 2)
        for p in ("start", "seq-rl-064", "seq-rl-128", "seq-rl-192")
        for d in (3, 4)
        for sub, n in (("all", 293), ("screened", 292))
    ]
    assert arc_coordinates(rows, "seq-rl", 3, "accuracy").tolist() == [50.0] * 4
    rows[0]["four_correct"] = 0
    with pytest.raises(ValueError):
        arc_coordinates(rows, "seq-rl", 3, "accuracy")


def test_show_actual_repeat_gaps_and_persistent_counts():
    from .figures import repeat_points
    from .agreement import VERSIONS

    gaps = [
        dict(objective="rl", step=128, version=v, gap=n * 100 / 288)
        for v, n in zip(VERSIONS, (2, -1, 4, 2), strict=True)
    ]
    summary = [
        dict(
            suite="dev3",
            objective="rl",
            step=128,
            primary_seq=12,
            primary_mixed=10,
            stable_seq=4,
            stable_mixed=1,
            min_net=-1,
            max_net=4,
        )
    ]
    nets, counts = repeat_points(gaps, summary, "rl", 128)
    assert nets == [2, -1, 4, 2] and counts == [(12, 4), (10, 1)]
    summary[0]["max_net"] = 6
    with pytest.raises(ValueError):
        repeat_points(gaps, summary, "rl", 128)


def test_fixed_gap_plot_checks_order():
    from .figures import gap_pair

    rows = [dict(mode="dev", suite="dev3", step=192, objective="rl", first=2, second=-1, diff=3)]
    assert gap_pair(rows, "dev3", "rl", "dev") == (-1.0, 2.0)
    with pytest.raises(ValueError):
        gap_pair([dict(rows[0], diff=-3)], "dev3", "rl", "dev")
