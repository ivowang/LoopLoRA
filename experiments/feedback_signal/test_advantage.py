"""Counterexamples and exhaustive parity for group-level advantage changes."""

import math
import pytest


def test_one_flip_in_uniform_group_changes_the_other_seven_advantages():
    from .advantage import group

    x = group((0, 1, 0))
    assert x["reward_and_adv"] == 1 and x["only_adv"] == 7 and x["only_reward"] == 0
    assert x["acquired"] == 7 and x["dropped"] == 0 and x["rescaled"] == 0
    assert x["unchanged_energy"] / x["energy"] == pytest.approx(1 / 8)


def test_completely_opposite_rewards_can_have_equal_advantages():
    from .advantage import group

    x = group((8, 0, 0))
    assert x["only_reward"] == 8 and x["energy"] == 0
    y = group((1, 1, 2))
    assert y["only_adv"] == 0 and y["reward_and_adv"] == 2 and y["same"] == 6


def test_every_cell_has_correct_advantage_categories():
    from .advantage import group, compositions

    states = list(compositions())
    assert len(states) == 165
    for v in states:
        x = group(v)
        assert x["only_adv"] == x["acquired"] + x["dropped"] + x["rescaled"]
        assert x["reward_and_adv"] + x["only_reward"] == v[0] + v[1]
        assert sum(x[k] for k in ("reward_and_adv", "only_reward", "only_adv", "same")) == 8
        assert x["energy"] >= x["unchanged_energy"] >= 0
        t = group((v[1], v[0], v[2]))
        assert math.isclose(x["energy"], t["energy"])
        assert x["dropped"] == t["acquired"] and x["rescaled"] == t["rescaled"]


def test_parity_with_original_implementation():
    pytest.importorskip("torch")
    from .advantage import check_torch

    assert check_torch() == 165


def test_distinguish_unchanged_token_spillover_from_new_text():
    from .advantage import compare_block

    def row(i, r):
        return dict(sample=i, uid="A", ids=[1, 2, 3], end="stop", score=r)

    left = [row(i, False) for i in range(8)]
    right = [row(i, i == 1) for i in range(8)]
    right[1]["ids"] = [1, 2, 4]
    right[2]["ids"] = [1, 3, 3]
    right[3]["ids"] = [1, 2]
    right[4]["end"] = "length"
    x = compare_block(left, right)
    assert x["same_output"] == 4 and x["same_output_adv_only"] == 4
    assert x["diff_ids"] == 3 and x["diff_stop"] == 1 and x["diff_reward"] == 1
    assert [x["by_" + str(n)] for n in (1, 2, 4, 8, 1024)] == [0, 1, 3, 3, 3]
    assert x["diff_adv"] == 8 and x["only_adv"] == 7
    right[5]["sample"] = 4
    with pytest.raises(ValueError):
        compare_block(left, right)


def test_no_equating_identical_text_with_identical_reward():
    from .advantage import compare_block

    a = [dict(sample=i, uid="x", ids=[1], end="stop", score=False) for i in range(8)]
    b = [dict(x, score=x["sample"] == 0) for x in a]
    c = compare_block(a, b)
    assert c["same_output_diff_reward"] == 1 and c["same_output_adv_only"] == 7
    assert c["same_output"] == 8


def test_scope_and_undefined_energy():
    from .test_repeated import fixtures
    from .advantage import effects

    rows = effects(*fixtures())
    (result,) = [
        r
        for r in rows
        if r["domain"] == "all" and r["seed"] == "all" and r["contrast"] == "RR-MIX"
    ]
    assert (
        result["pairs"] == 3 * 2304 * 8
        and result["only_adv"] == 0
        and result["energy_share_pct"] is None
    )


def dummy():
    from .advantage import LENGTHS
    from .test_repeated import fixtures
    from .advantage import effects

    def part(i):
        n = sum(j % 32 == 0 for j in range(i * 12, (i + 1) * 12))
        return dict(
            step=i + 1,
            same_output=96 - n,
            same_output_diff_reward=0,
            same_output_adv_only=7 * n,
            diff_ids=n,
            diff_stop=0,
            diff_reward=n,
            diff_adv=8 * n,
            only_adv=7 * n,
            **{"by_" + str(L): n for L in LENGTHS},
        )

    return [part(i) for i in range(192)], effects(*fixtures())


def test_sample_table_sums_by_step_domain_and_groups():
    from .advantage_report import movement

    data = movement(*dummy())
    assert data[-1]["pairs"] == 18432 and data[-1]["same_output_adv_only"] == 7 * 72
    assert data[0]["same_output"] == 95 and data[-1]["diff_adv"] == 72 * 8
    assert data[-1]["unchanged_output_pct"] == pytest.approx(100 * (72 * 7) / (18432 - 72))


@pytest.mark.parametrize(
    "bad", ["by_8", "step", "same_output", "diff_adv", "only_adv", "diff_stop"]
)
def test_reject_corrupt_series(bad):
    from .advantage_report import movement

    a, b = dummy()
    a[4][bad] = 102
    with pytest.raises(ValueError):
        movement(a, b)


def test_invalid_step_even_if_domain_totals_match():
    from .advantage_report import movement

    rows, summary = dummy()
    for key in ("diff_adv", "only_adv", "same_output_adv_only"):
        rows[0][key] -= 1
        rows[1][key] += 1
    with pytest.raises(ValueError, match="twelve"):
        movement(rows, summary)
