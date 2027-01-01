import pytest

from .publish_checks import effective, repeat_line, arc_line
from .records import DEV


def test_fixed_readout_checks_both_sets_of_rounded_outputs():
    from .publish_checks import fixed_line

    sample = dict(
        suite="code",
        objective="sft",
        step=192,
        mode="dev",
        primary_first=55,
        primary_second=50,
        primary_gap=5,
        first=52,
        second=54,
        diff=-2,
        gap_change=-7,
        low=-5,
        high=3,
    )
    assert "−7.00" in fixed_line("代码", sample)
    for key in ("gap_change", "primary_second", "first", "diff", "primary_gap"):
        with pytest.raises(ValueError):
            fixed_line("代码", dict(sample, **{key: -100}))


def test_gaps_recomputed_from_aggregate_counts():
    rows = [
        dict(version="primary", point=p, suite=k, success=n)
        for k in DEV
        for p, n in (("seq-sft-192", 12), ("mixed-sft-192", 6))
    ]
    row = dict(
        version="primary",
        objective="sft",
        step=192,
        seq=12.5,
        mixed=6.25,
        gap=6.25,
        math_gap=6.25,
        code_gap=6.25,
        if_gap=6.25,
        arc_gap=600 / 297,
        discordant_from_primary=0,
    )
    text = repeat_line(row, rows)
    assert "12.50 | 6.25 | +6.25" in text
    with pytest.raises(ValueError):
        repeat_line(dict(row, gap=6.22), rows)
    rows[0]["success"] = 11
    with pytest.raises(ValueError):
        repeat_line(row, rows)


def test_effective_numerators():
    r = dict(
        n=293,
        accuracy=100 * 900 / 1172,
        four_correct=900,
        original=100 * 226 / 293,
        original_correct=226,
        choose_D=30,
        wrong_D=18,
        same_content=200,
        all_correct=197,
        invariant=100 * 200 / 293,
        always_correct=100 * 197 / 293,
        point="start",
        depth=3,
    )
    assert effective(r) == 293
    assert "200 | 197" in arc_line(r, "共同起点")
    with pytest.raises(ValueError):
        effective(dict(r, same_content=190))
    with pytest.raises(ValueError):
        effective(dict(r, four_correct=899))
