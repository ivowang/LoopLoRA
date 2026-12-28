"""An additive reference may pick a different competitor even though the factual rival loses."""
import pytest


def row(top="other"):
    return dict(top=top, gap_nn=-1., gap_on=1., gap_no=2., gap_oo=4., gap_add=-1.,
                fixed_nn=-1., fixed_on=3., fixed_no=4., fixed_oo=5., fixed_add=2.)


def test_rival_and_full_vocab_are_separate_questions():
    from experiments.loop_continuation.additive_report import validate, counts
    obs = row()
    validate(obs, [-1.,1.,2.,4.])
    out = counts([obs])
    assert out["other"] == out["fixed_positive"] == 1
    assert out["correct"] == out["fixed_tie"] == out["same"] == 0
    assert out["mean_interaction"] == -3.
    assert counts([])["mean_interaction"] is None


@pytest.mark.parametrize("change", [
    {"top": "same"}, {"top": "correct"}, {"top": "unknown"},
    {"fixed_no": 3.}, {"fixed_nn": 0.}, {"gap_no": 1.}, {"fixed_add": float("nan")},
])
def test_no_claim_if_controls_or_additive_identity_disagree(change):
    from experiments.loop_continuation.additive_report import validate
    with pytest.raises(ValueError):
        validate(dict(row(), **change), [-1.,1.,2.,4.])


def test_actual_word_tie_and_non_target_tie_are_not_a_unique_prediction():
    from experiments.loop_continuation.additive_report import counts, validate
    a = dict(row("tie"), gap_add=0., fixed_add=0., fixed_on=1.)
    b = dict(row("tie"), gap_add=-1., fixed_add=-1., fixed_on=1., fixed_no=3.)
    for x in (a,b):
        validate(x, [-1.,1.,2.,4.])
    out = counts([a,b])
    assert out["tie"] == 2 and out["fixed_tie"] == out["fixed_negative"] == 1
