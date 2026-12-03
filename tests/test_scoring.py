import pytest


@pytest.mark.parametrize("task", ["snli", "trec"])
def test_pilot_accuracy_uses_a_single_label(task):
    from looplora.scoring import score_task

    records = [{"target": "HUM"}, {"target": "ENTY"}, {"target": "LOC"}]
    assert score_task(task, [" hum\n", "ENTY, because…", "HUM"], records) == pytest.approx(1 / 3)


def test_scoring_requires_prediction_and_reference_counts_to_match():
    from looplora.scoring import score_task

    with pytest.raises(ValueError, match="predictions"):
        score_task("snli", [], [{"target": "contradiction"}])


@pytest.mark.parametrize("task, label", [("C-STANCE", "A"), ("FOMC", "B"), ("NumGLUE-cm", "0.55"), ("NumGLUE-ds", "42")])
def test_trace_exact_match_accuracy_preserves_case_and_format(task, label):
    from looplora.scoring import score_task

    assert score_task(task, [label, f" {label}", f"{label}\n"], [{"target": label}] * 3) == pytest.approx(1 / 3)


def test_scienceqa_scores_the_first_choice_character():
    from looplora.scoring import score_task

    records = [{"target": "A\nReason"}, {"target": "B\nReason"}, {"target": "C\nReason"}]
    assert score_task("ScienceQA", ["A\nA different reason", "", " C\nLeading blank"], records) == pytest.approx(1 / 3)


def test_py150_expands_placeholders_before_normalized_fuzzywuzzy_ratio():
    from looplora.scoring import score_task

    records = [{"target": "x = 0; y = 'cat'"}, {"target": "abc"}, {"target": "spoof"}]
    predictions = ["x = <NUM_LIT>; y = '<STR_LIT:cat>'", "abx", "<STR_LIT>"]
    assert score_task("Py150", predictions, records) == pytest.approx((1 + 0.67) / 3)


def test_meetingbank_uses_trace_rouge_l_and_counts_empty_outputs():
    from looplora.scoring import score_task

    records = [{"target": "alpha beta alpha."}, {"target": "not empty"}]
    assert score_task("MeetingBank", ["alpha gamma alpha.", ""], records) == pytest.approx(0.25)


def test_20minuten_sari_13a_matches_upstream_with_repeated_ngrams():
    from looplora.scoring import score_task

    records = [{"prompt": "Das Tier war sehr sehr klein.", "target": "Das Tier war sehr klein."}]
    assert score_task("20Minuten", ["Das Tier war klein."], records) == pytest.approx(0.43686868686868685)


def test_long15_normalizes_punctuation_and_whitespace_like_olora():
    from looplora.scoring import score_task

    records = [{"target": "Entertainment & Music"}, {"target": "Health"}, {"target": "Politics & Government"}]
    predictions = [" Entertainment,  & Music! ", "The Health", ""]
    assert score_task("yahoo", predictions, records) == pytest.approx(1 / 3)
