import pytest


def _score(task, prediction, target="unrelated stored target", **metadata):
    from looplora.crg_scoring import score_crg_example

    return score_crg_example(task, prediction, {"id": "example", "prompt": "Question", "target": target, "metadata": metadata})


def test_crg_task_order():
    from looplora.crg_scoring import CRG_TASKS

    assert CRG_TASKS == (
        "base_conversion",
        "binary_alternation",
        "binary_matrix",
        "caesar_cipher",
        "cryptarithm",
        "isomorphic_strings",
        "jugs",
        "rotate_matrix",
        "string_manipulation",
        "ab",
    )


@pytest.mark.parametrize(
    "prediction,result",
    [
        (" \n00a\t", (True, True)),
        ("b", (True, False)),
        ("g", (False, False)),
        ("A", (False, False)),
        ("0xa", (False, False)),
        ("The answer is a", (False, False)),
    ],
)
def test_base_conversion_validates_the_target_radix(prediction, result):
    assert _score("base_conversion", prediction, source_repr="1010", source_base=2, target_base=16) == result


@pytest.mark.parametrize("prediction,result", [("0", (True, True)), ("00", (True, True)), ("", (False, False))])
@pytest.mark.parametrize("source_repr", ["", "0"])
def test_base_conversion_explicit_zero(prediction, result, source_repr):
    assert _score(
        "base_conversion", prediction, source_repr=source_repr, source_base=7, target_base=3, decimal_value=0
    ) == result


def test_base_conversion_does_not_assume_any_blank_source_is_zero():
    with pytest.raises(ValueError):
        _score("base_conversion", "0", source_repr="", source_base=7, target_base=3, decimal_value=1)


@pytest.mark.parametrize(
    "bits,prediction,result",
    [
        ("1100", "1", (True, True)),
        ("1100", "2", (True, False)),
        ("1100", "1e0", (False, False)),
        ("11011", "-1", (True, True)),
        ("10101", "0", (True, True)),
        ("11001", "1\n0", (False, False)),
    ],
)
def test_binary_alternation_scores_minimum_swaps(bits, prediction, result):
    assert _score("binary_alternation", prediction, string=bits) == result


@pytest.mark.parametrize(
    "prediction,result",
    [
        ("0 1\n1 2", (True, True)),
        ("[[0, 1], [1, 2]]", (True, True)),
        ("0\t1\r\n1 2\n", (True, True)),
        ("0 1\n1 1", (True, False)),
        ("0 1 1 2", (False, False)),
        ("[[0, 1], [2]]", (False, False)),
        ("[[false, 1], [1, 2]]", (False, False)),
        ("[[0.0, 1], [1, 2]]", (False, False)),
        ("[(0, 1), (1, 2)]", (False, False)),
        ("[" * 1500 + "]" * 1500, (False, False)),
    ],
    ids=[
        "plain", "json", "whitespace", "wrong-distance", "flat", "ragged",
        "boolean", "float", "python-only", "deep-json",
    ],
)
def test_binary_matrix_validates_shape_types_and_distances(prediction, result):
    assert _score("binary_matrix", prediction, matrix=[[0, 1], [1, 1]]) == result


@pytest.mark.parametrize(
    "prediction,result",
    [
        ("HELLO WORLD", (True, True)),
        ("GOOD NIGHT", (True, False)),
        ("HELLO WORLD\nGOOD NIGHT", (False, False)),
        ("HELLO WORLD.", (False, False)),
        ("hello world", (False, False)),
    ],
)
def test_caesar_cipher_checks_the_disclosed_rotation(prediction, result):
    assert _score("caesar_cipher", prediction, cipher_text="KHOOR ZRUOG", rotation=3) == result


@pytest.mark.parametrize(
    "prediction,result",
    [
        ("A=1,B=2,C=3", (True, True)),
        ("C = 9, A=4, B=5", (True, True)),
        ("A=4,B=5,C=8", (True, False)),
        ("A=1,B=1,C=2", (True, False)),
        ("A=1,A=2,B=2,C=3", (False, False)),
        ("A=1,B=2", (False, False)),
        ("A=1,B=2,C=3,D=4", (False, False)),
        ("A=01,B=2,C=3", (False, False)),
        ("A=1,B=2,C=3.0", (False, False)),
    ],
)
def test_cryptarithm_accepts_alternative_assignments_and_enforces_constraints(prediction, result):
    assert _score(
        "cryptarithm", prediction, "A=1,B=2,C=3", words_letters=["AB", "BA"], result_letters="CC"
    ) == result


@pytest.mark.parametrize("allow_leading_zero", [False, True])
def test_cryptarithm_respects_leading_zero_rule(allow_leading_zero):
    assert _score(
        "cryptarithm", "A=0,B=2,C=4,D=9,E=3", words_letters=["ABC", "BDD"], result_letters="EBE",
        allow_leading_zero=allow_leading_zero,
    ) == (True, allow_leading_zero)


@pytest.mark.parametrize(
    "words,prediction,result",
    [
        (["egg", "add"], "True", (True, True)),
        (["egg", "add"], "False", (True, False)),
        (["ab", "cc"], "False", (True, True)),
        (["foo", "bar"], "False", (True, True)),
        (["a", "ab"], "False", (True, True)),
        (["egg", "add"], "True, they are", (False, False)),
    ],
)
def test_isomorphic_strings_requires_a_bijection(words, prediction, result):
    assert _score("isomorphic_strings", prediction, words=words) == result


@pytest.mark.parametrize(
    "prediction,result",
    [
        ('["fill A","pour A->B"]', (True, True)),
        ('["fill A","pour A->B","empty B","pour A->B"]', (True, True)),
        ('["empty B","fill A","pour A->B"]', (True, True)),
        ('["fill A","pour A->B","empty A"]', (True, False)),
        ('["fill A","pour A->C"]', (True, False)),
        ("[]", (True, False)),
        ('["fill A","pour A->B","fill Z"]', (False, False)),
        ('["fill A later","pour A->B"]', (False, False)),
        ('["fill A","pour A->A","pour A->B"]', (False, False)),
        ('["fill A","pour A->B"] Done', (False, False)),
        ("['fill A','pour A->B']", (False, False)),
        ('{"move":"fill A"}', (False, False)),
        ('["fill A",1]', (False, False)),
    ],
)
def test_jugs_checks_every_move_and_simulates_the_final_state(prediction, result):
    assert _score(
        "jugs", prediction, '["fill A","pour A->B"]', puzzle={"jug_capacities": [5, 3, 9], "target": 2}
    ) == result


@pytest.mark.parametrize(
    "prediction,result",
    [
        ("3 1\n4 2", (True, True)),
        ("[[3, 1], [4, 2]]", (True, True)),
        ("2 4\n1 3", (True, False)),
        ("3 1\n4 2\n5 6", (False, False)),
    ],
)
def test_rotate_matrix_uses_clockwise_quarter_turns(prediction, result):
    assert _score("rotate_matrix", prediction, matrix=[[1, 2], [3, 4]], num_rotations=5) == result


def test_string_manipulation_applies_the_first_applicable_rule():
    rules = [
        "If the string prefix is 'ab', replace it with 'ca'.",
        "If the string contains 'abc', replace the first occurrence with 'cab'.",
    ]
    assert _score("string_manipulation", "cac", string="abc", selected_rules=rules) == (True, True)
    assert _score("string_manipulation", "cab", string="abc", selected_rules=rules) == (True, False)


def test_string_manipulation_uses_the_state_before_a_repeat():
    rules = [
        "If the string length is greater than 15, remove the middle character.",
        "If the string contains an even number of 'b's (and at least one 'b'), append 'ab' at the end.",
    ]
    initial = "bcacaaabbababab"
    assert _score("string_manipulation", "bcacaaababababab", string=initial, selected_rules=rules) == (True, True)
    assert _score("string_manipulation", initial, string=initial, selected_rules=rules) == (True, False)


def test_string_manipulation_detects_inconsistent_metadata_step_count():
    rule = "If the string prefix is 'ab', replace it with 'ca'."
    with pytest.raises(ValueError, match="recorded state count"):
        _score("string_manipulation", "cac", string="abc", selected_rules=[rule], states=["abc"])


@pytest.mark.parametrize("prediction,result", [("[]", (True, True)), ("", (False, False)), ("empty", (False, False))])
def test_string_manipulation_requires_an_explicit_empty_result(prediction, result):
    assert _score(
        "string_manipulation", prediction, string="bcabb",
        selected_rules=[
            "If the string suffix is 'bb', delete the last two characters.",
            "If the string contains 'bca', delete the first occurrence entirely.",
        ],
    ) == result


@pytest.mark.parametrize("prediction,result", [("[]", (True, True)), ("A#", (True, False)), ("", (False, False))])
def test_ab_requires_an_explicit_empty_program(prediction, result):
    assert _score("ab", prediction, initial_program=["A#", "B#", "#A", "#B"]) == result


@pytest.mark.parametrize(
    "prediction,result",
    [("#B A# B#", (True, True)), ("#B B# A#", (True, False)), ("#B A# B# #C", (False, False))],
)
def test_ab_preserves_the_order_of_surviving_tokens(prediction, result):
    assert _score("ab", prediction, initial_program=["A#", "#B", "B#"]) == result


@pytest.mark.parametrize("prediction", [None, 0, " " * 20_000 + "a"])
def test_predictions_must_be_bounded_text(prediction):
    assert _score("base_conversion", prediction, source_repr="1010", source_base=2, target_base=16) == (False, False)


def test_unknown_crg_task_raises():
    with pytest.raises(ValueError, match="No CRG scorer"):
        _score("unknown", "12")
