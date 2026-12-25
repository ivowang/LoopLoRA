from itertools import product

import pytest

from looplora.crg_scoring import score_crg_example
import json


def test_distance_for_all_legal_moves_uses_the_real_pouring_dynamics():
    from experiments.long_training_retention.jug_actions import distance, advance

    c = (3, 5, 7)
    assert advance(c, (0, 5, 0), "pour B->A") == (3, 2, 0)
    assert advance(c, (0, 5, 0), "pour B->C") == (0, 0, 5)
    assert distance(c, 2, (0, 0, 0)) == 2
    assert distance(c, 2, (3, 2, 0)) == 0
    with pytest.raises(ValueError):
        advance(c, (0, 5, 0), "pour B->B")


def test_identify_first_action_after_which_actual_plan_is_too_short():
    from experiments.long_training_retention.jug_actions import first_failure

    spec = dict(jug_capacities=[3, 5, 7], target=2, min_moves=2)
    assert first_failure(spec, ["fill B"]) == 0
    assert first_failure(spec, ["fill A", "pour A->C"]) == 1
    assert first_failure(spec, ["fill B", "pour B->C"]) == 2
    assert first_failure(spec, ["fill B", "pour B->A"]) == -1
    assert first_failure(spec, ["fill A", "empty A", "fill B", "pour B->A"]) == -1
    assert first_failure(spec, ["fill B", "pour B->A", "empty B"]) == 3
    with pytest.raises(ValueError):
        first_failure(dict(spec, min_moves=3), ["fill B", "pour B->A"])


def test_all_short_action_sequences_match_native_success_condition():
    from experiments.long_training_retention.jug_actions import first_failure, ACTIONS

    spec = dict(jug_capacities=[3, 5, 7], target=2, min_moves=2)
    assert len(set(ACTIONS)) == 12
    for moves in product(ACTIONS, repeat=3):
        valid, correct = score_crg_example("jugs", json.dumps(moves), {"metadata": {"puzzle": spec}})
        assert valid and correct == (first_failure(spec, moves) == -1)


def test_reproduce_inkling_discordant_pairs_and_four_move_partition():
    from experiments.long_training_retention.jug_actions import summaries, read_csv, OUTPUT

    rows = summaries(read_csv(OUTPUT / "jugs-items.csv"))

    def pair(distance, left, right):
        return next(
            r
            for r in rows
            if (r["tag"], r["min_moves"], r["left"], r["right"]) == ("inkling-crg", distance, left, right)
        )

    a = pair("all", "M", "P")
    assert [a[v] for v in ("n", "left_wins", "right_wins", "short", "first", "second", "third", "rest")] == [
        256,
        56,
        28,
        5,
        11,
        2,
        10,
        0,
    ]
    assert pair(4, "M", "P")["gap"] == 21
    assert pair("all", "A", "P")["gap"] == 2


def test_valid_alternatives_are_separate_from_reference_and_format_changes():
    from experiments.long_training_retention.jug_actions import read_csv, OUTPUT

    rows = read_csv(OUTPUT / "jugs-items.csv")
    for tag, correct, other, shortest in [("ouro-crg", 96, 14, 7), ("inkling-crg", 86, 12, 5)]:
        right = [r for r in rows if r["tag"] == tag and int(r["A"]) == -1]
        distinct = [r for r in right if not int(r["A_matches"])]
        assert len(right) == correct and len(distinct) == other
        assert sum(int(r["A_length"]) == int(r["min_moves"]) for r in distinct) == shortest
