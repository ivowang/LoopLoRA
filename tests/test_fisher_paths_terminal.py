"""The common-engine retest uses all final checkpoints and never substitutes for the original result."""

from importlib import import_module
import pytest

terminal = import_module("experiments.fisher-paths-seed11.terminal")


def test_terminal_uses_same_gpu_pool_and_prioritizes_complete_trajectories():
    for model, bench in terminal.results.GROUPS:
        job = terminal.job(model, bench)
        assert job.cards == 1 and job.log.is_relative_to(terminal.ROOT)
        assert job.inputs == tuple(terminal.evaluation.report(model, bench, a) for a in terminal.runner.ARMS)
        assert job.config.is_relative_to(terminal.runner.ROOT)
        for path in job.outputs:
            assert path.is_relative_to(terminal.ROOT)


def test_reversed_sequences_use_distinct_engines_and_paths():
    assert terminal.PASSES == {"forward": terminal.ORDER, "reverse": terminal.ORDER[::-1]}
    jobs = []
    for pair in terminal.results.GROUPS:
        for key in terminal.PASSES:
            job = terminal.job(*pair, key)
            assert job.command[-2:] == ("--pass-name", key)
            assert job.log.parent.name == key and job.cards == 1
            jobs.append(job)
    for field in ("command", "outputs", "log", "lease"):
        assert len({getattr(j, field) for j in jobs}) == 8


def test_common_engine_requires_unique_unchanged_checkpoint_weights():
    digests = {a: str(i) * 64 for i, a in enumerate(terminal.ORDER)}
    states = {a: dict(checkpoint=v, before=v, after=v) for a, v in digests.items()}
    terminal.check_weights(digests, states)
    a, b = terminal.ORDER[:2]
    for changed in ({"after": "x" * 64}, {"checkpoint": digests[b]}, {"before": digests[b], "after": digests[b]}):
        with pytest.raises(ValueError):
            terminal.check_weights(digests, states | {a: states[a] | changed})
    states.pop(a)
    with pytest.raises(ValueError):
        terminal.check_weights(digests, states)


def test_retests_reject_different_deployed_weights_across_engines():
    digests = {a: str(i) * 64 for i, a in enumerate(terminal.ORDER)}
    states = {a: dict(checkpoint=v, before=v, after=v) for a, v in digests.items()}
    valid = {
        k: {
            "arms": states,
            "order": list(order),
            "model": "ouro",
            "bench": "trace",
            "gpu": 1,
            "code": terminal.code(),
            "protocol": {},
            "evaluator": {},
        }
        for k, order in terminal.PASSES.items()
    }
    args = ("ouro", "trace", {"evaluation": {}, "evaluator": {}}, digests)
    terminal.verify_engines(*args, valid)
    arm = terminal.ORDER[1]
    altered = states | {arm: states[arm] | {"before": "c" * 64, "after": "c" * 64}}
    for change in ({"arms": altered}, {"order": list(terminal.ORDER)}, {"gpu": 4}, {"bench": "crg"}):
        with pytest.raises(ValueError):
            terminal.verify_engines(*args, valid | {"reverse": valid["reverse"] | change})
    with pytest.raises(ValueError):
        terminal.verify_engines(*args, {"forward": valid["forward"]})


def test_retest_differences_count_each_example_once():
    examples = [{"id": i} for i in range(2)]
    a, b, c = [
        dict(id=0, prediction=x, correct=good, finish_reason="stop")
        for x, good in (("1", True), ("no", False), ("bad", False))
    ]
    other = dict(a, id=1)
    row = terminal.differences(
        "x", examples, {"official": [a, other], "forward": [b, other], "reverse": [c, other]}
    )
    assert row["forward"]["score_down"] == row["reverse"]["score_down"] == 1
    assert row["between"]["score_down"] == 0
    assert row["between"]["score_same"] == 2 and row["between"]["text"] == 1
    data = terminal.account({"x": row["between"]})
    terminal.verify_changes(data, {"x": 2})
    with pytest.raises(ValueError):
        terminal.verify_changes(terminal.account({"x": row["between"] | {"correct_to_wrong": 1}}), {"x": 2})
    with pytest.raises(ValueError):
        terminal.differences("x", examples, {"official": [a, other], "forward": [b, other], "reverse": [other, c]})


def test_terminal_reconstruction_checks_journal_and_changes():
    row = {"x": {"score": 0.25, "count": 4}}
    data = {
        "scores": row,
        "official": 0.5,
        "repeat": 0.25,
        "changes": {"x": {"text": 3, "finish": 1, "count": 4, "score_up": 1, "score_down": 2, "score_same": 1}},
    }
    data["totals"] = data["changes"]["x"]
    h = terminal.results.file_hash({"3": row})
    terminal.verify_row(data, 3, h, {"x": 4}, 0.5)
    for bad in ({"repeat": 0.5}, {"totals": {}}, {"official": 0.25}, {"scores": {"x": {"score": 0.2, "count": 4}}}):
        with pytest.raises(ValueError):
            terminal.verify_row(data | bad, 3, h, {"x": 4}, 0.5)
    with pytest.raises(ValueError):
        terminal.verify_row(data, 3, h, {"x": 2}, 0.5)
    impossible = data["totals"] | {"text": 2}
    with pytest.raises(ValueError):
        terminal.verify_row(data | {"totals": impossible, "changes": {"x": impossible}}, 3, h, {"x": 4}, 0.5)


def test_crg_pairwise_switches_must_fit_the_same_three_sets_of_answers():
    def pair(up, down):
        return dict(score_up=up, score_down=down, wrong_to_correct=up, correct_to_wrong=down)

    changed = pair(1, 1)
    all_changed = {k: changed for k in ("forward", "reverse", "between")}
    terminal.verify_switches(3, (1, 1, 1), all_changed)
    terminal.verify_switches(2, (1, 1, 1), all_changed | {"between": pair(0, 0)})
    terminal.verify_switches(2, (2, 1, 0), {"forward": pair(0, 1), "reverse": pair(0, 2), "between": pair(0, 1)})
    for scores in ((1, 1, 1), (2, 2, 2), (1, 2, 1)):
        with pytest.raises(ValueError):
            terminal.verify_switches(2, scores, all_changed)
    with pytest.raises(ValueError):
        terminal.verify_switches(3, (1, 1, 1), all_changed | {"forward": {"score_up": 1, "score_down": 1}})


def test_three_repeated_binary_finish_reasons():
    terminal.verify_distances("finish", [2, 1, 1], 2)
    terminal.verify_distances("text", [1, 1, 1], 1)
    for values in ([1, 1, 1], [2, 2, 2], [0, 1, 0]):
        with pytest.raises(ValueError):
            terminal.verify_distances("finish", values, 2)
