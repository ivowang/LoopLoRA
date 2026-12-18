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
