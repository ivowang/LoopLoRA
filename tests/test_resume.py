import pytest

from looplora.run import read_pending_stage, write_weights


def test_pending_stage_is_usable_only_for_the_next_compatible_stage(tmp_path):
    path = tmp_path / "trained.pt"
    protocol = {"config": {"rank": 8}, "evaluation": {"dataset": "trace"}}
    assert read_pending_stage(path, 0, **protocol) is None
    state = {**protocol, "done": 1, "bank": {"example": 12}}
    write_weights(path, state)
    assert read_pending_stage(path, 0, **protocol) == state
    assert read_pending_stage(path, 1, **protocol) is None
    with pytest.raises(ValueError, match="configuration"):
        read_pending_stage(path, 0, config={"rank": 4}, evaluation=protocol["evaluation"])
