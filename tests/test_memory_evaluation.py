import pytest
from experiments.working_memory.evaluate import verify_rows, verify_probe


def test_stage_identity_and_request_counts():
    ref = {"a": {"count": 3, "ids_sha256": "xyz"}}
    rows = {"a": {"count": 3, "ids_sha256": "xyz", "score": 1.0}}
    routing = {"a": {"requests": 3, "active_tokens": 4, "scheduled_tokens": 8}}
    verify_rows(ref, rows, routing)
    for key in ("count", "ids_sha256", "score"):
        with pytest.raises(ValueError):
            verify_rows(ref, {"a": rows["a"] | {key: 90}}, routing)
    with pytest.raises(ValueError):
        verify_rows(ref, rows, {"a": routing["a"] | {"requests": 2}})


def test_real_backend_canary_requires_control_effect_and_consistent_readouts():
    expected = {"zero": [[5, 6]] * 5, "nonzero": [[3, 4]] * 5}
    actual = {"zero": [5] * 5, "nonzero": [3, 3, 3, 4, 3]}
    assert verify_probe(expected, actual)["changed"] == 5
    with pytest.raises(ValueError):
        verify_probe(expected, actual | {"nonzero": [5] * 5})
    with pytest.raises(ValueError):
        verify_probe(expected, actual | {"nonzero": [89] * 5})

