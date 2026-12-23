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



def test_cache_proof_requires_two_valid_prefixes():
    from experiments.working_memory.evaluate import verify_cached
    with pytest.raises(ValueError):
        verify_cached([])
    with pytest.raises(ValueError):
        verify_cached([True])
    with pytest.raises(ValueError):
        verify_cached([True, False, False])
    assert verify_cached([True, True]) == 2


def test_loaded_weight_hash_tracks_qv_but_not_key():
    from types import SimpleNamespace
    import torch
    from experiments.working_memory.integrity import worker_weights, tensor_hash
    qkv = torch.randn(8, 3, dtype=torch.bfloat16)
    layer = SimpleNamespace(self_attn=SimpleNamespace(qkv_proj=SimpleNamespace(weight=qkv), q_size=4, kv_size=2))
    runner = SimpleNamespace(get_model=lambda: SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    expected = {"core.0.q_proj": tensor_hash(qkv[:4]), "core.0.v_proj": tensor_hash(qkv[-2:])}
    assert worker_weights(runner, "ouro") == expected
    qkv[4] = 0.
    assert worker_weights(runner, "ouro") == expected
    qkv[-1] = 0.
    assert worker_weights(runner, "ouro") != expected


def test_modified_checkpoint_or_probes_cannot_pass_whole_run_validation():
    from experiments.working_memory.audit import verify_binding
    expected = {"stage": 1, "training_signature": "train", "checkpoint_sha256": "weight",
                "inference_sources": {"evaluate": "new"}, "features_sha256": "f"}
    marker = {"binding": expected, "verified_qv": 2}
    verify_binding(marker, expected, 2)
    for key in ("checkpoint_sha256", "inference_sources", "features_sha256"):
        with pytest.raises(ValueError):
            verify_binding(marker, expected | {key: "different"}, 2)
    with pytest.raises(ValueError):
        verify_binding(marker, expected, 4)


def test_rank_alignment_detects_effect_when_greedy_token_is_unchanged():
    expected = {"zero": [[5, 6, 7]] * 4, "nonzero": [[5, 7, 6]] * 4}
    actual = {"zero": [5] * 4, "nonzero": [5] * 4}
    stats = verify_probe(expected, actual, expected)
    assert stats["greedy_changed"] == 0 and stats["changed"] == 4 and stats["rank_delta_cosine"] > .99
    with pytest.raises(ValueError):
        verify_probe(expected, actual, {k: expected["zero"] for k in actual})
    with pytest.raises(ValueError):
        verify_probe(expected, actual, {"zero": expected["nonzero"], "nonzero": expected["zero"]})
