from copy import deepcopy
from importlib import import_module
import json

import pytest


preflight = import_module("experiments.trace-eight-inference-depths-seed11.preflight")


@pytest.fixture
def inflora_proof():
    archive_name, _ = preflight.ARCHIVES["inflora"]
    archive = json.loads((preflight.EXPERIMENTS / archive_name / "artifacts.json").read_text())
    identity = {
        "manifest_sha256": archive["data_manifest_sha256"],
        "source_sha256": "a" * 64,
        "formal_config_sha256": "b" * 64,
    }
    _, provenance = preflight.archived_source("inflora", identity["manifest_sha256"])
    metrics = {
        "rank_capacity_per_projection": 0,
        "vllm_loop_count": 8,
        "transformers_reference_sdpa_kernel": "MATH",
        "prompt_count": 4,
        "target_count": 12,
        "prompt_tokens_sha256": "d" * 64,
        "hf_max_logprob_errors": {"first": 0.21, "last": 0.4, "reloaded": 0.4},
        "reload_max_logprob_error": 0.0,
        "different_stage_max_logprob_change": 12.0,
        "shared_projection_change_counts": {"first": 48, "last": 48, "reloaded": 48},
        "shared_projection_tensor_audit": "exact_fold_bits",
    }
    proof = identity | provenance | metrics | {"method": "inflora", "depth": 8, "rank": 8, "status": "passed"}
    float32 = deepcopy(proof)
    float32.update(dtype="float32", triton_float32_precision="ieee", tf32=False)
    float32["hf_max_logprob_errors"] = {"first": 0.008, "last": 0.014, "reloaded": 0.014}
    return proof, float32, identity


def test_original_bfloat16_receipt_passes(inflora_proof):
    proof, _, identity = inflora_proof
    del proof["shared_projection_tensor_audit"]
    preflight.validate_proof(proof, "inflora", 8, identity)


def test_float32_control_resolves_bfloat16_threshold_failure(inflora_proof):
    proof, float32, identity = inflora_proof
    proof["hf_max_logprob_errors"]["first"] = 1.01
    with pytest.raises(ValueError):
        preflight.validate_proof(proof, "inflora", 8, identity)

    proof["float32_reference"] = float32
    preflight.validate_proof(proof, "inflora", 8, identity)


@pytest.mark.parametrize(("field", "wrong_value"), [
    ("depth", 7),
    ("prompt_tokens_sha256", "e" * 64),
    ("triton_float32_precision", "tf32"),
    ("tf32", True),
    ("shared_projection_tensor_audit", "different_from_frozen"),
    ("formal_config_sha256", "c" * 64),
    ("hf_max_logprob_errors", {"first": 0.051, "last": 0.001, "reloaded": 0.001}),
])
def test_float32_reference_is_bound_to_protocol_and_precision(inflora_proof, field, wrong_value):
    proof, float32, identity = inflora_proof
    proof["hf_max_logprob_errors"]["first"] = 1.01
    float32[field] = wrong_value
    proof["float32_reference"] = float32
    with pytest.raises(ValueError):
        preflight.validate_proof(proof, "inflora", 8, identity)


def test_float32_control_does_not_override_bfloat16_reload_failure(inflora_proof):
    proof, float32, identity = inflora_proof
    proof["hf_max_logprob_errors"]["first"] = 1.01
    proof["reload_max_logprob_error"] = 0.06
    proof["float32_reference"] = float32
    with pytest.raises(ValueError):
        preflight.validate_proof(proof, "inflora", 8, identity)


def test_float32_control_requires_the_bfloat16_static_weight_audit(inflora_proof):
    proof, float32, identity = inflora_proof
    proof["hf_max_logprob_errors"]["first"] = 1.01
    del proof["shared_projection_tensor_audit"]
    proof["float32_reference"] = float32
    with pytest.raises(ValueError):
        preflight.validate_proof(proof, "inflora", 8, identity)
