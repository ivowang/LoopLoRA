import copy
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def preflight():
    return import_module("experiments.trace-native-ce-seed11.storage_preflight")


def checkpoint(prompt=False):
    config = {"run_dir": "/original", "seed": 11, "train_depth": 3}
    headers = {"identity": {"config": {"training": config}}} if prompt else {"config": config}
    return {**headers, "done": 1, "bank": {"params": [torch.tensor([1., -0.]), 3]},
            "steps": {"1": {"loss": 1., "peak_bytes": 42, "seconds": 15.,
                            "calibration": {"seconds": 40., "trace_sum": 0.5},
                            "calibration_seconds": 41., "trainable_parameters": 1234}}}


@pytest.mark.parametrize("prompt", [False, True])
def test_exact_storage_replay_ignores_only_the_run_directory_and_timing(prompt):
    m = preflight()
    reference = checkpoint(prompt)
    trial = copy.deepcopy(reference)
    config = trial["identity"]["config"]["training"] if prompt else trial["config"]
    config["run_dir"] = "/trial"
    step = trial["steps"]["1"]
    step.update(peak_bytes=99, seconds=87., calibration_seconds=48.)
    step["calibration"]["seconds"] = 47.
    expected = m.checkpoint_digest(reference, "/original", 1)
    assert m.checkpoint_digest(trial, "/trial", 1) == expected
    with pytest.raises(ValueError):
        m.checkpoint_digest(trial, "/elsewhere", 1)
    with pytest.raises(ValueError):
        m.checkpoint_digest(trial, "/trial", 2)
    for key in ["loss", "trainable_parameters"]:
        old = step[key]
        step[key] += 1
        assert m.checkpoint_digest(trial, "/trial", 1) != expected
        step[key] = old
    step["calibration"]["trace_sum"] = .4
    assert m.checkpoint_digest(trial, "/trial", 1) != expected
    step["calibration"]["trace_sum"] = .5
    config["seed"] = 12
    assert m.checkpoint_digest(trial, "/trial", 1) != expected
    config["seed"] = 11
    trial["bank"]["params"][0][1] = 0.
    assert m.checkpoint_digest(trial, "/trial", 1) != expected
    assert trial["steps"]["1"]["seconds"] == 87.
    assert config["run_dir"] == "/trial"


def test_timing_and_directory_named_parameters_in_the_bank_are_still_checked():
    m = preflight()
    ref = checkpoint()
    changed = copy.deepcopy(ref)
    changed["bank"].update(seconds=2, run_dir="/trial")
    assert m.checkpoint_digest(ref, "/original", 1) != m.checkpoint_digest(changed, "/original", 1)


def test_long_sequence_gradient_records_require_every_trainable_parameter():
    m = preflight()
    a, b = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    args = [("a", a), ("b", b)]
    b.grad = torch.ones_like(b)
    with pytest.raises(ValueError):
        m.gradient_records(args)
    a.grad = torch.zeros_like(a)  # B is zero at initialization, so a zero gradient in A is legitimate.
    result = m.gradient_records(args)
    assert set(result) == {"a", "b"} and result["a"]["sha256"] != result["b"]["sha256"]
    b.grad.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        m.gradient_records(args)


def test_memory_stress_selects_most_supervised_positions_within_actual_microbatches():
    m = preflight()
    cfg = SimpleNamespace(seed=11, epochs=1, effective_batch=4, micro_batch=2, microbatch_tokens=20)
    examples = [SimpleNamespace(ids=[1] * l, target_ids=[2] * n) for l, n in [(7, 1), (8, 5), (9, 5), (13, 3)]]
    batch, proof = m.heaviest_targets(examples, cfg, 5, 0)
    assert batch == examples[:2] and proof["target_tokens"] == 6 and proof["effective_tokens"] == 14
    batch, proof = m.heaviest_targets(examples, cfg, 5, 4)
    assert batch == [examples[1]] and proof["target_tokens"] == 5 and proof["effective_tokens"] == 14


def test_committed_gpu_replay_is_linked_to_both_reference_studies_and_all_32_stages():
    m = preflight()
    study = Path(m.__file__).parent
    proof = json.loads((study / "preflight/inkling-single-receipt.json").read_bytes())
    dual = study.parent / "inkling-mini-trace-crg-seed11/report"
    assert proof["status"] == "passed"
    identity = proof["provenance"]
    for file in ("packed_experts.py", "inkling_storage.py", "storage_preflight.py"):
        assert identity["files"][file] == m.dataset_hash(study / file)
    assert proof["weights"]["state_sha256"] == identity["official_state"] == m.inkling_storage.STATE_SHA256
    assert (proof["weights"]["checked"], proof["weights"]["expanded"]) == (693, 40)
    assert set(proof["methods"]) == {f"{bench}/{arm}" for bench in ("trace", "crg") for arm in m.BASE.ARMS}
    for bench, receipt, preparation in [
        ("trace", study / "preflight/inkling-receipt.json", study / "preflight/inkling-preparation.json"),
        ("crg", dual / "preflight-receipt.json", dual / "preparation.json"),
    ]:
        study_proof = json.loads(receipt.read_bytes())
        assert identity["studies"][bench] == {"preflight": m.dataset_hash(receipt),
                                             "preparation": m.dataset_hash(preparation),
                                             "source": study_proof["source_sha256"]}
        for arm in m.BASE.ARMS:
            trial = proof["methods"][f"{bench}/{arm}"]
            assert 0 < trial["peak_bytes"] < 40 * 2**30
            stages = trial["stages"]
            assert set(stages) == {"1", "2"}
            assert {s: r["reference"] for s, r in stages.items()} == study_proof["methods"][arm][bench]["checkpoints"]
            for r in stages.values():
                assert len(bytes.fromhex(r["content"])) == len(bytes.fromhex(r["replay"])) == 32
        if bench == "trace":
            assert m.without_runtime(proof["long_sequences"]) == m.without_runtime(study_proof["long_sequences"])
    detail = proof["single_gpu_diagnostics"]
    assert (len(detail["gradients"]), len(detail["prompt_gradients"]), len(detail["sketches"])) == (48, 3, 24)
    assert {k: v["target_tokens"] for k, v in proof["scienceqa"].items()} == {"ours-rank32": 1781, "hide-prompt": 1707}
