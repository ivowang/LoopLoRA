from copy import deepcopy
import fcntl
from importlib import import_module
import os

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.adapters import Basis
from looplora.deferred import matching_settings
from looplora.inflora_layer import InfLoRALinear
from looplora.inflora_residual import ResidualInfLoRALinear
from looplora.run import Config, configuration_settings, read_frozen_reference, write_json
from looplora.training import METHODS, make_adapter
from looplora.vllm_backend import projection_state, copy_loop_factors


@pytest.mark.parametrize("method", ["inflora", "inflora_residual"])
def test_worker_projection_keeps_shared_updates_and_phase_specific_residuals(method):
    step = 1
    base = nn.Linear(5, 4, bias=False)
    layer = (ResidualInfLoRALinear(deepcopy(base), 4, lambda: step)
             if method == "inflora_residual" else InfLoRALinear(deepcopy(base)))
    for task in range(2):
        layer.start_task(torch.eye(5)[2:])
        with torch.no_grad():
            layer.output_factor.fill_(.1 * (task + 1))
        if method == "inflora_residual":
            layer.start_residual(torch.eye(4)[:, :2], torch.eye(3)[:, :2])
            with torch.no_grad():
                layer.residual_coefficients.copy_(torch.arange(8).reshape(4, 2) / (task + 1))
        layer.finish_task()
    state = layer.export()
    input_factors = torch.ones(5, 6, 5)
    output_factors = torch.ones(5, 4, 6)
    shared, corrections = projection_state(base.weight, state, METHODS[method], Basis("static", 4), 5)
    copy_loop_factors(input_factors, output_factors, corrections)
    x = torch.randn(3, 5)
    for step in range(1, 6):
        a, b = input_factors[step - 1], output_factors[step - 1]
        replayed = F.linear(x, shared) + F.linear(F.linear(x, a), b)
        torch.testing.assert_close(replayed, layer(x))
    assert torch.count_nonzero(input_factors[-1]) == 0
    copy_loop_factors(input_factors, output_factors, (None,) * 5)
    assert not torch.count_nonzero(input_factors) and not torch.count_nonzero(output_factors)


def test_backend_settings_can_replay_a_legacy_training_checkpoint():
    old = Config("manifest.json", "reference", "order1", method="inflora", deferred_evaluation=True,
                 frozen_reference="reference.json")
    new = Config("manifest.json", "replay", "order1", method="inflora", deferred_evaluation=True,
                 frozen_reference="new-reference.json", eval_backend="vllm", vllm_max_num_seqs=96,
                 full_task_grid=True)
    new.validate()
    old_settings, new_settings = configuration_settings(old), configuration_settings(new)
    assert "eval_backend" not in old_settings
    assert new_settings["eval_backend"] == "vllm"
    assert matching_settings(old_settings, new_settings)
    new_settings["rank"] += 1
    assert not matching_settings(old_settings, new_settings)


@pytest.mark.parametrize(("method_name", "gamma", "rank"), [
    ("looplora_spectral", 1., 4), ("looplora_spectral", .25, 16),
    ("looplora_spectral_gain", 1., 16), ("looplora_spectral_learned", 1., 16),
])
def test_worker_packs_committed_spectral_factors_per_loop(method_name, gamma, rank):
    from looplora.vllm_backend import loop_correction_rank

    method = METHODS[method_name]
    config = Config("manifest.json", "replay", "order1", method=method_name, continuation="zero",
                    spectral_gamma=gamma)
    base = nn.Linear(8, 8, bias=False)
    basis = Basis("independent", 4, continuation="zero")
    part = make_adapter(base, method, basis, lambda: 1).parts["all"]
    for task in range(2):
        part.start_task(8)
        part.begin_spectral()
        with torch.no_grad():
            part.active.a.copy_(torch.eye(8).roll(task, dims=1))
            part.active.b.copy_(torch.eye(8))
            part.active.sigma.copy_(torch.arange(8, 0, -1) / (task + 1))
            logits = part.active.route_logits
            if logits is not None:
                logits.copy_(torch.arange(logits.numel()).reshape_as(logits).float().sin())
        part.finish_task(gamma=gamma)
    assert loop_correction_rank(config, tasks=2) == rank
    assert loop_correction_rank(config, tasks=8) == 4 * rank
    assert loop_correction_rank(config, tasks=0) == 0
    shared, corrections = projection_state(base.weight, {"all": part.export()}, method, basis, 5)
    down = torch.zeros(5, rank, 8)
    up = torch.zeros(5, 8, rank)
    copy_loop_factors(down, up, corrections)
    x = torch.arange(1, 9, dtype=torch.float32).reshape(1, 8)
    for index in range(5):
        replayed = F.linear(x, shared) + F.linear(F.linear(x, down[index]), up[index])
        torch.testing.assert_close(replayed, base(x) + part(x, index + 1))
    assert corrections[-1] is None
    assert [a.shape[0] for a, _ in corrections[:4]] == [rank] * 4


def test_frozen_references_require_the_same_backend(tmp_path):
    path = tmp_path / "frozen.json"
    protocol = {"depths": [2, 4]}
    payload = {"meta": {"evaluation": protocol}, "scores": {"0": {"2": {}, "4": {}}}}
    write_json(path, payload)
    assert read_frozen_reference(path, protocol) == payload["scores"]["0"]
    with pytest.raises(ValueError, match="vLLM|vllm"):
        read_frozen_reference(path, protocol, backend="vllm")
    payload["meta"]["evaluator"] = {"backend": "vllm"}
    write_json(path, payload)
    with pytest.raises(ValueError, match="transformers"):
        read_frozen_reference(path, protocol)
    assert read_frozen_reference(path, protocol, backend="vllm") == payload["scores"]["0"]


def test_formal_scheduler_selects_numeric_idle_gpu_ids(monkeypatch):
    runner = import_module("experiments.trace-inflora-residual-vllm-seed11.runner")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "0, 100, 10\n3, 0, 0\n")
    assert list(runner.idle_gpus()) == [3]


def test_formal_scheduler_detects_an_existing_trainer(tmp_path):
    runner = import_module("experiments.trace-inflora-residual-vllm-seed11.runner")
    job = runner.Job("training", ("python", "-m", "looplora.run"), tmp_path / "train.log")
    assert runner.is_training(job)
    assert not runner.training_is_locked(job)
    with (tmp_path / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert runner.training_is_locked(job)
    assert not runner.training_is_locked(job)


def test_formal_scheduler_reserves_a_gpu_for_an_inherited_evaluator_lock(tmp_path):
    runner = import_module("experiments.trace-inflora-residual-vllm-seed11.runner")
    job = runner.Job("evaluation", ("python", "-m", "looplora.deferred"), tmp_path / "evaluate.log")
    assert not runner.job_is_locked(job)
    with runner.gpu_lock_path(job).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inherited = os.dup(lock.fileno())
    try:
        assert runner.job_is_locked(job)
    finally:
        os.close(inherited)
    assert not runner.job_is_locked(job)
