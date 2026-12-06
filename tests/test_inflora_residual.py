from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from looplora.backends import OuroBackend
from looplora.deferred import evaluate_depth, finalize
from looplora.inflora_layer import InfLoRALinear
from looplora.inflora_residual import ResidualInfLoRALinear, residual_directions
from looplora.run import Config, dataset_hash, run, signature_for_evaluation, write_json


def test_residual_directions_rank_centered_gradient_modes():
    gradients = torch.full((4, 5, 3), 80.)
    gradients[:, 1, 2] += torch.tensor([3., 0., -3., 0.])
    gradients[:, 0, 0] += torch.tensor([0., 1., 0., -1.])
    left, right = residual_directions(gradients, 3)
    torch.testing.assert_close(left.abs(), torch.eye(5)[:, [1, 0]])
    torch.testing.assert_close(right.abs(), torch.eye(3)[:, [2, 0]])
    for tied in (gradients[0].expand_as(gradients), gradients[:, :, :0]):
        empty_left, empty_right = residual_directions(tied, 3)
        assert empty_left.shape == (5, 0)
        assert empty_right.shape == (tied.shape[-1], 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_residual_preserves_shared_output_and_gradient(dtype):
    base = nn.Linear(5, 4, dtype=dtype)
    step = 1
    direct = InfLoRALinear(deepcopy(base))
    residual = ResidualInfLoRALinear(base, 4, lambda: step)
    directions = torch.eye(5)[2:]
    direct.start_task(directions)
    residual.start_task(directions)
    with torch.no_grad():
        direct.output_factor.normal_()
        residual.output_factor.copy_(direct.output_factor)
    shared_parameter = residual.output_factor
    x = torch.randn(3, 5, dtype=dtype)
    reference = direct(x)
    expected, = torch.autograd.grad(reference.float().square().sum(), direct.output_factor)
    probe = residual.start_probe()
    measured = residual(x)
    gradient, probe_gradient = torch.autograd.grad(measured.float().square().sum(),
                                                   (shared_parameter, probe))
    assert torch.equal(reference, measured) and torch.equal(expected, gradient)
    assert torch.equal(probe_gradient[0], gradient)
    assert torch.count_nonzero(probe_gradient[1:]) == 0
    residual.end_probe()
    residual.start_residual(torch.eye(4)[:, :2], torch.eye(3)[:, :2])
    assert residual.output_factor is shared_parameter
    for step in range(1, 5):
        measured = residual(x)
        gradient, = torch.autograd.grad(measured.float().square().sum(), shared_parameter)
        assert torch.equal(reference, measured) and torch.equal(expected, gradient)


def test_recomputed_blocks_keep_their_per_use_probe_gradients():
    cursor = SimpleNamespace(step=1, calls=[])
    layer = ResidualInfLoRALinear(nn.Linear(3, 3, bias=False), 4, lambda: cursor.step)
    layer.start_task(torch.eye(3)[:2])

    class Block(nn.Module):
        def forward(self, state, *, current_ut):
            return state + torch.tanh(layer(state))

    block = Block()
    block.register_forward_pre_hook(OuroBackend._loop_hook(cursor, True), with_kwargs=True)
    probe = layer.start_probe()
    x = torch.tensor([[.1, .2, -.1], [.6, -.4, .2]])

    def gradients(recompute):
        state = x
        for loop in range(4):
            forward = partial(block, current_ut=loop)
            state = checkpoint(forward, state, use_reentrant=False) if recompute else forward(state)
            if loop == 1:
                shallow = state.square().mean()
        return torch.autograd.grad(state.square().mean() + .2 * shallow, probe)[0]

    eager = gradients(recompute=False)
    assert eager.flatten(1).norm(dim=1).min() > 0
    torch.testing.assert_close(gradients(recompute=True), eager, rtol=0., atol=0.)


def test_residual_is_rank_bounded_and_replays_frozen_history():
    base = nn.Linear(5, 4)
    step = 1
    direct = InfLoRALinear(deepcopy(base))
    directions = torch.eye(5)[2:]
    direct.start_task(directions)
    with torch.no_grad():
        direct.output_factor.normal_(std=.1)
    direct.finish_task()
    residual = ResidualInfLoRALinear(deepcopy(base), 4, lambda: step)
    residual.restore(direct.export())
    x = torch.eye(5)
    assert torch.equal(residual(x), direct(x))
    direct.start_task(directions)
    residual.start_task(directions)
    with torch.no_grad():
        direct.output_factor.normal_(std=.1)
        residual.output_factor.copy_(direct.output_factor)
    left, right = torch.eye(4)[:, :2], torch.eye(3)[:, :2]
    residual.start_residual(left, right)
    coefficients = torch.tensor([[1., 0.], [2., 2.], [0., -1.], [-3., 1.]])
    with torch.no_grad():
        residual.residual_coefficients.copy_(coefficients)
    centered = coefficients - coefficients.mean(0)
    for step in range(1, 6):
        correction = ((left * centered[step - 1]) @ right.T @ directions).T if step <= 4 else 0.
        torch.testing.assert_close(residual(x), direct(x) + correction)
        torch.testing.assert_close(residual(x[:2]), direct(x[:2]))
        update = ((residual.output_factor + ((left * centered[step - 1]) @ right.T
                   if step <= 4 else 0.)) @ directions)
        assert int(torch.linalg.matrix_rank(update)) <= 3
    residual.finish_task()
    direct.finish_task()
    committed = residual.export()
    restored = ResidualInfLoRALinear(deepcopy(base), 4, lambda: step)
    restored.restore(committed)
    restored.set_folded(True)
    for step in range(1, 6):
        torch.testing.assert_close(restored(x), residual(x), rtol=0., atol=0.)
        correction = ((left * centered[step - 1]) @ right.T @ directions).T if step <= 4 else 0.
        torch.testing.assert_close(restored(x), direct(x) + correction)
    restored.start_task(torch.empty(0, 5))
    restored.finish_task()
    assert len(restored.export()["updates"]) == len(restored.export()["residuals"]) == 2


def test_residual_stage_retains_adam_state_and_supports_resume_and_deferred_eval(tmp_path, monkeypatch):
    order = ["C-STANCE", "FOMC"]
    tasks = {}
    for i, task in enumerate(order):
        folder = tmp_path / task
        folder.mkdir()
        splits = {}
        for split in ("train", "calibration", "test"):
            path = folder / f"{split}.jsonl"
            rows = [{"id": f"{task}-{split}-{j}", "prompt": f"Question {i} {split} {j}", "target": str(j)}
                    for j in range(4)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            splits[split] = {"sha256": dataset_hash(path)}
        tasks[task] = {"splits": splits}
    manifest, reference = tmp_path / "manifest.json", tmp_path / "frozen.json"
    write_json(manifest, {"orders": {"order1": order}, "tasks": tasks})
    options = dict(model="toy", max_length=32, max_new_tokens=1, device="cpu", dtype="float32",
                   panel_cap=2, panel_all_stages=True)
    frozen = run(Config(str(manifest), str(tmp_path / "base"), "order1", method="frozen", **options))
    config = Config(str(manifest), str(tmp_path / "residual"), "order1", method="inflora_residual",
                    rank=4, learning_rate=.0005, strength=0., residual_rank=2, residual_warmup=.5,
                    micro_batch=1, effective_batch=1, auxiliary_depth_weight=.2, calibration_batch=2,
                    deferred_evaluation=True, frozen_reference=str(reference), **options)
    signature = signature_for_evaluation(config, dataset_hash(manifest))
    write_json(reference, {"meta": {"evaluation": signature}, "scores": frozen["scores"]})
    additions = []
    add_param_group = torch.optim.AdamW.add_param_group

    def observe_addition(optimizer, group):
        if optimizer.param_groups:
            assert len(optimizer.param_groups) == 1
            existing = optimizer.param_groups[0]["params"]
            assert all(optimizer.state[p]["step"].item() == 2 for p in existing)
            assert all(p not in optimizer.state for p in group["params"])
            additions.append(sum(p.numel() for p in group["params"]))
        add_param_group(optimizer, group)

    monkeypatch.setattr(torch.optim.AdamW, "add_param_group", observe_addition)
    second_train = tmp_path / order[1] / "train.jsonl"
    contents = second_train.read_bytes()
    second_train.unlink()
    with pytest.raises(FileNotFoundError, match="FOMC/train.jsonl"):
        run(config)
    checkpoint = Path(config.run_dir) / "stage-1.pt"
    assert checkpoint.is_file()
    second_train.write_bytes(contents)
    training = run(config)
    assert training["done"] == 2 and len(additions) == 2
    for stage, parameters in zip(("1", "2"), additions, strict=True):
        stats = training["steps"][stage]
        assert stats["updates"] == 4
        assert stats["residual"]["warmup_updates"] == stats["residual"]["updates"] == 2
        assert stats["residual"]["calibration_target_tokens"] == 8
        assert stats["residual"]["trainable_parameters"] == parameters > 0
    first = torch.load(checkpoint, map_location="cpu", weights_only=True)["bank"]
    final = torch.load(Path(config.run_dir) / "stage-2.pt", map_location="cpu", weights_only=True)["bank"]
    for name, old in first.items():
        assert len(final[name]["residuals"]) == 2
        for before, after in zip(old["residuals"][0], final[name]["residuals"][0], strict=True):
            assert torch.equal(before, after)
    for depth in (2, 4):
        evaluate_depth(config, depth)
    result = finalize(config)
    assert set(result["summary"]) == {"2", "4"}
    assert result["scores"]["2"]["2"]["FOMC"]["count"] == 2
    assert result["scores"]["2"]["4"]["FOMC"]["count"] == 4
