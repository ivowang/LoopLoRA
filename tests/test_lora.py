from dataclasses import replace
import json
import math

import pytest
import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.run import Config, run
from looplora.training import AdapterBank, METHODS


def _bank(dtype=torch.float32):
    backend = load_backend("toy", "cpu", dtype)
    return AdapterBank(backend, METHODS["lora"], train_depth=2, half_life=2)


def test_lora_starts_with_one_fp32_pair_and_exactly_zero_update():
    bank = _bank(torch.bfloat16)
    layer = next(iter(bank.layers.values()))
    x = torch.randn(2, 3, layer.base.in_features, dtype=torch.bfloat16)
    base = layer.base(x)
    torch.testing.assert_close(layer(x), base, rtol=0, atol=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        a = torch.nn.init.kaiming_uniform_(torch.empty(2, layer.base.in_features), a=math.sqrt(5))
        torch.manual_seed(13)
        bank.start_task(2)
    trainable = [parameter for parameter in bank.backend.model.parameters() if parameter.requires_grad]
    assert len(trainable) == 2 * len(bank.parts())
    assert all(parameter.dtype == torch.float32 for parameter in trainable)
    first, = layer.parts["all"].branches
    torch.testing.assert_close(first.a, a, rtol=0, atol=0)
    assert torch.count_nonzero(first.b) == 0
    torch.testing.assert_close(layer(x), base, rtol=0, atol=0)


def test_lora_uses_unit_scaling_at_every_depth_and_folds_into_the_projection():
    bank = _bank()
    bank.start_task(2)
    layer = next(iter(bank.layers.values()))
    part = layer.parts["all"]
    branch, = part.branches
    with torch.no_grad():
        branch.b.normal_()
    x = torch.randn(2, 3, layer.base.in_features)
    delta = branch.b @ branch.a
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(part.dense_update(), delta, rtol=0, atol=0)
    for step in (1, 2, 4, 6):
        torch.testing.assert_close(part(x, step), F.linear(x, delta))
    weight = layer.base.weight.clone()
    expected = layer(x)
    bank.finish_task()
    bank.set_folded(True)
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer.base.weight, weight, rtol=0, atol=0)


def test_lora_reuses_the_same_pair_with_exact_warm_start_after_restore():
    bank = _bank()
    bank.start_task(2)
    part = bank.parts()[0]
    branch, = part.branches
    with torch.no_grad():
        branch.b.normal_()
    bank.finish_task()
    state = bank.export()
    x = torch.randn(3, branch.a.shape[1])
    expected = part(x, 2)

    restored = _bank()
    restored.restore(state)
    other = restored.parts()[0]
    new_branch, = other.branches
    assert all(not param.requires_grad for param in new_branch.parameters())
    torch.testing.assert_close(other(x, 2), expected, rtol=0, atol=0)
    for current, pair in ((bank, branch), (restored, new_branch)):
        first = current.parts()[0]
        for _ in range(3):
            current.start_task(2)
            assert list(first.branches) == [pair]
            assert all(param.requires_grad for param in pair.parameters())
            torch.testing.assert_close(first(x, 2), expected, rtol=0, atol=0)
            current.finish_task()
    with pytest.raises(ValueError, match="fixed"):
        restored.start_task(3)


def test_lora_config_rejects_nonpositive_rank():
    with pytest.raises(ValueError, match="rank must be positive"):
        Config("manifest.json", "run", "order1", method="lora", rank=0).validate()


def test_lora_cpu_runner_resumes_with_the_same_fixed_rank_and_updates(tmp_path):
    order = ["C-STANCE", "FOMC"]
    for i, task in enumerate(order):
        directory = tmp_path / task
        directory.mkdir()
        for split in ("train", "test"):
            rows = [{"id": f"{task}-{split}-{j}", "prompt": f"q{i}{j}", "target": str(i + j)}
                    for j in range(2)]
            (directory / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": order}}), encoding="utf-8")
    output = tmp_path / "resumed"
    config = Config(str(manifest), str(output), "order1", model="toy", method="lora",
                    device="cpu", dtype="float32", train_depth=2, depths=(2,), primary_depths=(2,),
                    rank=2, max_length=16, max_new_tokens=1, keep_stages=True,
                    micro_batch=1, effective_batch=1, learning_rate=.01)

    second_train = tmp_path / order[1] / "train.jsonl"
    second_task_data = second_train.read_bytes()
    second_train.unlink()
    with pytest.raises(FileNotFoundError, match="FOMC/train.jsonl"):
        run(config)
    second_train.write_bytes(second_task_data)
    resumed = run(config)
    full_output = tmp_path / "uninterrupted"
    full = run(replace(config, run_dir=str(full_output)))

    assert list(resumed["scores"]) == ["0", "1", "2"]
    for result in (resumed, full):
        for step in result["steps"].values():
            assert step["updates"] == 2
            assert step["trainable_parameters"] == 4 * 2 * (64 + 64)
            assert step["adapter_state_tensor_bytes"] == step["trainable_parameters"] * 4
            assert step["mean_weighted_regularizer"] == 0
    stage1 = torch.load(output / "stage-1.pt", weights_only=True)["bank"]
    stage2 = torch.load(output / "stage-2.pt", weights_only=True)["bank"]
    reference = torch.load(full_output / "stage-2.pt", weights_only=True)["bank"]
    for name in stage2:
        old, = stage1[name]["all"]["branches"]
        new, = stage2[name]["all"]["branches"]
        expected, = reference[name]["all"]["branches"]
        assert set(new) == {"a", "b"}
        for key, shape in (("a", (2, 64)), ("b", (64, 2))):
            assert new[key].shape == shape
            assert new[key].dtype == torch.float32
            assert not torch.equal(new[key], old[key])
            torch.testing.assert_close(new[key], expected[key], rtol=0, atol=0)
