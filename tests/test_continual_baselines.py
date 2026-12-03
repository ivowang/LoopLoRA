import json
import sys

import pytest
import torch
from torch.nn import functional as F

from looplora.adapters import Basis
from looplora.backends import load_backend
from looplora.inflora_layer import InfLoRALinear
from looplora.queue import PRESETS, main as prepare_queue
from looplora.run import Config, run
from looplora import training


def make_bank(method):
    backend = load_backend("toy", "cpu", torch.float32)
    return training.AdapterBank(backend, training.METHODS[method], 2, 2.0)


def test_o_lora_uses_release_input_l1_and_keeps_old_factors():
    bank = make_bank("o_lora")
    bank.start_task(1)
    with torch.no_grad():
        for part in bank.parts():
            old = part.branches[0]
            old.a.fill_(1)
            old.b.fill_(2)
    bank.finish_task()
    bank.start_task(1)
    with torch.no_grad():
        for part in bank.parts():
            earlier, newer = part.branches
            newer.a.fill_(-0.25)
            assert not earlier.a.requires_grad and not earlier.b.requires_grad

    expected_overlap = sum(0.25 * part.in_features for part in bank.parts())
    torch.testing.assert_close(bank.penalty(), torch.tensor(expected_overlap))
    for part in bank.parts():
        earlier = part.branches[0]
        torch.testing.assert_close(earlier.b, torch.full_like(earlier.b, 2))
        torch.testing.assert_close(earlier.c, torch.full_like(earlier.c, 32.0))


def test_o_lora_uses_release_adapter_scale_and_one_input_dropout_mask():
    bank = make_bank("o_lora")
    for _ in range(2):
        bank.start_task(2)
        with torch.no_grad():
            for part in bank.parts():
                part.branches[-1].b.fill_(0.01)
        bank.finish_task()
    part = bank.parts()[0]
    bank.backend.model.train()
    x = torch.randn(3, part.in_features)
    torch.manual_seed(19)
    masked = F.dropout(x, p=0.1)
    expected = F.linear(masked, sum(16 * (branch.b @ branch.a) for branch in part.branches))
    torch.manual_seed(19)
    torch.testing.assert_close(part(x, 2), expected)


def test_sd_lora_ties_task_amplitudes_after_model_checkpoint_restore():
    bank = make_bank("sd_lora")
    bank.start_task(2)
    first = bank.parts()[0].branches[0].c
    with torch.no_grad():
        first.fill_(0.3)
    assert all(part.branches[0].c is first for part in bank.parts())
    assert sum(p is first for p in bank.backend.model.parameters()) == 1
    bank.finish_task()

    restored = make_bank("sd_lora")
    restored.restore(bank.export())
    for original, replica in zip(bank.parts(), restored.parts(), strict=True):
        torch.testing.assert_close(replica.dense_endpoints(), original.dense_endpoints())
    restored.start_task(2)
    anchor, current = [branch.c for branch in restored.parts()[0].branches]
    assert anchor.requires_grad and current.requires_grad and current.item() == 0
    for part in restored.parts():
        old, new = part.branches
        assert old.c is anchor and new.c is current
        assert not old.a.requires_grad and not old.b.requires_grad


def test_inflora_collects_every_loop_over_nonpadding_tokens_and_restores_merge():
    bank = make_bank("inflora")
    examples = [training.Encoded([8, 9, 10], [10]), training.Encoded([11, 12], [12])]
    covariances, count = training.activation_covariances(bank, examples, device="cpu", depth=2,
                                                         micro_batch=2)
    assert count == 10
    assert covariances.keys() == bank.layers.keys()
    assert torch.trace(covariances["core.0.q_proj"]) > 0
    bank.start_task(2, covariances=covariances)
    for part in bank.parts():
        branch = part.branches[0]
        assert not branch.a.requires_grad and branch.b.requires_grad
        torch.testing.assert_close(branch.a @ branch.a.T, torch.eye(2))
        with torch.no_grad():
            branch.b.fill_(0.1)
    bank.finish_task()
    bank.update_inflora_memory(covariances, threshold=0.7)
    assert all(not part.branches for part in bank.parts())
    probe = torch.tensor([[8, 9, 10]])
    mask = torch.ones_like(probe)
    with torch.no_grad():
        learned = bank.backend.hidden(probe, mask, 2)
    state = bank.export()
    restored = make_bank("inflora")
    restored.restore(state)
    restored.restore(state)
    with torch.no_grad():
        torch.testing.assert_close(restored.backend.hidden(probe, mask, 2), learned, atol=0, rtol=0)
    restored.start_task(2, covariances=covariances)
    for layer in restored.layers.values():
        if layer.subspace.mode == "remove" and layer.part.branches:
            a = layer.part.branches[0].a
            torch.testing.assert_close(a @ layer.subspace.vectors, torch.zeros(a.shape[0], layer.subspace.vectors.shape[1]),
                                       atol=1e-5, rtol=0)


def test_inflora_merges_small_updates_without_repeated_bf16_rounding():
    base = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.fill_(1.0)
    layer = InfLoRALinear(base, Basis("static", 2), lambda: 1)
    for _ in range(2):
        layer.start_task(torch.tensor([[1.0, 0.0]]))
        with torch.no_grad():
            layer.part.branches[0].b.fill_(0.0022)
        layer.finish_task()

    expected = torch.tensor([[1.0044, 1.0], [1.0044, 1.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(layer.merged_weight, expected, atol=0, rtol=0)
    layer.restore(layer.export())
    torch.testing.assert_close(layer.merged_weight, expected, atol=0, rtol=0)


def test_trace_preset_is_the_one_seed_published_comparison():
    preset = PRESETS["trace"]
    assert preset["model"] == "ouro"
    assert preset["orders"] == ("order1",)
    assert preset["seeds"] == (11,)
    assert preset["methods"] == ("looplora", "sd_lora", "o_lora", "inflora")


def test_trace_queue_rejects_retired_configs_before_writing(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": ["C-STANCE"]}}), encoding="utf-8")
    queue = tmp_path / "queue"
    queue.mkdir()
    retired = queue / "0028-trace-order2-0044-uniform.json"
    retired.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["queue", "--preset", "trace", "--manifest", str(manifest),
                                     "--queue", str(queue), "--runs", str(tmp_path / "runs")])
    with pytest.raises(SystemExit) as error:
        prepare_queue()
    assert error.value.code == 2
    assert retired.name in capsys.readouterr().err
    assert list(queue.iterdir()) == [retired]


@pytest.mark.parametrize("method", ("sd_lora", "o_lora", "inflora"))
def test_published_baseline_runs_and_resumes_via_cli_protocol(tmp_path, method):
    rows = ({"id": "a", "prompt": "question", "target": "yes"},
            {"id": "b", "prompt": "different", "target": "no"})
    order = ("snli", "trec")
    for task in order:
        (tmp_path / task).mkdir()
        for split in ("train", "calibration", "test"):
            records = [{**row, "id": f'{task}-{split}-{row["id"]}'} for row in rows]
            (tmp_path / task / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": order}}), encoding="utf-8")
    output = tmp_path / "run"
    config = Config(manifest=str(manifest), run_dir=str(output), order="order1", model="toy",
                    method=method, train_depth=2, depths=(2,), primary_depths=(2,), rank=2,
                    max_length=24, max_new_tokens=2, micro_batch=2, effective_batch=2,
                    device="cpu", dtype="float32")
    results = run(config)
    assert set(results["scores"]) == {"0", "1", "2"}
    assert results["steps"]["2"]["trainable_parameters"] > 0
    (output / "results.json").unlink()
    assert run(config)["scores"] == results["scores"]
