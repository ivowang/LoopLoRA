from contextlib import nullcontext
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from looplora.adapters import Basis
from looplora.lora import SharedFisherLoRAAdapter
from looplora.run import Config, configuration_recipe, dataset_hash, run, write_json
from looplora.shared_fisher import calibrate_shared
from looplora.training import Encoded, METHODS
from looplora.vllm_backend import loop_correction_rank, projection_state


def make_adapter(inputs, outputs):
    return SharedFisherLoRAAdapter(inputs, outputs, Basis("static", 4), device="cpu")


def test_fisher_penalizes_accumulated_offsets_of_the_current_update():
    torch.manual_seed(15)
    part = make_adapter(3, 2)
    updates = []
    for _ in range(2):
        part.start_task(2)
        branch = part.branches[-1]
        with torch.no_grad():
            branch.b.normal_()
            updates.append(branch.b @ branch.a)
        part.finish_task()
        part.history.append(torch.randn(3, 2))

    state = part.export()
    restored = make_adapter(3, 2)
    restored.restore(state)
    restored.start_task(2)
    current = restored.branches[-1]
    with torch.no_grad():
        current.b.normal_()
    update = current.b @ current.a
    old, recent = restored.history
    expected = ((updates[1] + update) @ old).square().sum() + (update @ recent).square().sum()
    actual = restored.history_penalty()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert current.b.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for branch in restored.branches[:-1] for p in branch.parameters())

    inputs = torch.randn(4, 3)
    for step in range(1, 5):
        torch.testing.assert_close(restored(inputs, step), inputs @ (sum(updates) + update).T)
    assert set(state) == {"branches", "history"}
    assert all(set(branch) == {"a", "b"} for branch in state["branches"])


class ScalarCalibrationBank:
    def __init__(self):
        self.part = make_adapter(1, 1)
        self.part.start_task(1)
        self.part.finish_task()
        self.backend = self
        self.model = nn.Linear(1, 1).requires_grad_(False)
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.depths = []

    def parts(self):
        return (self.part,)

    def set_folded(self, enabled):
        self.part.set_folded(enabled)

    def calibration_context(self):
        return nullcontext()

    def hidden(self, ids, _attention, depth):
        self.depths.append(depth)
        assert self.part.probe.ndim == 2
        h = self.part._anchor.new_ones((*ids.shape, 1))
        for step in range(1, depth + 1):
            h = h + self.part(h, step)
        return h

    def project(self, h):
        return torch.cat((h - 1, 1 - h), dim=-1)


def test_shared_probe_uses_squared_summed_gradient_with_equal_readout_weight():
    bank = ScalarCalibrationBank()
    examples = [Encoded([1, 1], [1]), Encoded([2, 1], [1])]
    readouts = (2, 2, 3, 3, 4, 4)
    stats = calibrate_shared(bank, examples, device="cpu", depth=4, seed=17, micro_batch=1,
                             width=3, sketch_rank=1, readout_depths=readouts)
    columns, = bank.part.history
    torch.testing.assert_close(columns @ columns.T, torch.tensor([[(2**2 + 3**2 + 4**2) / 3]]))
    assert stats["tokens"] == 2 and stats["tokens_by_depth"] == {2: 4, 3: 4, 4: 4}
    assert stats["readout_passes"] == {2: 2, 3: 2, 4: 2}
    assert bank.depths == list(readouts) * 2
    assert bank.part.probe is None
    study = import_module("experiments.trace-crg-shared-fisher-seed11.runner")
    config = Config("data.json", "run", "order1", method="shared_fisher_lora",
                    shared_fisher_rank=1, shared_fisher_readouts=readouts)
    for observation in (stats, json.loads(json.dumps(stats))):
        study.check_calibration({"calibration": observation}, config, "scalar calibration")


def test_vllm_merges_the_shared_update_into_one_weight():
    torch.manual_seed(25)
    part = make_adapter(3, 2)
    part.start_task(2)
    with torch.no_grad():
        part.branches[0].b.normal_()
    part.finish_task()
    part.history.append(torch.randn(3, 2))
    weight = torch.randn(2, 3)
    method = "shared_fisher_lora"
    config = Config("data.json", "run", "order1", method=method, rank=2, depths=(4,))
    assert loop_correction_rank(config, tasks=8) == 0
    merged, corrections = projection_state(weight, {"all": part.export()}, METHODS[method],
                                            Basis("static", 4), depth=4)
    torch.testing.assert_close(merged, weight + part.dense_update())
    assert corrections == (None,) * 4


@pytest.mark.parametrize("strength", (0., .1))
def test_shared_fisher_runs_the_regularizer_and_skips_unused_calibration(tmp_path, strength):
    order = ["C-STANCE", "FOMC"]
    tasks = {}
    for task in order:
        directory = tmp_path / task
        directory.mkdir()
        splits = {}
        for split in ("train", "calibration", "test"):
            path = directory / f"{split}.jsonl"
            rows = [{"id": f"{task}-{split}-{i}", "prompt": "a=", "target": str(i)} for i in range(2)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            splits[split] = {"sha256": dataset_hash(path)}
        tasks[task] = {"splits": splits}
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"orders": {"order1": order}, "tasks": tasks})
    cfg = Config(str(manifest), str(tmp_path / "run"), "order1", model="toy", method="shared_fisher_lora",
                 device="cpu", dtype="float32", depths=(4,), rank=2, max_length=16, max_new_tokens=1,
                 micro_batch=1, effective_batch=1, probe_width=2, shared_fisher_rank=2,
                 shared_fisher_readouts=(4, 4, 4), strength=strength, learning_rate=.01, keep_stages=True)

    result = run(cfg)
    final = torch.load(Path(cfg.run_dir) / "stage-2.pt", weights_only=True)
    replay = run(cfg)
    assert replay["scores"] == result["scores"]
    assert list(result["steps"]) == ["1", "2"]
    for stage in result["steps"].values():
        assert ("calibration" in stage) == bool(strength)
        if strength:
            assert stage["calibration"]["readout_passes"] == {4: 3}
    assert result["steps"]["1"]["mean_weighted_regularizer"] == 0.
    assert (result["steps"]["2"]["mean_weighted_regularizer"] > 0.) == bool(strength)
    assert all(len(parts["all"]["history"]) == (2 if strength else 0) for parts in final["bank"].values())
    assert not any(key.startswith("spectral_") for key in configuration_recipe(cfg))
    assert all(key not in configuration_recipe(Config("m", "r", "o"))
               for key in ("shared_fisher_rank", "shared_fisher_readouts"))
