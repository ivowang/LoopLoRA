from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.working_memory.train import Learner, Split
from looplora.backends import Backend, Target
from looplora.training import Encoded


class Miniature(Backend):
    def __init__(self):
        torch.manual_seed(37)
        m = nn.Module()
        m.embedding = nn.Embedding(32, 12)
        m.model = nn.Module()
        m.model.q = nn.Linear(12, 12)
        m.model.norm = nn.LayerNorm(12)
        m.lm_head = nn.Linear(12, 32)
        super().__init__(m, SimpleNamespace(pad_token_id=0))

    def targets(self):
        yield Target("core.0.q_proj", self.model.model, "q")

    def hidden(self, input_ids, attention_mask, depth):
        self.begin(depth)
        x = self.model.embedding(input_ids)
        for i in range(depth):
            self.step = i + 1
            x = self.model.model.norm(x + self.model.model.q(x))
        return x


@pytest.mark.parametrize("arm", ["wm", "wm-lora", "wm-inflora"])
def test_restart_and_joint_update(arm):
    cfg = SimpleNamespace(model="ouro", method="inflora" if arm.endswith("inflora") else "lora",
                          seed=11, learning_rate=.002, rank=2, device="cpu", train_depth=4,
                          micro_batch=3, microbatch_tokens=24, effective_batch=5, epochs=2, calibration_batch=2)
    trainer = Learner(Miniature(), cfg, arm, shape=(12, 7))
    torch.manual_seed(73)
    inputs = [Encoded([5, 7, i, i + 1], [i, i + 1]) for i in range(4, 15)]
    train = Split(inputs, torch.nn.functional.normalize(torch.randn(len(inputs), 7), dim=-1))
    summary = trainer.stage(train, train if arm.endswith("inflora") else None, 1, 2)
    assert summary["tokens"] == 44 and summary["updates"] == 6
    assert summary["trainable_parameters"] == 252 + {"wm": 0, "wm-lora": 48, "wm-inflora": 24}[arm]
    state = trainer.export()
    assert state["controller"].chunk(3)[2].abs().max() > 0
    assert (state["bank"] is None) == (arm == "wm")
    if arm == "wm-inflora":
        assert summary["inflora"]["initialize_tokens"] == summary["inflora"]["memory_tokens"] == 176
        assert state["bank"]["core.0.q_proj"]["updates"][0][1].norm() > 0
    elif arm == "wm-lora":
        assert state["bank"]["core.0.q_proj"]["all"]["branches"][0]["b"].norm() > 0
    clone = Learner(Miniature(), cfg, arm, shape=(12, 7))
    clone.restore(state)
    for obj in (clone, trainer):
        obj.stage(train, train if arm.endswith("inflora") else None, 2, 2)
    for key in ("controller", "bank", "history"):
        a, b = trainer.export()[key], clone.export()[key]
        if key == "bank" and arm.endswith("inflora"):
            assert a["core.0.q_proj"]["subspace"].pop("mode") == b["core.0.q_proj"]["subspace"].pop("mode")
        torch.testing.assert_close(a, b, rtol=0., atol=0.)
    assert trainer.history.risk(trainer.controller.weight) <= .02**2



def test_final_stage_can_be_finalized_without_reentering_model(tmp_path):
    from experiments.working_memory.train import finalize
    import json
    marker = {"runtime": {"version": 1}, "statistics": {"task": "x"}, "stage": 1}
    stages = {"1": marker["statistics"]}
    finalize(tmp_path, "abc", stages, marker)
    row = json.loads((tmp_path / "training.json").read_text())
    assert row == {"runtime": marker["runtime"], "signature": "abc", "stages": stages}


def test_all_published_calibration_and_terminal_token_budgets_checked():
    from experiments.working_memory.protocol import recipe, reference
    from experiments.working_memory.train import verify_budget
    cfg = recipe("ouro", "trace", "wm-inflora")
    row = reference("ouro", "trace", "inflora")[1]["training"]["1"]
    stats = row | {"epochs": [{"tokens": n} for n in row["target_tokens_by_epoch"]],
                   "trainable_parameters": row["trainable_parameters"] + 3 * 2048 * 256}
    verify_budget(cfg, "trace", "wm-inflora", 1, stats)
    for key in ("initialize_tokens", "memory_tokens", "threshold"):
        with pytest.raises(ValueError):
            verify_budget(cfg, "trace", "wm-inflora", 1, stats | {"inflora": row["inflora"] | {key: 0}})
    with pytest.raises(ValueError):
        verify_budget(cfg, "trace", "wm-inflora", 1, stats | {"epochs": [{"tokens": 1}]})


def test_restart_discards_uncommitted_training_tail(tmp_path):
    from experiments.working_memory.train import repair_updates
    path = tmp_path / "updates.jsonl"
    path.write_text('{"stage":1,"update":1}\n{"stage":2,"update":1}\n{"stage":2,"update":')
    repair_updates(path, 1)
    assert path.read_text() == '{"stage":1,"update":1}\n'
