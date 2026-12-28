"""Offline forecast invariants exercised on a frozen four-pass CPU model."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.training import AdapterBank, Encoded, METHODS


def test_panel_is_fixed_unique_and_disjoint_even_for_small_tasks():
    from experiments.depth_reuse.forecast import panel_ids

    cal = [list(range(128)), list(range(13, 141)), list(range(128, 256))]
    old, small = panel_ids([1600, 154], cal[:2])
    again, old_small, large = panel_ids([1600, 154, 1000], cal)
    assert old == again and old_small == small[:16]
    assert len(set(old)) == len(old) == len(old_small) == 16
    assert len(set(small)) == len(small) == 26
    assert len(set(large)) == len(large) == 64
    assert all(not set(ids).intersection(excluded)
               for ids, excluded in zip([old, small, large], cal, strict=True))
    with pytest.raises(ValueError, match="calibration"):
        panel_ids([1600, 154], [cal[0], [154]])


class Toy:
    def __init__(self):
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.model = nn.Sequential(nn.Linear(2, 2, bias=False))
        self.model[0].weight.data.copy_(torch.tensor([[0.9, 0.3], [0.2, 0.8]]))
        self.model.requires_grad_(False).eval()
        self.step, self.calls = 1, []

    def targets(self):
        yield SimpleNamespace(parent=self.model, attribute="0", name="q_proj", slices=())

    def hidden(self, ids, attention, depth):
        x = F.one_hot(ids, 2).float()
        for self.step in range(1, depth + 1):
            x = self.model(x)
        return x

    @staticmethod
    def project(hidden):
        return hidden


def learner():
    backend = Toy()
    bank = AdapterBank(backend, METHODS["inflora"], 4, 2.)
    backend.model.eval()
    return SimpleNamespace(backend=backend, bank=bank, layers=bank.layers, depth=4,
                           tasks=("first", "second", "third"), stage=0,
                           _collect=lambda rows: bank.collect_inflora(rows, device="cpu", depth=4,
                                                                     micro_batch=4),
                           _host_memory=lambda: None,
                           cfg={"micro_rows": 1, "microbatch_tokens": 64})


def test_patch_uses_one_based_steps_and_always_removes_hooks():
    from experiments.depth_reuse.forecast import perturb

    e = learner()
    x = torch.tensor([[[1., 2.]]])
    layer = e.layers["q_proj"]
    original = layer(x)
    a = torch.arange(8.).reshape(4, 1, 2)
    b = torch.tensor([[.1], [-.2]])
    with pytest.raises(ValueError, match="depth"):
        with perturb(e, {"q_proj": (a, b)}):
            for d in range(4):
                e.backend.step = d + 1
                torch.testing.assert_close(layer(x), original + x @ a[d].T @ b.T)
            e.backend.step = 0
            layer(x)
    assert torch.equal(original, layer(x))
    assert not layer._forward_hooks


def test_held_out_ce_is_token_weighted_and_only_terminal():
    from experiments.depth_reuse.forecast import score

    e = learner()
    panel = [[Encoded([0, 1], [1])], [Encoded([1, 1, 0], [1, 0])],
             [Encoded([1, 0, 0], [0]), Encoded([0, 0, 1], [0, 1])]]
    summary = score(e, panel)
    logits = torch.linalg.matrix_power(e.layers["q_proj"].base.weight.T, 4)
    expected = F.cross_entropy(logits[[0, 1, 1]], torch.tensor([1, 1, 0]))
    assert summary["old_ce"] == pytest.approx(float(expected))
    assert summary["old_tokens"] == summary["new_tokens"] == 3
    assert [task["tokens"] for task in summary["per_task"]] == [1, 2, 3]
    assert json.dumps(summary, allow_nan=False)


def test_replay_keeps_previous_dualgpm_and_weights_tasks_equally():
    from experiments.depth_reuse.forecast import advance

    e = learner()
    layer = e.layers["q_proj"]
    layer.base.weight.copy_(torch.eye(2))
    state = {"q_proj": dict(updates=[], subspace=None)}
    history = {}
    advance(e, state, history, [Encoded([0, 0], [0])])
    assert layer.subspace.mode == "remove"
    assert layer.subspace.vectors.shape == (2, 1)
    advance(e, state, history, [Encoded([1, 1, 1], [1]), Encoded([1, 1], [1])])
    assert e.stage == 2
    assert layer.subspace.mode == "retain"
    assert layer.subspace.vectors.shape == (2, 0)
    torch.testing.assert_close(history["q_proj"], torch.eye(2).repeat(4, 1, 1) * .5)
    assert state["q_proj"]["subspace"] is None


def test_equal_projection_budgets_and_actual_losses_against_dense_steps():
    from experiments.depth_reuse.forecast import compare, score
    from looplora.depth_reuse import solve
    from looplora.inflora import Subspace

    e = learner()
    layer = e.layers["q_proj"]
    layer.restore(dict(updates=[(torch.eye(2), 0.3 * torch.eye(2))], subspace=None))
    layer.subspace = Subspace(torch.eye(2), "remove")
    committed = layer.merged_weight.clone()
    history = torch.diag_embed(torch.tensor([[1., 2.], [2., 4.], [4., 1.], [6., 2.]]))
    gradient = torch.arange(16.).reshape(4, 2, 2) - 6.
    panel = [[Encoded([0, 1], [1])], [Encoded([1, 1, 0], [1, 0])]]
    before = score(e, panel)
    report = compare(e, {"q_proj": history}, {"q_proj": gradient}, panel)
    assert score(e, panel) == before == report["baseline"]
    assert json.dumps(report, allow_nan=False)
    assert len(report["results"]) == 6
    assert {r["mode"] for r in report["results"]} == {"ours", "tied", "pooled"}
    assert {r["fraction"] for r in report["results"]} == {1e-5, 1e-4}
    for result in report["results"]:
        mode = result["mode"]
        unit = solve(gradient, history, layer.subspace, mode)
        energy = float((committed @ history * committed).sum())
        target = result["fraction"] * energy
        delta = (unit.step @ unit.directions) * target**.5
        response = (delta @ history * delta).sum()
        assert result["response"] == pytest.approx(float(response))
        assert result["budget"] == pytest.approx(target)
        assert float(response + unit.metrics["ridge"] * delta.square().sum()) == pytest.approx(target)
        assert result["predicted_gain"] == pytest.approx(float(-(gradient * delta).sum()))
        assert report["proposals"][mode]["q_proj"]["gain"] == pytest.approx(unit.gain)
        logits = torch.eye(2, dtype=torch.float64)
        for change in delta:
            logits = logits @ (committed.double() + change.double()).T
        old = F.cross_entropy(logits[:1], torch.tensor([1]))
        new = F.cross_entropy(logits[[1, 1]], torch.tensor([1, 0]))
        # The native branch rounds two separate FP32 products at each of four calls.
        assert result["old_delta"] == pytest.approx(float(old) - before["old_ce"], abs=1.e-6)
        assert result["new_delta"] == pytest.approx(float(new) - before["new_ce"], abs=1.e-6)
    assert torch.equal(layer.merged_weight, committed)
    assert not layer._forward_hooks


def test_exact_cancellation_gives_no_tied_step():
    from experiments.depth_reuse.forecast import compare
    from looplora.inflora import Subspace

    e = learner()
    e.layers["q_proj"].subspace = Subspace(torch.eye(2), "remove")
    history = torch.eye(2).repeat(4, 1, 1)
    gradient = history.clone()
    gradient[::2].neg_()
    panel = [[Encoded([0, 1], [1])], [Encoded([1, 0], [0])]]
    report = compare(e, {"q_proj": history}, {"q_proj": gradient}, panel)
    assert report["proposals"]["ours"]["q_proj"]["cancellation"] == pytest.approx(1.)
    for r in report["results"]:
        if r["mode"] == "tied":
            assert r["response"] == r["predicted_gain"] == r["old_delta"] == r["new_delta"] == 0.
        else:
            assert r["predicted_gain"] > 0


def test_selective_forecast_replays_prefix_and_panel_labels_cannot_change_fit():
    from experiments.depth_reuse.forecast import trajectory
    from experiments.long_training_retention.catalog import digest

    cal = [list(range(128)) for _ in range(3)]

    def measure(label):
        e = learner()
        seen = []

        def checkpoint(j):
            seen.append(j)
            info = dict(signature="run", weights=f"weight-{j}", calibration=digest(cal[j-1]))
            return info, {"q_proj": dict(updates=[], subspace=None)}

        data = [[Encoded([0, 1], [1])] * 128 + [Encoded([0, label], [label])] * 3 for _ in cal]
        report, = trajectory(e, data, cal, [3], checkpoint)
        assert seen == [1, 2] and e.stage == 2
        assert report["weights"] == "weight-2" and report["stage"] == 3
        assert report["task"] == "third" and report["calibration"] == digest(cal[-1])
        assert all(set(ids) == {128, 129, 130} for ids in report["panel"])
        assert not any(p.requires_grad or p.grad is not None for p in e.backend.model.parameters())
        return report

    x, y = measure(0), measure(1)
    assert x["proposals"] == y["proposals"]
    assert x["baseline"]["new_ce"] != y["baseline"]["new_ce"]
    assert [r["predicted_gain"] for r in x["results"]] == [r["predicted_gain"] for r in y["results"]]
    for stages in ([], [1], [3, 3], [4]):
        with pytest.raises(ValueError, match="stages"):
            list(trajectory(learner(), [], cal, stages, None))


def test_wrong_calibration_id_is_rejected_before_replay():
    from experiments.depth_reuse.forecast import trajectory

    e = learner()
    with pytest.raises(ValueError, match="calibration"):
        list(trajectory(e, [[None]*130]*3, [list(range(128))]*3, [2],
                        lambda stage: ({"calibration": "wrong"}, None)))
    assert e.stage == 0


def test_replay_receipt_checks_mode_and_dimensions():
    import hashlib

    from experiments.depth_reuse.forecast import replay_receipt
    from looplora.inflora import Subspace

    e = learner()
    v = torch.tensor([[0.], [1.]], dtype=torch.float64)
    e.layers["q_proj"].subspace = Subspace(v, "remove")
    ref = dict(mode="remove", available=1, memory=hashlib.sha256(v.numpy().tobytes()).hexdigest())
    info = dict(weights="weights", closed=dict(inputs=20, projections={"q_proj": ref}))
    assert replay_receipt(e, info, 20)["memory_matches"] == 1
    ref["mode"] = "retain"
    with pytest.raises(ValueError, match="DualGPM"):
        replay_receipt(e, info, 20)


def test_forecast_sources_are_the_correct_static_arms(monkeypatch):
    from pathlib import Path

    from experiments.depth_reuse.forecast import paths

    monkeypatch.setenv("DEPTH_REUSE_ROOT", "/new")
    monkeypatch.setenv("LOOP_ADAM_ROOT", "/archive")
    assert paths("ouro-crg", 256000) == (
        Path("/archive/inflora-adam"), Path("/new/ouro-crg/256000/forecast"))
    for tag, n in (("ouro-crg", 128000), ("ouro-trace", 256000), ("ouro-trace", 128000)):
        base = Path("/new") / tag / str(n)
        assert paths(tag, n) == (base / "inflora", base / "forecast")
