from contextlib import contextmanager
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from looplora.spectral_fisher import calibrate_spectral, penalty
from looplora.training import Encoded
from looplora.run import Config, configuration_recipe


class ProbePart(nn.Module):
    train_depth = 4
    in_features = 1

    def __init__(self):
        super().__init__()
        self.register_buffer("_anchor", torch.zeros(()))
        self.history = []
        self.clear_probe()

    def prepare_output_probe(self, width, *, generator):
        self.probe = nn.Parameter(self._anchor.new_zeros(4, width, 1))
        self.probe_outputs = torch.randint(2, (1, width), generator=generator).float() * 2 - 1

    def clear_probe(self):
        self.probe = self.probe_outputs = None

    def forward(self, x, step):
        return x @ (self.probe_outputs @ self.probe[step - 1]).T


class CheckpointedBackend:
    def __init__(self, part):
        self.part = part
        self.model = nn.Sequential(nn.Linear(1, 1), part).requires_grad_(False)
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.depths = []
        self.output_probes = []
        self.calibrating = False
        self.previous_logits = None

    @contextmanager
    def calibration_context(self):
        self.calibrating = True
        try:
            yield
        finally:
            self.calibrating = False

    def hidden(self, ids, _attention, depth):
        assert self.calibrating
        self.depths.append(depth)
        self.output_probes.append(self.part.probe_outputs.clone())
        state = self.part._anchor.new_ones((*ids.shape, 1))
        for step in range(1, depth + 1):
            state = state + checkpoint(self.part, state, step, use_reentrant=False)
        return state

    def project(self, state):
        assert self.previous_logits is None or self.previous_logits() is None
        logits = torch.cat((state - 1, 1 - state), dim=-1)
        self.previous_logits = ref(logits)
        return logits


class ProbeBank:
    def __init__(self):
        self.part = ProbePart()
        self.backend = CheckpointedBackend(self.part)
        self.folded = True

    def parts(self):
        return [self.part]

    def set_folded(self, folded):
        self.folded = folded


def test_calibration_averages_the_two_depths_and_normalizes_width_and_tokens():
    bank = ProbeBank()
    examples = [Encoded([3, 1], [1]), Encoded([3, 4, 1], [1])]
    info = calibrate_spectral(bank, examples, device="cpu", depth=4, seed=17,
                              micro_batch=1, width=3, sketch_rank=4)

    shallow = torch.tensor([1., 1., 0., 0.])
    deep = torch.ones(4)
    expected = (shallow.outer(shallow) + deep.outer(deep)) / 2
    snapshot, = bank.part.history
    basis, values = snapshot["basis"], snapshot["values"]
    torch.testing.assert_close((basis * values) @ basis.T, expected)
    assert info["tokens"] == 2
    assert info["tokens_by_depth"] == {2: 2, 4: 2}
    assert abs(info["trace_sum"] - 3) < 1e-5
    assert abs(info["captured_trace_sum"] - 3) < 1e-5
    assert snapshot["trace"] == info["trace_sum"]
    assert bank.backend.depths == [2, 4, 2, 4]
    assert bank.part.probe is None and not bank.backend.calibrating and not bank.folded


def test_calibration_adds_a_third_readout_to_the_joint_fisher():
    bank, original = ProbeBank(), ProbeBank()
    examples = [Encoded([3, 1], [1]), Encoded([3, 4, 1], [1])]
    kwargs = dict(device="cpu", depth=4, seed=17, micro_batch=1, width=3, sketch_rank=4)
    info = calibrate_spectral(bank, examples, readout_depths=(2, 3, 4), **kwargs)
    calibrate_spectral(original, examples, **kwargs)

    prefix = torch.ones(4, 4).tril()[1:]
    expected = prefix.T @ prefix / 3
    snapshot, = bank.part.history
    basis, values = snapshot["basis"], snapshot["values"]
    torch.testing.assert_close((basis * values) @ basis.T, expected)
    assert info["tokens"] == 2
    assert info["tokens_by_depth"] == {2: 2, 3: 2, 4: 2}
    assert info["trace_sum"] == pytest.approx(3.)
    assert bank.backend.depths == [2, 3, 4, 2, 3, 4]
    retained = [probe for depth, probe in zip(bank.backend.depths, bank.backend.output_probes, strict=True)
                if depth in (2, 4)]
    for before, after in zip(original.backend.output_probes, retained, strict=True):
        torch.testing.assert_close(before, after)


def test_fisher_readout_recipe_keeps_legacy_defaults_and_rejects_invalid_depths():
    settings = dict(manifest="manifest.json", run_dir="run", order="order1",
                    method="looplora_spectral", continuation="zero")
    config = Config(**settings)
    assert "spectral_fisher_depths" not in configuration_recipe(config)
    config.spectral_fisher_depths = [2, 3, 4]
    config.validate()
    assert configuration_recipe(config)["spectral_fisher_depths"] == [2, 3, 4]
    for depths in [[], [2, 2, 4], [2, 4, 3], [2, 5], [2, True, 4]]:
        config.spectral_fisher_depths = depths
        with pytest.raises(ValueError, match="Fisher readout depths"):
            config.validate()


def test_all_four_readouts_keep_the_previous_three_probe_streams():
    previous, expanded = ProbeBank(), ProbeBank()
    examples = [Encoded([3, 1], [1]), Encoded([3, 4, 1], [1])]
    kwargs = dict(device="cpu", depth=4, seed=17, micro_batch=1, width=11, sketch_rank=4)
    calibrate_spectral(previous, examples, readout_depths=(2, 3, 4), **kwargs)
    info = calibrate_spectral(expanded, examples, readout_depths=(1, 2, 3, 4), **kwargs)

    prefixes = torch.ones(4, 4).tril()
    snapshot, = expanded.part.history
    basis, values = snapshot["basis"], snapshot["values"]
    torch.testing.assert_close((basis * values) @ basis.T, prefixes.T @ prefixes / 4)
    assert info["tokens"] == 2
    assert info["tokens_by_depth"] == {1: 2, 2: 2, 3: 2, 4: 2}
    assert info["trace_sum"] == pytest.approx(2.5)
    assert expanded.backend.depths == [1, 2, 3, 4, 1, 2, 3, 4]

    retained = [probe for depth, probe in zip(expanded.backend.depths, expanded.backend.output_probes, strict=True)
                if depth != 1]
    for before, after in zip(previous.backend.output_probes, retained, strict=True):
        torch.testing.assert_close(before, after, atol=0, rtol=0)


def test_streamed_calibration_reports_truncation_and_repeats_with_same_seed():
    first_bank, second_bank = ProbeBank(), ProbeBank()
    examples = [Encoded([3, 1], [1])] * 4
    kwargs = dict(device="cpu", depth=4, seed=18, micro_batch=1, width=3, sketch_rank=1)
    first = calibrate_spectral(first_bank, examples, **kwargs)
    second = calibrate_spectral(second_bank, examples, **kwargs)

    assert first["rank"] == second["rank"] == 1
    assert 0 < first["captured_trace_sum"] < first["trace_sum"]
    assert abs(first["trace_sum"] - 3) < 1e-5
    first, = first_bank.part.history
    second, = second_bank.part.history
    for name in ("basis", "values"):
        torch.testing.assert_close(first[name], second[name])


def test_row_sketch_stays_in_fp32_under_external_autocast():
    bank = ProbeBank()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        calibrate_spectral(bank, [Encoded([3, 1], [1])], device="cpu", depth=4, seed=19,
                           micro_batch=1, width=3, sketch_rank=1)
    snapshot, = bank.part.history
    assert snapshot["basis"].dtype == snapshot["values"].dtype == torch.float32


def test_penalty_uses_all_post_snapshot_branches_and_keeps_loop_cross_terms():
    class SnapshotPart(ProbePart):
        def __init__(self):
            super().__init__()
            self.old = torch.tensor([[10., 10., 0., 0.], [3., -1., 0., 0.]])
            self.live = nn.Parameter(torch.tensor([1., -3., 0., 0.]))

        def update_on(self, columns, step, after):
            assert columns.dtype == torch.float32
            branches = torch.cat((self.old, self.live[None]))
            return branches[after:, step - 1].sum() * columns

    part = SnapshotPart()
    basis = torch.tensor([[1.], [1.], [0.], [0.]], dtype=torch.float64) / 2 ** 0.5
    part.history[:] = [{"basis": basis, "values": torch.tensor([2.]), "trace": 2.}] * 2

    joint = penalty([part])
    diagonal = penalty([part], diagonal=True)
    torch.testing.assert_close(joint, torch.tensor(4.))
    torch.testing.assert_close(diagonal, torch.tensor(42.))
    torch.testing.assert_close(torch.autograd.grad(joint, part.live)[0], torch.tensor([-4., -4., 0., 0.]))
    expected_grad = torch.tensor([10., -14., 0., 0.])
    torch.testing.assert_close(torch.autograd.grad(diagonal, part.live)[0], expected_grad)


def test_penalty_is_zero_before_the_first_calibration():
    part = ProbePart()
    torch.testing.assert_close(penalty([part]), part._anchor)
