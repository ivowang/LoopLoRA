from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from looplora.backends import Backend
from looplora.training import Encoded


class ReadoutBackend(Backend):
    def __init__(self):
        from looplora.adapters import Basis
        from looplora.loop_response import ResponseAdapter

        model = nn.Module()
        model.register_parameter("weight", nn.Parameter(torch.ones(())))
        basis = Basis("independent", 4, continuation="zero")
        model.parts = nn.ModuleList(ResponseAdapter(2, 2, basis, device="cpu", tied=False) for _ in range(2))
        super().__init__(model, SimpleNamespace(pad_token_id=0))
        self.calibrating = False

    @contextmanager
    def calibration_context(self):
        self.calibrating = True
        try:
            yield
        finally:
            self.calibrating = False

    def hidden_at_depths(self, ids, attention, depths):
        eye = torch.eye(2)
        state = torch.zeros_like(ids, dtype=torch.float32)
        states = {}
        for step, gain in enumerate((1., -1., 1.4, -1.4), start=1):
            assert self.calibrating
            axis = (step - 1) // 2
            x = eye[axis].expand(*ids.shape, 2)
            for scale, part in zip((1., .5), self.model.parts, strict=True):
                response = checkpoint(part, x, step, use_reentrant=False)
                state = state + gain * scale * response[..., 1 - axis]
            states[step] = state.unsqueeze(-1)
            if step == max(depths):
                break
        return tuple(states[depth] for depth in depths)

    def project(self, hidden):
        return torch.cat((hidden, -hidden), dim=-1)


def _bank():
    backend = ReadoutBackend()
    backend.model.train()
    backend.model.parts[1].eval()
    return SimpleNamespace(backend=backend, parts=lambda: backend.model.parts)


ROWS = [Encoded([3, 0], [0]), Encoded([3, 0, 0, 0], [0, 0, 0])]
OPTIONS = dict(width=2, depth=4, device="cpu", seed=7, micro_batch=2, microbatch_tokens=6)


def test_atom_initialization_pairs_complete_weighted_readout_gradients():
    from looplora.loop_response_calibration import initialize_response_atoms

    bank = _bank()
    atoms, stats = initialize_response_atoms(bank, ROWS, rank=2, auxiliary_depth_weight=.5, **OPTIONS)
    for left, right in atoms:
        torch.testing.assert_close(left.T @ left, torch.eye(2))
        torch.testing.assert_close(right.T @ right, torch.eye(2))
        first = left[:, 0].outer(right[:, 0]).abs()
        second = left[:, 1].outer(right[:, 1]).abs()
        torch.testing.assert_close(first, torch.tensor([[0., 0.], [1., 0.]]))
        torch.testing.assert_close(second, torch.tensor([[0., 1.], [0., 0.]]))
    assert stats["tokens"] == 4
    assert stats["batches"] == 2
    torch.testing.assert_close(torch.tensor(stats["gradient_energy_by_round"]),
                               1.25 * torch.tensor([1.5, 1.5, 1.4, 1.4]).square())
    assert stats["gradient_tied_to_diagonal"] < 1e-12


def test_snapshot_cores_keep_the_same_signed_score_across_parts_and_loops():
    from looplora.loop_response_calibration import calibrate_response

    bank = _bank()
    with torch.no_grad():
        snapshots, stats = calibrate_response(bank, ROWS, **OPTIONS)
        repeated, _ = calibrate_response(bank, ROWS, **OPTIONS)
    assert stats["tokens_by_depth"] == {2: 4, 4: 4}
    assert stats["batches"] == 2
    assert bank.backend.model.training
    assert not bank.parts()[1].training
    assert not bank.backend.calibrating
    template = torch.zeros(4, 2, 2)
    template[0, 1, 0], template[1, 1, 0] = 1., -1.
    template[2, 0, 1], template[3, 0, 1] = 1.4, -1.4
    for depth in (2, 4):
        expected = template.clone()
        expected[depth:] = 0
        coefficients = []
        for (scale, snapshot, again) in zip((1., .5), snapshots, repeated, strict=True):
            cores = snapshot["cores"][depth]
            assert cores.shape == (2, 4, 2, 2)
            assert cores.dtype == torch.float32 and cores.device.type == "cpu"
            assert torch.count_nonzero(cores[:, depth:]) == 0
            torch.testing.assert_close(cores, again["cores"][depth])
            dense = torch.einsum("op,stpq,iq->stoi", snapshot["left"], cores, snapshot["right"]) / scale
            coefficient = dense[:, 0, 1, 0]
            torch.testing.assert_close(dense, coefficient[:, None, None, None] * expected)
            coefficients.append(coefficient)
        torch.testing.assert_close(*coefficients)
        torch.testing.assert_close(coefficients[0][0].abs(), torch.tensor(.5))
        normalized_sum = abs(float(coefficients[0][1])) * 2
        assert min(abs(normalized_sum - magnitude) for magnitude in (1., 3.)) < 1e-5
