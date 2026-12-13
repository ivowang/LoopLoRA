import torch
from torch import nn

from looplora.adapters import Basis
from looplora.backends import load_backend
from looplora.run import Config
from looplora.spectral_fisher import calibrate_spectral, penalty
from looplora.training import AdapterBank, METHODS, encode_pair, make_adapter
from looplora.vllm_backend import projection_state


def make_part(method):
    base = nn.Linear(8, 8, bias=False)
    basis = Basis("independent", 4, continuation="zero")
    part = make_adapter(base, METHODS[method], basis, lambda: 1).parts["all"]
    part.start_task(8)
    return base, basis, part


def test_reverse_routing_swaps_bands_and_preserves_their_spectral_coordinates():
    _, _, forward = make_part("looplora_spectral")
    base, basis, reverse = make_part("looplora_spectral_reverse")
    with torch.no_grad():
        forward.active.a.copy_(torch.eye(8))
        forward.active.b.copy_(torch.diag(torch.arange(8., 0., -1)))
        reverse.active.load_state_dict(forward.active.state_dict())
    for part in (forward, reverse):
        part.begin_spectral()
        part.set_transition(.5)
    x = torch.arange(1., 9.).unsqueeze(0)
    for depth in range(1, 5):
        torch.testing.assert_close(forward(x, depth), reverse(x, 5 - depth))
    forward.finish_task()
    reverse.finish_task()
    torch.testing.assert_close(forward.branches[0].sigma, reverse.branches[0].sigma)
    _, restored = projection_state(base.weight, {"all": reverse.export()},
                                    METHODS["looplora_spectral_reverse"], basis, 4)
    for depth, (a, b) in enumerate(restored, 1):
        torch.testing.assert_close(x @ a.T @ b.T, reverse(x, depth))


def test_bandwise_qr_allows_overlap_after_the_ramp_while_retaining_global_sigma_order():
    base, basis, part = make_part("looplora_spectral_bandwise")
    part.begin_spectral()
    columns = torch.eye(8)[:, :2].repeat(1, 4)
    with torch.no_grad():
        part.active.a.copy_(columns.T)
        part.active.b.copy_(columns)
    part.set_transition(.5)
    part.project_parameters()
    torch.testing.assert_close(part.active.b.T @ part.active.b, torch.eye(8))
    part.set_transition(1.)
    with torch.no_grad():
        part.active.a.copy_(columns.T)
        part.active.b.copy_(columns)
        part.active.sigma.copy_(torch.tensor([7., 6., 4., 3., 5., 4., 2., 1.]))
    part.project_parameters()
    assert part.active.b[:, 0].dot(part.active.b[:, 2]) > .99
    for a, b in zip(part.active.a.split(2), part.active.b.split(2, dim=1), strict=True):
        torch.testing.assert_close(a @ a.T, torch.eye(2))
        torch.testing.assert_close(b.T @ b, torch.eye(2))
    assert torch.all(part.active.sigma[:-1] >= part.active.sigma[1:])
    part.finish_task()
    _, restored = projection_state(base.weight, {"all": part.export()},
                                    METHODS["looplora_spectral_bandwise"], basis, 4)
    x = torch.arange(1., 9.).unsqueeze(0)
    for depth, (a, b) in enumerate(restored, 1):
        torch.testing.assert_close(x @ a.T @ b.T, part(x, depth))


def test_diagonal_bank_keeps_three_readout_calibration_and_selects_block_diagonal_loss():
    method = "looplora_spectral_diagonal"
    config = Config("manifest", "run", "order1", model="toy", method=method,
                    continuation="zero", spectral_fisher_depths=(2, 3, 4))
    config.validate()
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS[method], 4, 2., "zero")
    bank.start_task(8)
    bank.finish_task()
    assert bank.requires_calibration()
    examples = [encode_pair(backend.tokenizer, {"prompt": "x=", "target": "2"}, 16)]
    result = calibrate_spectral(bank, examples, device="cpu", depth=4, seed=4, micro_batch=1,
                                width=2, sketch_rank=4, readout_depths=config.spectral_fisher_depths)
    assert result["tokens_by_depth"] == {2: 2, 3: 2, 4: 2}
    bank.start_task(8)
    with torch.no_grad():
        for part in bank.parts():
            part.active.b.normal_()
    torch.testing.assert_close(bank.penalty(), penalty(bank.parts(), diagonal=True))
    assert not torch.isclose(bank.penalty(), penalty(bank.parts()))
