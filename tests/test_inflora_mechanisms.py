from dataclasses import replace

import pytest
import torch

from looplora.backends import load_backend
from looplora.inflora import Subspace
from looplora.run import Config, configuration_settings
from looplora.training import AdapterBank, METHODS, Encoded, train_stage


def make_bank(method):
    backend = load_backend("toy", "cpu", torch.float32)
    return AdapterBank(backend, METHODS[method], 4, 2., "zero")


def test_route_terminal_controls_training_and_commits_soft_branches():
    bank = make_bank("spectral_inflora")
    covariances = {name: torch.diag(torch.linspace(2., 1., layer.base.in_features))
                   for name, layer in bank.layers.items()}
    bank.start_task(8, covariances=covariances)
    config = Config("manifest", "run", "order1", model="toy", method="spectral_inflora", continuation="zero")
    shared = replace(config, spectral_gamma=.5)
    shared.validate()
    assert "spectral_gamma" not in configuration_settings(config)
    assert configuration_settings(shared)["spectral_gamma"] == .5
    rows = [Encoded([1, 3, 4], [4]) for _ in range(2)]
    phases = []
    info = train_stage(bank, rows, device="cpu", depth=4, seed=9, micro_batch=1, effective_batch=1,
                       epochs=2, learning_rate=5e-4, strength=0., stage=1, auxiliary_depth_weight=.2,
                       spectral_gamma=.5,
                       report=lambda row: phases.append(bank.parts()[0].active.gamma) if "routing" in row else None)
    assert phases[:3] == [0., .25, .5]
    assert info["spectral"]["terminal_gamma"] == .5
    bank.finish_task(spectral_gamma=.5)
    state = bank.export()
    restored = make_bank("spectral_inflora")
    restored.restore(state)
    restored.set_folded(True)
    assert all(p.branches[0].gamma == .5 for p in restored.parts())
    for d in (2, 4):
        x = torch.tensor([[1, 3, 4]])
        torch.testing.assert_close(restored.backend.hidden(x, torch.ones_like(x), d),
                                   bank.backend.hidden(x, torch.ones_like(x), d))


def test_common_score_rows_preserve_cross_loop_cancellation():
    from looplora.inflora_memory import paired_probe_rows

    grad = torch.stack((torch.diag(torch.tensor([3., 1.])), torch.diag(torch.tensor([-3., 1.]))))
    diag, tied = paired_probe_rows(grad)
    torch.testing.assert_close(diag.T @ diag, torch.diag(torch.tensor([18., 2.], dtype=torch.float64)))
    torch.testing.assert_close(tied.T @ tied, torch.diag(torch.tensor([0., 4.], dtype=torch.float64)))


def test_history_replacement_matches_supported_dimension_without_null_vectors():
    from looplora.inflora_memory import select_matched_memories

    old = Subspace(torch.eye(4, dtype=torch.float64)[:, :2], "remove")
    old_cov = torch.diag(torch.tensor([4., 3., 2., 1.], dtype=torch.float64))
    diag = torch.diag(torch.tensor([18., 2., 1., .5], dtype=torch.float64))
    tied = torch.diag(torch.tensor([0., 4., 0., 0.], dtype=torch.float64))
    memory, info = select_matched_memories(old, old_cov, diag, tied, reserve=1)
    assert info["target"] == 2 and info["protected"] == 1 and info["tied_support"] == 1
    assert memory["activation"].vectors.shape[1] == memory["diag"].vectors.shape[1] == memory["tied"].vectors.shape[1]
    v = memory["tied"].vectors
    torch.testing.assert_close(v @ v.T, torch.diag(torch.tensor([0., 1., 0., 0.], dtype=torch.float64)))
    with pytest.raises(ValueError, match="support"):
        select_matched_memories(old, old_cov, diag, tied * 0, reserve=1)


def test_forward_kl_exact_for_identical_logits_and_asymmetric_for_changes():
    from looplora.inflora_study import token_readout

    a = torch.tensor([[1., -2., 3.], [1.5, 2., -4.]])
    b = torch.tensor([[2., 1., -3.], [1., 2.5, -.4]])
    y = torch.tensor([2, 1])
    nll, kl = token_readout(a, a, y)
    torch.testing.assert_close(kl, torch.zeros(2))
    torch.testing.assert_close(nll, torch.nn.functional.cross_entropy(a, y, reduction="none"))
    _, different = token_readout(a, b, y)
    torch.testing.assert_close(different, (a.softmax(-1) * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1))


def test_readout_covariances_use_paired_gradients_and_remove_hooks():
    from looplora.inflora_memory import shared_readout_covariances

    bank = make_bank("inflora")
    options = dict(device="cpu", micro_batch=1, width=4, seed=13)
    data = [Encoded([1, 5, 6, 7], [6, 7]), Encoded([1, 3, 4], [4])]
    before = {key: len(layer._forward_hooks) for key, layer in bank.layers.items()}
    stats, counts = shared_readout_covariances(bank, data, **options)
    assert counts == {2: 3, 4: 3}
    assert stats.keys() == bank.layers.keys()
    assert before == {key: len(layer._forward_hooks) for key, layer in bank.layers.items()}
    for diag, tied in stats.values():
        assert diag.trace() > 0 and tied.trace() > 0 and diag.dtype == tied.dtype == torch.float64
        assert not torch.allclose(diag, tied, atol=0., rtol=1e-4)
        torch.testing.assert_close(diag, diag.T)
        torch.testing.assert_close(tied, tied.T)
