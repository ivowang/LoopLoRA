from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch

from looplora.backends import load_backend
from looplora.training import AdapterBank, Encoded, METHODS


probe = import_module("experiments.trace-native-ce-seed11.fisher_forward_efficiency")


def test_shared_fisher_forward_preserves_draws_and_gradients(monkeypatch):
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["shared_fisher_lora"], 3, 2.0, "last", 1.0)
    bank.start_task(8)
    bank.finish_task()
    config = SimpleNamespace(device="cpu", shared_fisher_readouts=(2, 3, 2, 3, 2, 3),
                             calibration_batch=2, probe_width=8, shared_fisher_rank=24)
    samples = [Encoded([1, 6, 7, 8, 2], [8, 2]), Encoded([1, 11, 2], [2])]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def evaluate(mode):
        with patch.object(backend, "hidden", wraps=backend.hidden) as hidden:
            observations, _ = probe.trial(mode, bank, config, samples, seed=17)
        return observations, hidden.call_count

    original, original_calls = evaluate("original")
    reused, reused_calls = evaluate("reuse-forward")

    assert (original_calls, reused_calls) == (6, 2)
    assert original["observations"] == reused["observations"] == 6
    assert original["target_tokens"] == reused["target_tokens"] == 18
    for field in ("sampled_tokens_sha256", "gradients_sha256", "summaries_sha256", "rng_states_sha256"):
        assert original[field] == reused[field]
    assert all(part.probe is None for part in bank.parts())
