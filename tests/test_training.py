import torch

from looplora.backends import load_backend
from looplora.training import AdapterBank, METHODS, calibrate, encode_pair, train_stage


def test_stage_updates_bank_and_stores_finite_fisher():
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["looplora"], train_depth=2, half_life=2)
    records = [{"id": "a", "prompt": "a=", "target": "0"},
               {"id": "b", "prompt": "b=", "target": "1"}]
    examples = [encode_pair(backend.tokenizer, x, 16) for x in records]
    bank.start_task(2)
    info = train_stage(bank, examples, device="cpu", depth=2, seed=3, micro_batch=2,
                       effective_batch=2, epochs=2, learning_rate=0.005, strength=0, stage=1)
    assert info["updates"] == 2 and info["tokens"] == 8
    bank.finish_task()
    values = calibrate(bank, examples, device="cpu", depth=2, seed=6, micro_batch=2, width=4)
    assert values["tokens"] == 4
    for part in bank.parts():
        assert torch.isfinite(part.history).all()
        assert part.history.trace() > 0
        assert torch.linalg.eigvalsh(part.history).min() >= -1e-6
    checkpoint = bank.export()
    new_backend = load_backend("toy", "cpu", torch.float32)
    restored = AdapterBank(new_backend, METHODS["looplora"], 2, 2)
    restored.restore(checkpoint)
    for old, new in zip(bank.parts(), restored.parts()):
        torch.testing.assert_close(old.dense_endpoints(), new.dense_endpoints())
        torch.testing.assert_close(old.history, new.history)
