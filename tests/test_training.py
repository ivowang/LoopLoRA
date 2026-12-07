import torch

from looplora.backends import load_backend
from looplora.spectral_fisher import calibrate_spectral
from looplora.training import AdapterBank, METHODS, encode_pair, train_stage


def test_registered_methods_cover_trace_comparisons_and_loop_schedules():
    assert set(METHODS) == {
        "looplora_spectral", "spectral_inflora", "lora", "sd_lora", "o_lora", "inflora", "frozen",
        "spectral_inflora_shared", "spectral_inflora_gain", "spectral_inflora_learned", "inflora_residual",
        "loop_response", "loop_response_diagonal", "loop_response_tied", "loop_response_tied_diagonal",
    }


def test_joint_spectral_stage_calibrates_and_protects_its_frozen_history():
    torch.manual_seed(3)
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["looplora_spectral"], train_depth=4, half_life=2)
    records = [{"prompt": "a=", "target": "0"}, {"prompt": "b=", "target": "1"}]
    examples = [encode_pair(backend.tokenizer, row, 16) for row in records]
    settings = dict(device="cpu", depth=4, micro_batch=1, effective_batch=1, epochs=2,
                    learning_rate=0.005, strength=0.1)
    bank.start_task(4)
    first = train_stage(bank, examples, seed=3, stage=1, **settings)
    assert first["updates"] == 4 and first["tokens"] == 8
    bank.finish_task()
    calibration = calibrate_spectral(bank, examples, device="cpu", depth=4, seed=6, micro_batch=2,
                                     width=4, sketch_rank=4)
    assert calibration["tokens"] == 4
    assert 0 < calibration["captured_trace_sum"] <= calibration["trace_sum"]
    for part in bank.parts():
        history, = part.history
        assert torch.isfinite(history["basis"]).all()
        assert torch.isfinite(history["values"]).all()
        assert history["values"].min() >= 0

    before = bank.export()
    restored = AdapterBank(load_backend("toy", "cpu", torch.float32), bank.method, 4, 2)
    restored.restore(before)
    restored.start_task(4)
    info = train_stage(restored, examples, seed=4, stage=2, **settings)
    assert info["mean_weighted_regularizer"] > 0
    restored.finish_task()
    for old, new in zip(bank.parts(), restored.parts(), strict=True):
        for name in ("a", "b", "sigma"):
            torch.testing.assert_close(getattr(old.branches[0], name), getattr(new.branches[0], name),
                                       atol=0, rtol=0)
        assert new.history[0]["trace"] == old.history[0]["trace"]
        for name in ("basis", "values"):
            torch.testing.assert_close(new.history[0][name], old.history[0][name], atol=0, rtol=0)
