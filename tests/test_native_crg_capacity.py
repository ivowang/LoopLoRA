from importlib import import_module
import random
from types import SimpleNamespace

import pytest

from looplora import training

probe = import_module("experiments.trace-native-ce-seed11.crg_capacity")


def test_profile_scans_all_seeded_epochs_and_keeps_the_entire_heaviest_group():
    cfg = SimpleNamespace(seed=11, effective_batch=4, micro_batch=3, microbatch_tokens=24, epochs=3)
    examples = [training.Encoded([i] * n, [i] * m) for i, (n, m) in enumerate(
        [(18, 1), (2, 1), (3, 1), (14, 2), (6, 5), (7, 6), (4, 2), (6, 3),
         (8, 3), (8, 1), (4, 1), (14, 1), (7, 2), (12, 2), (10, 4), (12, 6)])]
    chosen, profile = probe.stress_groups(examples, cfg, 7)
    rng = random.Random(11 * 1009 + 7)
    reference = [group for _ in range(3) for group in training.batch_groups(examples, 4, rng)]
    batches = [list(training.microbatches(group, 3, 24)) for group in reference]
    assert chosen[0] == reference[0]
    assert profile["groups"] == 12
    assert profile["microbatches"] == sum(map(len, batches))
    assert profile["train_tokens"] == sum(len(x.target_ids) for x in examples) * 3
    assert profile["padded_tokens"] == sum(len(b) * max(len(x.ids) for x in b) for g in batches for b in g)
    assert len(chosen) == 4
    for index, name in enumerate(("positions", "targets", "attention"), start=1):
        def cost(batch):
            length = max(len(x.ids) for x in batch)
            return {"positions": length * len(batch), "targets": sum(len(x.target_ids) for x in batch),
                    "attention": len(batch) * length**2}[name]
        peak = max(cost(b) for g in batches for b in g)
        assert profile[name]["value"] == peak
        assert chosen[index] in reference
        assert max(cost(b) for b in training.microbatches(chosen[index], 3, 24)) == peak


def test_capacity_probe_refuses_an_unleased_or_mismatched_device(monkeypatch):
    monkeypatch.setattr(probe.worker, "inherited", lambda _: False)
    with pytest.raises(ValueError, match="lease"):
        probe.check_gpu(1)
    monkeypatch.setattr(probe.worker, "inherited", lambda _: True)
    monkeypatch.setattr(probe.worker.BASE.SCHEDULER, "gpu_inventory", lambda: {1: (3, True)})
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="device"):
        probe.check_gpu(1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    probe.check_gpu(1)
    with pytest.raises(ValueError):
        probe.check_gpu(4)


@pytest.mark.parametrize("method", ["lora", "o_lora", "sd_lora"])
def test_capacity_probes_run_real_optimizer_updates_in_memory_and_restore_the_base(tmp_path, method):
    from looplora.backends import ByteTokenizer, ToyBackend, ToyLM
    from looplora.run import Config
    from torch import equal

    cfg = Config("", str(tmp_path), "", model="toy", method=method, train_depth=3, device="cpu",
                 effective_batch=4, micro_batch=2, epochs=3, rank=2)
    backend = ToyBackend(ToyLM(width=16), ByteTokenizer())
    weights = {k: v.detach().clone() for k, v in backend.model.state_dict().items()}
    examples = [training.Encoded([i, 5, 4], [4]) for i in range(4, 12)]
    groups, _ = probe.stress_groups(examples, cfg, 1)
    sampler = training.batch_groups
    records = probe.exercise(backend, cfg, [groups, groups])
    assert [(r["updates"], r["tokens"]) for r in records] == [(4, 16), (4, 16)]
    assert training.batch_groups is sampler and not any(tmp_path.iterdir())
    assert all(equal(weights[k], v) for k, v in backend.model.state_dict().items())
    assert not any(p.requires_grad for p in backend.model.parameters())


def test_profile_checks_each_stage_against_the_full_budget_before_subsampling():
    cfg = SimpleNamespace(epochs=3, effective_batch=16)
    tokens = {"train": {"examples": 1600, "target_tokens": 4334}}
    profile = {"groups": 300, "train_tokens": 13002, "padded_tokens": 355568}
    reference = {"updates": 300, "tokens": 13002, "padded_tokens": 355568}
    probe.check_profile(cfg, profile, tokens, reference)
    for key in profile:
        with pytest.raises(ValueError):
            probe.check_profile(cfg, profile | {key: profile[key] + 1}, tokens, reference)
    with pytest.raises(ValueError):
        probe.check_profile(cfg, profile, {"train": tokens["train"] | {"target_tokens": 4335}}, reference)


def test_equal_size_batches_favor_the_heavier_vocabulary_projection():
    cfg = SimpleNamespace(seed=11, effective_batch=1, micro_batch=1, microbatch_tokens=8, epochs=1)
    examples = [training.Encoded([1] * 8, [1] * n) for n in range(1, 8)]
    _, profile = probe.stress_groups(examples, cfg, 2)
    assert profile["positions"]["targets"] == profile["attention"]["targets"] == 7
