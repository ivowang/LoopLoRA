from collections import Counter
from importlib import import_module
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from looplora import training
from looplora.backends import load_backend

mix = import_module("experiments.mixed-lora-seed11.protocol")


@pytest.mark.parametrize("bench,epochs,counts,sizes,coverage,cuts", [
    ("trace", 5, [1000]*5 + [154, 893, 1000], {16: 436, 8: 6, 10: 1, 13: 1}, {7: 290, 8: 154},
     [315, 630, 945, 1260, 1575, 1625, 1905, 2220]),
    ("crg", 3, [1600]*10, {16: 1000}, {10: 1000}, list(range(300, 3001, 300))),
])
def test_offline_schedule(bench, epochs, counts, sizes, coverage, cuts, tmp_path):
    plans = []
    for model in ("ouro", "inkling"):
        cfg, tasks, history = mix.reference(model, bench, tmp_path)
        assert (cfg.method, cfg.rank, cfg.seed, cfg.learning_rate) == ("lora", 8, 11, .0003)
        assert cfg.depths == [cfg.train_depth] and cfg.train_depth == (4 if model == "ouro" else 3)
        assert cfg.auxiliary_depth_weight == 0 and cfg.epochs == epochs and cfg.effective_batch == 16
        assert [row["task"] for row in history] == tasks
        assert [row["train_examples"] for row in history] == counts
        assert list(accumulate(row["updates"] for row in history)) == cuts
        plans.append(mix.plan(counts, cfg.effective_batch, cfg.epochs, cfg.seed))
    assert plans[0] == plans[1]
    assert plans[0][0] != plans[0][1]
    assert plans[0][0] != mix.plan(counts, 16, 1, 12)[0]
    for epoch in plans[0]:
        assert Counter(map(len, epoch)) == sizes
        assert Counter(len(set(t for t, i in g)) for g in epoch) == coverage
        assert sorted(pair for group in epoch for pair in group) == [
            (t, i) for t, count in enumerate(counts) for i in range(count)]
        for group in epoch:
            per_task = Counter(t for t, i in group)
            if bench == "trace":
                assert per_task[5] <= 1 and max(per_task.values()) <= 3
                assert all(per_task[t] >= (2 if len(group) == 16 else 1) for t in range(8) if t != 5)
            else:
                assert set(per_task.values()) == {1, 2}


def plain_bank():
    torch.manual_seed(11)
    backend = load_backend("toy", "cpu", torch.float32)
    bank = training.AdapterBank(backend, training.METHODS["lora"], 4, 2)
    torch.manual_seed(11100)
    bank.start_task(8)
    return bank


def test_mixed_update_matches_plain_lora_and_resume():
    runner = import_module("experiments.mixed-lora-seed11.worker")
    ref = plain_bank()
    groups = [[training.encode_pair(ref.backend.tokenizer, {"prompt": p, "target": t}, 64)
              for p, t in pairs] for pairs in [
                  [("a", "b"), ("cd", "efg"), ("hi", "jklmn")],
                  [("o", "pr"), ("st", "u"), ("vw", "xyz")]]]
    cfg = SimpleNamespace(learning_rate=.0003, device="cpu", train_depth=4, micro_batch=2,
                          microbatch_tokens=16)
    with patch.object(training, "batch_groups", return_value=groups):
        training.train_stage(ref, sum(groups, []), seed=11100, stage=1, epochs=1, effective_batch=3,
                             strength=0., depth=4, device="cpu", micro_batch=2, microbatch_tokens=16,
                             learning_rate=.0003)
    observed = plain_bank()
    opt = runner.optimizer(observed, cfg)
    runner.update(observed, opt, groups[0], cfg)
    restored = plain_bank()
    restored.restore(observed.export())
    restored.start_task(8)
    new_opt = runner.optimizer(restored, cfg)
    new_opt.load_state_dict(opt.state_dict())
    runner.update(restored, new_opt, groups[1], cfg)
    torch.testing.assert_close(ref.export(), restored.export(), rtol=0, atol=0)


def test_final_interval_only_published_after_runtime_verification(tmp_path):
    runner = import_module("experiments.mixed-lora-seed11.worker")
    cfg = SimpleNamespace(learning_rate=.0003, device="cpu", train_depth=4, micro_batch=2, microbatch_tokens=16,
                          method="lora", seed=11, rank=8, run_dir=str(tmp_path), half_life=2.,
                          continuation="last", survival=.5)
    backend = load_backend("toy", "cpu", torch.float32)
    examples = [[training.encode_pair(backend.tokenizer, {"prompt": "a", "target": s}, 16)]
                for s in ("b", "c")]
    history = [{"trainable_parameters": sum(p.numel() for p in plain_bank().backend.model.parameters()
                                             if p.requires_grad), "tokens": 8, "example_exposures": 4}]
    meta = {"budget_cuts": [1, 2], "config": {}, "evaluation": {}}
    with patch.object(runner, "encode", return_value=examples), patch.object(torch.cuda, "get_rng_state",
             return_value=torch.zeros(1)), patch.object(torch.cuda, "max_memory_allocated", return_value=0):
        result = runner.fit(backend, cfg, meta, history, [[[(0, 0), (1, 0)], [(1, 0), (0, 0)]]])
    assert len(result["rows"]) == 2
    resume = torch.load(tmp_path / "resume.pt", weights_only=True)
    assert len(resume["rows"]) == 1
    assert len(mix.read(tmp_path / "progress.json")["rows"]) == 1
