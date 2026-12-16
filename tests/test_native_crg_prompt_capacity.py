from importlib import import_module
import json
from pathlib import Path
import random

import pytest
import torch

from looplora import prompt_train, training
from looplora.backends import ByteTokenizer, ToyBackend, ToyLM
from looplora.prompt_runtime import PromptConfig
from looplora.run import Config


def config(root, method="coda-prompt"):
    train = Config(str(root / "manifest.json"), str(root / "formal"), "algorithmic",
                   model="toy", method="lora", train_depth=3, device="cpu", micro_batch=4,
                   effective_batch=4, epochs=3, microbatch_tokens=28, calibration_cap=4)
    return PromptConfig(train, method, .002, length=3, components=2, head_rank=2)


def test_prompt_capacity_replays_all_epochs_with_real_prefixed_batch_boundaries(tmp_path):
    probe = import_module("experiments.trace-native-ce-seed11.crg_prompt_capacity")
    cfg = config(tmp_path)
    examples = [prompt_train.PromptExample([i] * (4 + i % 9), [i] * (i % 3 + 1)) for i in range(28)]
    rng = random.Random(cfg.training.seed * 1009 + 7)
    groups = [g for _ in range(3) for g in training.batch_groups(examples, 4, rng)]
    batches = [b for g in groups for b in prompt_train.split_prompt_batch(g, 4, 28, cfg.length)]
    chosen, info = probe.prompt_groups(examples, cfg, 7)
    assert len(chosen) == 4 and chosen[0] == groups[0]
    assert all(group in groups for group in chosen)
    assert info["groups"] == len(groups) and info["microbatches"] == len(batches)
    assert info["train_tokens"] == 3 * sum(len(x.target_ids) for x in examples)
    lengths = [(len(b), max(len(x.ids) for x in b) + cfg.length) for b in batches]
    assert info["padded_tokens"] == sum(n * length for n, length in lengths)
    assert info["positions"]["value"] == max(n * length for n, length in lengths)
    assert info["attention"]["value"] == max(n * length ** 2 for n, length in lengths)
    assert info["targets"]["value"] == max(sum(len(x.target_ids) for x in b) for b in batches)
    for group, metric in zip(chosen[1:], ("positions", "targets", "attention"), strict=True):
        actual = list(prompt_train.split_prompt_batch(group, 4, 28, cfg.length))
        ref = info[metric]
        batch = actual[ref["microbatch"] - 1]
        assert group == groups[(ref["epoch"] - 1) * 7 + ref["update"] - 1]
        assert len(batch) == ref["size"]
        assert max(len(x.ids) for x in batch) + cfg.length == ref["length"]
        assert sum(len(x.target_ids) for x in batch) == ref["targets"]
    examples[0].ids = [1] * 26
    with pytest.raises(ValueError, match="budget"):
        probe.prompt_groups(examples, cfg, 7)


def test_query_stress_keeps_real_source_batches_and_includes_both_peaks(tmp_path):
    probe = import_module("experiments.trace-native-ce-seed11.crg_prompt_capacity")
    cfg = config(tmp_path)
    # Official sorted batches for a budget of 28 are 4x2, 4x7, 2x10, 1x24, 1x25.
    sources = [[i] * n for i, n in enumerate([2, 7, 2, 25, 7, 1, 10, 24, 7, 2, 9, 7])]
    expected = [[5, 0, 2, 9], [1, 4, 8, 11], [10, 6], [7], [3]]
    assert probe.query_groups(sources, cfg.training, {0, 6}) == [
        expected[i] for i in (0, 1, 2, 4)]
    # Selecting only the smallest batch would omit both query maxima without explicit coverage.
    assert probe.query_groups(sources, cfg.training, {0}) == [
        expected[i] for i in (0, 1, 4)]
    sources[3] = [3] * 29
    with pytest.raises(ValueError, match="budget"):
        probe.query_groups(sources, cfg.training, {0})


@pytest.mark.parametrize("method", ["coda-prompt", "hide-prompt"])
def test_prompt_stress_preserves_frozen_model_and_uses_fresh_prompt_history(tmp_path, method):
    probe = import_module("experiments.trace-native-ce-seed11.crg_prompt_capacity")

    class Decoder(ToyLM):
        def get_input_embeddings(self):
            return self.embed

    class Backend(ToyBackend):
        def hidden(self, ids, attention_mask, depth):
            assert not self.model.training and not torch.is_grad_enabled() and depth == 3
            return super().hidden(ids, attention_mask, depth)

        def hidden_from_embeds(self, inputs, mask, depths):
            assert depths == (3,)
            return ((inputs * mask[..., None]).cumsum(1),)

    backend = Backend(Decoder(width=16), ByteTokenizer())
    original = {k: v.clone() for k, v in backend.model.state_dict().items()}
    cfg = config(tmp_path, method)
    tasks = ["first", "second"]
    Path(cfg.training.manifest).write_text(json.dumps({"orders": {"algorithmic": tasks}}))
    audit = {}
    for task in tasks:
        directory = tmp_path / task
        directory.mkdir()
        rows = [json.dumps({"prompt": "p" * (i % 4 + 1) + str(i), "target": "t"}) for i in range(8)]
        for split in ("train", "calibration"):
            (directory / f"{split}.jsonl").write_text("\n".join(rows))
        audit[task] = {"train": {"examples": 8, "target_tokens": 16},
                       "calibration": {"examples": 4, "target_tokens": 8}}
    sampler = prompt_train.batch_groups
    plan = probe.plan_updates(backend, cfg, audit)
    records = probe.exercise(backend, cfg, plan, audit)
    assert [(r["task"], r["updates"], r["tokens"]) for r in records] == [
        ("first", 4, 32), ("second", 4, 32)]
    assert all(r["auxiliary_loss"] == 0 for r in records)
    if method == "hide-prompt":
        assert [r["tap_steps"] for r in records] == [16, 32]
        assert [r["calibration_target_tokens"] for r in records] == [8, 8]
    else:
        assert all(r["queries"] > 0 for r in records)
    assert prompt_train.batch_groups is sampler and cfg.training.epochs == 3
    assert not Path(cfg.training.run_dir).exists()
    assert all(torch.equal(original[k], v) for k, v in backend.model.state_dict().items())
    audit["first"]["train"]["target_tokens"] += 1
    with pytest.raises(ValueError, match="budget"):
        probe.plan_updates(backend, cfg, audit)
