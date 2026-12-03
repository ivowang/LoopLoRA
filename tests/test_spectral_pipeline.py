import json

import pytest
import torch

from looplora.backends import load_backend
from looplora.run import (
    Config, configuration_settings, dataset_hash, evaluation_records, eval_plan, read_spectral_reference,
    run, signature_for_evaluation,
)
from looplora.training import AdapterBank, METHODS, encode_pair, microbatches, train_stage


def test_joint_readouts_match_individual_forwards():
    backend = load_backend("toy", "cpu", torch.float32)
    ids = torch.tensor([[1, 15, 81], [1, 9, 0]])
    mask = (ids != 0).long()
    shallow, deep = backend.hidden_at_depths(ids, mask, (2, 4))
    assert backend.calls == [1, 2, 3, 4]
    torch.testing.assert_close(shallow, backend.hidden(ids, mask, 2))
    torch.testing.assert_close(deep, backend.hidden(ids, mask, 4))


def test_development_excludes_normalized_test_duplicates(tmp_path):
    task = tmp_path / "ScienceQA"
    task.mkdir()
    for split, rows in {
        "dev": [{"id": "a", "prompt": "Cafe\u0301   B"}, {"id": "c", "prompt": "C"}],
        "test": [{"id": "b", "prompt": "Café\nB"}],
    }.items():
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (task / f"{split}.jsonl").write_text(text)
    manifest = tmp_path / "manifest.json"
    config = Config(str(manifest), str(tmp_path), "order1", eval_split="dev",
                    exclude_test_prompt_duplicates=True)
    assert [row["id"] for row in evaluation_records(config, manifest, "ScienceQA", 4)] == ["c"]
    config.eval_split = "test"
    assert [row["id"] for row in evaluation_records(config, manifest, "ScienceQA", 4)] == ["b"]


def test_spectral_training_finishes_hard_schedule_and_restores():
    torch.manual_seed(8)
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["spectral_unprotected"], 4, 2.0, "zero")
    examples = [encode_pair(backend.tokenizer, {"prompt": "2+2=", "target": "4"}, 32)]
    bank.start_task(8)
    info = train_stage(bank, examples, device="cpu", depth=4, seed=13, micro_batch=1,
                       effective_batch=1, epochs=4, learning_rate=0.001, strength=0, stage=1,
                       auxiliary_depth_weight=0.2)
    assert info["spectral"]["hard_updates"] == 2
    assert info["auxiliary_loss"] > 0
    assert info["spectral"]["phase_norms"][0] > 0
    bank.finish_task()
    ids = torch.tensor([examples[0].ids])
    mask = torch.ones_like(ids)
    expected = backend.hidden(ids, mask, 4)
    other = load_backend("toy", "cpu", torch.float32)
    restored = AdapterBank(other, bank.method, 4, 2.0, "zero")
    restored.restore(bank.export())
    torch.testing.assert_close(other.hidden(ids, mask, 4), expected)


def test_spectral_config_validates_geometry_and_budget():
    config = Config("manifest", "run", "order1", method="looplora_spectral", continuation="zero")
    config.validate()
    config.rank = 6
    with pytest.raises(ValueError, match="rank"):
        config.validate()


def test_all_stages_evaluates_prior_tasks_as_well_as_next():
    config = Config("manifest", "run", "order1", eval_all_stages=True)
    order = ["a", "b", "c", "d"]
    assert eval_plan(config, order, 2)[4] == ["a", "b", "c"]


def test_microbatches_bound_padding_and_preserve_examples():
    backend = load_backend("toy", "cpu", torch.float32)
    rows = [encode_pair(backend.tokenizer, {"prompt": "x" * length, "target": "9"}, 32)
            for length in (1, 6, 7, 12, 30)]
    batches = list(microbatches(rows, 4, 32))
    assert [example for batch in batches for example in batch] == rows
    assert [len(batch) for batch in batches] == [3, 1, 1]
    assert all(len(batch) * max(len(example.ids) for example in batch) <= 32 for batch in batches)


def test_spectral_protection_fork_requires_a_compatible_calibrated_stage(tmp_path):
    source = Config("manifest", "one", "order1", method="looplora_spectral", continuation="zero",
                    strength=0., stage_limit=2)
    destination = Config("manifest", "two", "order1", method="spectral_diag", continuation="zero",
                         strength=10., stage_limit=2, initial_stage_checkpoint=str(tmp_path / "stage.pt"))
    evaluation = {"protocol": "fixed"}
    state = {"config": configuration_settings(source), "evaluation": evaluation,
             "done": 1, "steps": {"1": {"calibration": {"rank": 8}}},
             "scores": {"1": {str(depth): {} for depth in source.depths}}, "bank": {}}
    torch.save(state, destination.initial_stage_checkpoint)
    assert read_spectral_reference(destination, evaluation)["done"] == 1
    torch.save(state | {"scores": {}}, destination.initial_stage_checkpoint)
    with pytest.raises(ValueError, match="evaluated"):
        read_spectral_reference(destination, evaluation)
    torch.save(state, destination.initial_stage_checkpoint)
    destination.epochs = 5
    with pytest.raises(ValueError, match="configuration"):
        read_spectral_reference(destination, evaluation)


def test_sd_lora_updates_shared_amplitude_at_its_own_learning_rate():
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["sd_lora"], 4, 2.)
    bank.start_task(4)
    example = encode_pair(backend.tokenizer, {"prompt": "answer:", "target": "42"}, 32)
    info = train_stage(bank, [example], device="cpu", depth=4, seed=13, micro_batch=1, effective_batch=1,
                       epochs=1, learning_rate=.0001, sd_amplitude_lr=.008, strength=0, stage=1)
    amplitude = bank.parts()[0].branches[-1].c
    assert amplitude.abs().item() == pytest.approx(.008, rel=.001)
    assert all(part.branches[-1].c is amplitude for part in bank.parts())
    assert info["sd_lora"]["amplitude_learning_rate"] == .008


def test_deferred_training_publishes_stage_archives_before_test_evaluation(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": ["snli", "trec"]}}))
    for name in ("snli", "trec"):
        task = tmp_path / name
        task.mkdir()
        (task / "train.jsonl").write_text(json.dumps({"id": name, "prompt": "x", "target": "yes"}) + "\n")
    reference = tmp_path / "reference.json"
    target = tmp_path / "run"
    config = Config(str(manifest), str(target), "order1", model="toy", method="sd_lora",
                    depths=(2, 4), primary_depths=(4,), device="cpu", dtype="float32",
                    deferred_evaluation=True, frozen_reference=str(reference), max_length=32,
                    effective_batch=1, micro_batch=1)
    evaluation = signature_for_evaluation(config, dataset_hash(manifest))
    reference.write_text(json.dumps({"meta": {"evaluation": evaluation}, "scores": {"0": {}}}))
    training = run(config)
    assert training["done"] == 2
    assert "2" in training["steps"]
    assert (target / "stage-1.pt").is_file()
    assert (target / "stage-2.pt").is_file()
    assert (target / "training.json").is_file()
    assert not (target / "results.json").exists()
    assert not list(target.glob("evaluation-*"))
