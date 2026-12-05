import json
from pathlib import Path
import shutil

import pytest
import torch

from looplora.backends import load_backend
from looplora.run import Config, run
from looplora.training import AdapterBank, METHODS, encode_pair, train_stage


def assert_same_state(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            assert_same_state(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("method", ["o_lora", "inflora"])
def test_trace_baseline_trains_and_resumes_next_stage(tmp_path, method):
    order = ["C-STANCE", "FOMC", "MeetingBank"]
    for task in order[:2]:
        folder = tmp_path / task
        folder.mkdir()
        for split in ("train", "calibration", "test"):
            rows = [
                {"id": f"{task}-{split}-{i}", "prompt": f"{task} prompt {split} {i}", "target": target}
                for i, target in enumerate(("A", "B"))
            ]
            (folder / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": order}}))
    output = tmp_path / method
    config = Config(str(manifest), str(output), "order1", model="toy", method=method,
                    device="cpu", dtype="float32", rank=2, max_length=48,
                    micro_batch=2, effective_batch=2, max_new_tokens=1, stage_limit=2,
                    keep_stages=True, auxiliary_depth_weight=0.2, strength=0.5 if method == "o_lora" else 0)
    result = run(config)
    assert result["meta"]["order"] == order[:2]
    for step in result["steps"].values():
        assert step["updates"] == 1
        assert step["tokens"] == 4
        assert step["auxiliary_loss"] > 0
    if method == "o_lora":
        assert result["steps"]["1"]["mean_weighted_regularizer"] == 0
        assert result["steps"]["2"]["mean_weighted_regularizer"] > 0
    else:
        info = result["steps"]["2"]["inflora"]
        assert info["threshold"] == pytest.approx(.95 + .05 / len(order))
        assert info["min_rank"] == info["max_rank"] == 2
        assert info["initialize_tokens"] == info["memory_tokens"] > 0

    stage2 = output / "stage-2.pt"
    before = torch.load(stage2, weights_only=True)["bank"]
    shutil.copyfile(output / "stage-1.pt", output / "checkpoint.pt")
    stage2.unlink()
    (output / "results.json").unlink()
    resumed = run(config)
    assert_same_state(before, torch.load(stage2, weights_only=True)["bank"])
    assert resumed["summary"] == result["summary"]


def test_o_lora_weights_overlap_once_without_dividing_by_history():
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS["o_lora"], train_depth=4, half_life=2)
    for _ in range(3):
        bank.start_task(2)
        bank.finish_task()
    bank.start_task(2)
    overlap = float(bank.penalty().detach())
    assert overlap > 0
    example = encode_pair(backend.tokenizer, {"prompt": "question", "target": "A"}, 32)
    report = train_stage(bank, [example], device="cpu", depth=4, seed=11, micro_batch=1, effective_batch=1,
                         epochs=1, learning_rate=0.001, strength=0.5, stage=4)
    assert report["mean_weighted_regularizer"] == pytest.approx(0.5 * overlap)


def test_new_recipes_inherit_the_locked_full_and_development_protocols(tmp_path):
    from looplora.baseline_experiments import BUNDLE, baseline_configs
    from looplora.run import configuration_recipe

    manifest = tmp_path / "manifest.json"
    cache = tmp_path / "model"
    cases = (
        ("dev", BUNDLE / "development/sd-lora-5e-lr1e-3/config.json",
         {"o_lora": (.0003, .001), "inflora": (.0005, .001)}),
        ("formal", BUNDLE / "configs/sd-lora.json", {"o_lora": (.001,), "inflora": (.0005,)}),
    )
    method_keys = {"method", "learning_rate", "strength", "sd_amplitude_lr",
                   "run_dir", "manifest", "cache_dir", "frozen_reference"}
    for group, template, rates in cases:
        archived = json.loads(template.read_text())
        ordinary = {key: value for key, value in archived.items() if key not in method_keys}
        configs = baseline_configs(group, BUNDLE, tmp_path, manifest, cache, rates)
        for config in configs:
            assert {key: value for key, value in configuration_recipe(config).items() if key not in method_keys} == ordinary
            assert config.learning_rate in rates[config.method]
            assert config.strength == (.5 if config.method == "o_lora" else 0.)
            assert config.sd_amplitude_lr == 0.
            assert config.manifest == str(manifest)
            assert config.cache_dir == str(cache)


def test_development_selection_rejects_cross_version_resume(tmp_path):
    from looplora.baseline_experiments import BUNDLE, CANDIDATES, baseline_configs, select_development
    from looplora.reproduce import saved_settings
    from looplora.run import source_hash

    configs = baseline_configs("dev", BUNDLE, tmp_path, tmp_path / "manifest.json", tmp_path, CANDIDATES)
    path = tmp_path / "trace-o_lora-lr-0.0003" / "results.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"meta": {"config": saved_settings(configs[0]),
                                       "source_sha256": source_hash(), "initial_source_sha256": "another-revision"}}))
    with pytest.raises(ValueError, match="mixed source revisions"):
        select_development(BUNDLE, configs)


def test_development_selection_supports_running_lora_alone(tmp_path):
    from looplora.baseline_experiments import BUNDLE, DEVELOPMENT_REFERENCE, baseline_configs, select_development
    from looplora.reproduce import saved_settings
    from looplora.run import source_hash

    configs = baseline_configs("dev", BUNDLE, tmp_path, tmp_path / "manifest.json", tmp_path,
                               {"lora": (.0003, .001)})
    reference_path = BUNDLE / DEVELOPMENT_REFERENCE / "results.json"
    for config in configs:
        result = json.loads(reference_path.read_text())
        result["meta"].update(config=saved_settings(config), source_sha256=source_hash())
        result["meta"].pop("initial_source_sha256", None)
        path = Path(config.run_dir) / "results.json"
        path.parent.mkdir()
        path.write_text(json.dumps(result))

    selection = select_development(BUNDLE, configs)
    assert set(selection["candidates"]) == {"lora"}
    assert selection["chosen"]["lora"]["learning_rate"] == .0003
