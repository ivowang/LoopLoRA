import hashlib
import importlib.util
import json

import pytest

from looplora.data import ORDERS
from looplora.run import Config, signature_for_evaluation


@pytest.fixture
def manifest(tmp_path):
    root = tmp_path / "data"
    tasks = ORDERS["trace"]["order1"]
    entries = {}
    for task in tasks:
        task_dir = root / task
        task_dir.mkdir(parents=True)
        splits = {}
        for split in ("train", "calibration", "dev", "test"):
            source = "train" if split == "calibration" else split
            row = {"id": f"{task}-{split}", "prompt": split, "target": "answer"}
            content = (json.dumps(row) + "\n").encode()
            (task_dir / f"{split}.jsonl").write_bytes(content)
            splits[split] = {"count": 1, "sha256": hashlib.sha256(content).hexdigest(), "source_split": source}
        entries[task] = {"splits": splits}
    path = root / "manifest.json"
    path.write_text(json.dumps({"suite": "trace", "seed": 11, "orders": {"order1": list(tasks)}, "tasks": entries}))
    return path


def prepare(group, tmp_path, manifest, *options, queue=None):
    assert importlib.util.find_spec("looplora.spectral_experiments") is not None
    from looplora.spectral_experiments import main

    queue = queue or tmp_path / group
    main([group, "--manifest", str(manifest), "--queue", str(queue), "--runs", str(tmp_path / "runs"), *options])
    return queue


def configs(queue):
    return [Config(**json.loads(path.read_text())) for path in sorted(queue.glob("*.json"))]


def test_dev_uses_the_first_two_tasks_and_the_same_reference_protocol(tmp_path, manifest):
    dev = prepare("dev", tmp_path, manifest, "--inline-reference")
    frozen, = configs(prepare("dev-frozen", tmp_path, manifest))
    arms = configs(dev)

    assert {c.method for c in arms} == {"looplora_spectral", "sd_lora"}
    assert all(c.order == "order1" and c.stage_limit == 2 and c.eval_split == "dev" for c in [frozen, *arms])
    assert all(c.exclude_test_prompt_duplicates and c.eval_cap == 0 for c in [frozen, *arms])
    assert all(c.depths == c.primary_depths == [2, 4] for c in [frozen, *arms])
    assert all(c.rank == 8 and c.seed == 11 and c.train_depth == 4 for c in arms)
    assert all(c.epochs == 3 and c.effective_batch == 16 and c.max_length == 2048 for c in arms)
    assert all(c.keep_stages and c.auxiliary_depth_weight == 0.2 for c in arms)
    assert all(c.continuation == "zero" for c in arms if c.method == "looplora_spectral")
    assert all(c.spectral_sigma_lr_scale == 20 and c.spectral_history_rank == 24 for c in arms)
    assert all(c.frozen_reference is None for c in arms)
    assert frozen.method == "frozen" and frozen.frozen_reference is None
    provenance = json.loads((dev / "provenance.jsonl").read_text())
    assert provenance["tasks"] == ["C-STANCE", "FOMC"]
    assert provenance["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert provenance["evaluation"] == signature_for_evaluation(frozen, provenance["manifest_sha256"])


def test_full_trace_records_selection_and_matches_frozen_evaluation(tmp_path, manifest):
    decision = tmp_path / "dev-selection.txt"
    decision.write_text("Selected after development only.\n")
    frozen, = configs(prepare("trace-frozen", tmp_path, manifest))
    evaluation = signature_for_evaluation(frozen, hashlib.sha256(manifest.read_bytes()).hexdigest())
    reference = tmp_path / "frozen.json"
    reference.write_text(json.dumps({
        "meta": {"evaluation": evaluation},
        "scores": {"0": {str(depth): dict.fromkeys(ORDERS["trace"]["order1"], 0.0) for depth in (2, 4)}},
    }))
    trace = prepare("trace", tmp_path, manifest, "--learning-rate", "0.0003", "--relative-strength", "10",
                    "--method-learning-rate", "sd_lora=0.0001", "--sd-amplitude-lr", "0.008",
                    "--selected-from", str(decision), "--frozen-reference", str(reference), "--defer-evaluation")
    arms = {c.method: c for c in configs(trace)}
    provenance = json.loads((trace / "provenance.jsonl").read_text())

    assert set(arms) == {"looplora_spectral", "sd_lora"}
    assert all(c.stage_limit == 0 and c.eval_split == "test" for c in [frozen, *arms.values()])
    assert all(c.depths == [2, 4] and c.primary_depths == [4] for c in [frozen, *arms.values()])
    assert all(c.panel_cap == 256 and not c.exclude_test_prompt_duplicates for c in [frozen, *arms.values()])
    assert all(c.panel_all_stages and not c.eval_all_stages and not c.keep_stages for c in arms.values())
    assert all(c.deferred_evaluation and c.frozen_reference == str(reference) for c in arms.values())
    assert arms["looplora_spectral"].strength == 10 and arms["looplora_spectral"].learning_rate == 3e-4
    assert arms["sd_lora"].learning_rate == 1e-4 and arms["sd_lora"].sd_amplitude_lr == .008
    assert provenance["selected_from"] == [{"path": str(decision), "sha256": hashlib.sha256(decision.read_bytes()).hexdigest()}]
    assert provenance["tasks"] == list(ORDERS["trace"]["order1"])
    assert provenance["evaluation"] == signature_for_evaluation(frozen, provenance["manifest_sha256"])
    for name, digest in provenance["config_sha256"].items():
        assert hashlib.sha256((trace / name).read_bytes()).hexdigest() == digest


def test_protection_grid_does_not_duplicate_controls(tmp_path, manifest):
    dev = prepare("dev", tmp_path, manifest, "--methods", "looplora_spectral", "sd_lora",
                  "--learning-rate", "0.0001", "0.0003", "--relative-strength", "0.1", "1", "10",
                  "--epochs", "5", "--probe-width", "4", "--calibration-cap", "16", "--calibration-batch", "2",
                  "--stage-limit", "1", "--eval-cap", "12")
    arms = configs(dev)

    assert len(arms) == len({c.run_dir for c in arms}) == 8
    assert {c.strength for c in arms if c.method == "sd_lora"} == {0}
    assert {c.strength for c in arms if c.method == "looplora_spectral"} == {0.1, 1, 10}
    assert all(c.epochs == 5 and c.stage_limit == 1 and c.eval_cap == 12 for c in arms)
    assert all(c.probe_width == 4 and c.calibration_cap == 16 and c.calibration_batch == 2 for c in arms)


def test_preparation_preserves_an_existing_queue_and_rejects_a_different_recipe(tmp_path, manifest, capsys):
    dev = prepare("dev", tmp_path, manifest, "--methods", "looplora_spectral")
    snapshots = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in dev.iterdir() if p.name != ".prepare.lock"}

    prepare("dev", tmp_path, manifest, "--methods", "looplora_spectral")
    with pytest.raises(SystemExit, match="2"):
        prepare("dev", tmp_path, manifest, "--methods", "looplora_spectral", "--epochs", "5")

    assert "existing" in capsys.readouterr().err.lower()
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in dev.iterdir() if p.name != ".prepare.lock"} == snapshots


def test_preparation_rejects_modified_split_files(tmp_path, manifest, capsys):
    path = manifest.parent / "C-STANCE" / "train.jsonl"
    path.write_text("modified\n")

    with pytest.raises(SystemExit, match="2"):
        prepare("dev", tmp_path, manifest)

    assert "C-STANCE/train.jsonl" in capsys.readouterr().err
    assert not (tmp_path / "dev").exists()
