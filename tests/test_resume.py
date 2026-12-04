import json
from pathlib import Path

import pytest
import torch

from looplora.run import Config, dataset_hash, read_pending_stage, run, write_json, write_weights


def test_pending_stage_is_usable_only_for_the_next_compatible_stage(tmp_path):
    path = tmp_path / "trained.pt"
    protocol = {"config": {"rank": 8}, "evaluation": {"dataset": "trace"}}
    assert read_pending_stage(path, 0, **protocol) is None
    state = {**protocol, "done": 1, "bank": {"example": 12}}
    write_weights(path, state)
    assert read_pending_stage(path, 0, **protocol) == state
    assert read_pending_stage(path, 1, **protocol) is None
    with pytest.raises(ValueError, match="configuration"):
        read_pending_stage(path, 0, config={"rank": 4}, evaluation=protocol["evaluation"])


@pytest.fixture
def interrupted_run(tmp_path):
    order = ["C-STANCE", "FOMC"]
    tasks = {}
    for task in order:
        directory = tmp_path / task
        directory.mkdir()
        splits = {}
        for split in ("train", "calibration", "test"):
            path = directory / f"{split}.jsonl"
            rows = [{"id": f"{task}-{split}-{i}", "prompt": "a=", "target": str(i)} for i in range(2)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            splits[split] = {"sha256": dataset_hash(path)}
        tasks[task] = {"splits": splits}
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"orders": {"order1": order}, "tasks": tasks})
    config = Config(str(manifest), str(tmp_path / "run"), "order1", model="toy", method="looplora_spectral",
                    device="cpu", dtype="float32", continuation="zero", depths=(4,), rank=4, max_length=16,
                    max_new_tokens=1, micro_batch=1, effective_batch=1, probe_width=2, spectral_history_rank=2,
                    keep_stages=True)
    train = tmp_path / "FOMC" / "train.jsonl"
    contents = train.read_bytes()
    train.unlink()
    with pytest.raises(FileNotFoundError, match="FOMC/train.jsonl"):
        run(config)
    train.write_bytes(contents)
    return config


@pytest.mark.parametrize("split", ["train", "calibration"])
def test_resume_rejects_modified_split_bytes(interrupted_run, split):
    config = interrupted_run
    path = Path(config.manifest).parent / "FOMC" / f"{split}.jsonl"
    path.write_bytes(path.read_bytes().replace(b"a=", b"b="))
    with pytest.raises(ValueError, match=rf"Split file differs from its manifest.*FOMC/{split}.jsonl"):
        run(config)
    assert not (Path(config.run_dir) / "stage-2.pt").exists()


def test_resume_recovers_latest_kept_stage_from_rolling_checkpoint(interrupted_run):
    config = interrupted_run
    archive = Path(config.run_dir) / "stage-1.pt"
    archive.unlink()
    run(config)
    recovered = torch.load(archive, map_location="cpu", weights_only=True)
    assert recovered["done"] == 1
    assert set(recovered["steps"]) == {"1"}
