import json
from pathlib import Path

import pytest
import torch

from looplora.adapters import Basis
from looplora.deferred import evaluate_depth, finalize
from looplora.run import Config, dataset_hash, run, signature_for_evaluation, write_json
from looplora.spectral import SpectralAdapter


def test_constrained_spectral_bands_preserve_warm_update_and_protected_space():
    generator = torch.Generator().manual_seed(27)
    orthogonal = torch.linalg.qr(torch.randn(10, 10, generator=generator)).Q
    protected, available = orthogonal[:, :5], orthogonal[:, 5:].T
    part = SpectralAdapter(10, 12, Basis("independent", 4, continuation="zero"), device="cpu")
    part.start_task(8, directions=available)
    with torch.no_grad():
        part.active.b.copy_(torch.randn(12, 5, generator=generator))

    warm = part.update_on(torch.eye(10), 1, 0)
    part.begin_spectral()
    for step in range(1, 5):
        torch.testing.assert_close(part.update_on(torch.eye(10), step, 0), warm, atol=1e-6, rtol=1e-5)
    part.set_transition(0.4)
    torch.testing.assert_close(
        sum(part.update_on(torch.eye(10), step, 0) for step in range(1, 5)),
        4 * warm, atol=3e-6, rtol=1e-5,
    )
    part.set_transition(1.)
    assert [torch.linalg.matrix_rank(part.update_on(torch.eye(10), step, 0)).item()
            for step in range(1, 5)] == [2, 2, 1, 0]

    optimizer = torch.optim.AdamW(part.parameters(), lr=0.01, weight_decay=0)
    for _ in range(3):
        optimizer.zero_grad()
        x = torch.randn(3, 10, generator=generator)
        sum((part(x, step) - 1).square().mean() for step in range(1, 5)).backward()
        optimizer.step()
        part.project_parameters()
        for step in range(1, 5):
            torch.testing.assert_close(
                part.update_on(protected, step, 0), torch.zeros(12, 5), atol=3e-6, rtol=0.,
            )
    torch.testing.assert_close(part.active.input_basis, available, atol=0, rtol=0)
    assert not part.active.input_basis.requires_grad
    assert part.phase_norms() == sorted(part.phase_norms(), reverse=True)


def test_constrained_zero_rank_branch_replays_as_a_zero_update():
    basis = Basis("independent", 4, continuation="zero")
    part = SpectralAdapter(10, 12, basis, device="cpu")
    part.start_task(8, directions=torch.empty(0, 10))
    part.begin_spectral()
    part.project_parameters()
    part.finish_task()

    restored = SpectralAdapter(10, 12, basis, device="cpu")
    restored.restore(part.export())
    restored.set_folded(True)
    assert restored.phase_norms() == [0.] * 4
    for step in range(1, 6):
        torch.testing.assert_close(restored(torch.ones(3, 10), step), torch.zeros(3, 12))


def test_spectral_inflora_trains_resumes_and_evaluates_both_depths(tmp_path):
    order = ["C-STANCE", "FOMC"]
    tasks = {}
    for i, task in enumerate(order):
        directory = tmp_path / task
        directory.mkdir()
        splits = {}
        for split in ("train", "calibration", "test"):
            path = directory / f"{split}.jsonl"
            rows = [{"id": f"{task}-{split}-{j}", "prompt": f"Question {i}:{j}", "target": str(j)}
                    for j in range(4)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            splits[split] = {"sha256": dataset_hash(path)}
        tasks[task] = {"splits": splits}
    manifest, reference = tmp_path / "manifest.json", tmp_path / "frozen.json"
    write_json(manifest, {"orders": {"order1": order}, "tasks": tasks})
    options = dict(model="toy", max_length=32, max_new_tokens=1, device="cpu", dtype="float32",
                   panel_cap=2, panel_all_stages=True)
    frozen = run(Config(str(manifest), str(tmp_path / "base"), "order1", method="frozen", **options))
    config = Config(str(manifest), str(tmp_path / "hybrid"), "order1", method="spectral_inflora",
                    rank=8, continuation="zero", learning_rate=.0005, strength=0.,
                    micro_batch=1, effective_batch=1, auxiliary_depth_weight=.2,
                    deferred_evaluation=True, frozen_reference=str(reference), **options)
    signature = signature_for_evaluation(config, dataset_hash(manifest))
    write_json(reference, {"meta": {"evaluation": signature}, "scores": frozen["scores"]})
    second_train = tmp_path / order[1] / "train.jsonl"
    contents = second_train.read_bytes()
    second_train.unlink()
    with pytest.raises(FileNotFoundError, match="FOMC/train.jsonl"):
        run(config)
    assert (Path(config.run_dir) / "stage-1.pt").is_file()
    second_train.write_bytes(contents)
    training = run(config)
    assert training["done"] == 2
    for stage in ("1", "2"):
        step = training["steps"][stage]
        assert step["inflora"]["initialize_tokens"] == step["inflora"]["memory_tokens"]
        assert step["spectral"]["hard_updates"] == 2
        assert step["mean_weighted_regularizer"] == 0
        assert "calibration" not in step
    checkpoint = torch.load(Path(config.run_dir) / "stage-2.pt", map_location="cpu", weights_only=True)
    for branches in checkpoint["bank"].values():
        state = branches["all"]
        assert state["subspace"]["mode"] in {"remove", "retain"}
        assert len(state["branches"]) == 2
        assert not state["history"]
    for depth in (2, 4):
        evaluate_depth(config, depth)
    result = finalize(config)
    assert set(result["summary"]) == {"2", "4"}
    assert result["scores"]["2"]["2"]["FOMC"]["count"] == 2
    assert result["scores"]["2"]["4"]["FOMC"]["count"] == 4
