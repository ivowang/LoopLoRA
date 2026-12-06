from dataclasses import replace
import json
from pathlib import Path
import runpy

import pytest
import torch

from looplora.adapters import Basis
from looplora.deferred import evaluate_depth, finalize
from looplora.run import Config, dataset_hash, run, signature_for_evaluation, write_json
from looplora.spectral import SpectralAdapter


@pytest.mark.parametrize(("routing", "width"), [("shared", None), ("gain", 1), ("learned", 5)])
def test_profiles_preserve_warm_update_energy_and_history(routing, width):
    rng = torch.Generator().manual_seed(19)
    orthogonal = torch.linalg.qr(torch.randn(10, 10, generator=rng)).Q
    protected, directions = orthogonal[:, :5], orthogonal[:, 5:].T
    basis = Basis("independent", 4, continuation="zero")
    part = SpectralAdapter(10, 12, basis, device="cpu", routing=routing)
    part.start_task(8, directions=directions)
    with torch.no_grad():
        part.active.b.copy_(torch.randn(12, 5, generator=rng))
    identity = torch.eye(10)
    warm = part.update_on(identity, 1, 0)
    part.begin_spectral()
    for step in range(1, 5):
        torch.testing.assert_close(part.update_on(identity, step, 0), warm, atol=2e-6, rtol=1e-5)

    branch = part.active
    if width is None:
        assert branch.route_logits is None
    else:
        assert branch.route_logits.shape == (4, width)
        part.update_on(identity, 1, 0).square().sum().backward()
        assert torch.count_nonzero(branch.route_logits.grad) > 0
        with torch.no_grad():
            branch.route_logits.copy_(torch.randn(4, width, generator=rng))
    updates = [part.update_on(identity, step, 0) for step in range(1, 5)]
    torch.testing.assert_close(torch.linalg.svdvals(torch.cat(updates))[:5], branch.sigma,
                               atol=2e-6, rtol=1e-5)
    if routing == "gain":
        unit = [matrix / matrix.norm() for matrix in updates]
        for matrix in unit[1:]:
            torch.testing.assert_close(matrix, unit[0])
    elif routing == "learned":
        assert not torch.allclose(updates[0] / updates[0].norm(), updates[1] / updates[1].norm())
    for step in range(1, 5):
        torch.testing.assert_close(part.update_on(protected, step, 0), torch.zeros(12, 5), atol=3e-6, rtol=0)

    part.finish_task()
    record = part.export()
    restored = SpectralAdapter(10, 12, basis, device="cpu", routing=routing)
    restored.restore(record)
    assert not any(p.requires_grad for p in restored.parameters())
    restored.set_folded(True)
    x = torch.randn(3, 10, generator=rng)
    for step, update in enumerate(updates, start=1):
        torch.testing.assert_close(restored(x, step), x @ update.T, atol=3e-6, rtol=1e-5)
    restored.start_task(8, directions=torch.empty(0, 10))
    restored.finish_task()
    restored.restore(restored.export())
    for step, update in enumerate(updates, start=1):
        torch.testing.assert_close(restored(x, step), x @ update.T, atol=3e-6, rtol=1e-5)


def test_learned_profile_trains_resumes_and_evaluates_both_readouts(tmp_path):
    order = ["C-STANCE", "FOMC"]
    tasks = {}
    for task in order:
        directory = tmp_path / task
        directory.mkdir()
        splits = {}
        for split in ("train", "calibration", "test"):
            path = directory / f"{split}.jsonl"
            rows = [{"id": f"{task}-{split}-{i}", "prompt": f"Question {i}", "target": str(i)}
                    for i in range(4)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            splits[split] = {"sha256": dataset_hash(path)}
        tasks[task] = {"splits": splits}
    manifest, reference = tmp_path / "manifest.json", tmp_path / "frozen-reference.json"
    write_json(manifest, {"orders": {"order1": order}, "tasks": tasks})
    base = Config(str(manifest), str(tmp_path / "base"), "order1", method="frozen", model="toy",
                  dtype="float32", device="cpu", max_length=32, max_new_tokens=1, panel_cap=2,
                  panel_all_stages=True)
    frozen = run(base)
    config = replace(base, method="spectral_inflora_learned", run_dir=str(tmp_path / "learned"),
                     rank=8, continuation="zero", learning_rate=.0005, strength=0.,
                     micro_batch=1, effective_batch=1, auxiliary_depth_weight=.2, spectral_ramp=0.,
                     spectral_route_lr=.01, deferred_evaluation=True, frozen_reference=str(reference))
    signature = signature_for_evaluation(config, dataset_hash(manifest))
    write_json(reference, {"meta": {"evaluation": signature}, "scores": frozen["scores"]})
    with pytest.raises(ValueError, match="learning rate"):
        replace(config, spectral_route_lr=0.).validate()
    with pytest.raises(ValueError, match="ramp"):
        replace(config, spectral_ramp=.1).validate()

    second_train = tmp_path / order[1] / "train.jsonl"
    contents = second_train.read_bytes()
    second_train.unlink()
    with pytest.raises(FileNotFoundError, match="FOMC/train.jsonl"):
        run(config)
    second_train.write_bytes(contents)
    training = run(config)
    assert training["done"] == 2
    for stage in ("1", "2"):
        step = training["steps"][stage]
        assert step["updates"] == 4
        assert step["spectral"]["warmup_updates"] == 1
        assert step["spectral"]["profile_updates"] == 3
        assert step["spectral"]["route_learning_rate"] == .01
        assert step["spectral"]["routing"] == "learned"
    bank1, bank2 = [torch.load(Path(config.run_dir) / f"stage-{i}.pt", weights_only=True)["bank"]
                    for i in (1, 2)]
    for name, layer in bank1.items():
        first = layer["all"]["branches"][0]["factors"]
        old = bank2[name]["all"]["branches"][0]["factors"]
        assert torch.count_nonzero(first["route_logits"]) > 0
        for key, value in first.items():
            torch.testing.assert_close(old[key], value, atol=0., rtol=0.)
    for depth in config.depths:
        evaluate_depth(config, depth)
    result = finalize(config)
    assert result["scores"].keys() == {"0", "1", "2"}
    assert result["summary"].keys() == {"2", "4"}


def test_routing_report_checks_budget_and_paired_sample_identity():
    root = Path(__file__).resolve().parents[1] / "experiments"
    report = runpy.run_path(str(root / "trace-learned-routing-seed11" / "report.py"))
    reference = root / "trace-spectral-inflora-seed11" / "reference/order1/results.json"
    observed = json.loads(reference.read_bytes())
    expected = json.loads(reference.read_bytes())
    audit = report["audit_run"](observed, expected)
    assert audit["updates"] == 2220
    assert audit["scored_cells"] == {"2": 43, "4": 22}
    assert set(audit["paired_depth_gain_by_task"]) == set(observed["meta"]["order"])
    observed["scores"]["1"]["2"]["C-STANCE"]["ids_sha256"] = "different"
    with pytest.raises(ValueError, match="sample"):
        report["audit_run"](observed, expected)
