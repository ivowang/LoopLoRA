from dataclasses import asdict
import importlib.util
import json

import pytest
import torch
from torch.nn import functional as F

from looplora.backends import load_backend
from looplora.run import Config, dataset_hash, signature_for_evaluation
from looplora.training import AdapterBank, METHODS, encode_pair, pack_examples, target_logits


def diagnostics():
    assert importlib.util.find_spec("looplora.spectral_diagnostics") is not None
    from looplora import spectral_diagnostics

    return spectral_diagnostics


def factor_state(sigma=None):
    if sigma is None:
        sigma = torch.arange(8., 0., -1.)
    factors = {"a": torch.eye(8), "b": torch.eye(8), "sigma": sigma}
    branch = {"factors": factors, "spectral": True, "gamma": 1.0}
    return {"core.0.q_proj": {"all": {"order": "descending", "depth": 4, "active": False,
                                      "branches": [branch], "history": []}}}


def dense_groups(state):
    factors = state["core.0.q_proj"]["all"]["branches"][0]["factors"]
    return torch.stack([(factors["b"][:, idx] * factors["sigma"][idx]) @ factors["a"][idx]
                        for idx in torch.arange(8).split(2)])


def test_permutation_moves_whole_bands_and_preserves_the_original():
    api = diagnostics()
    state = factor_state()
    before = dense_groups(state)
    interventions = {variant.name: variant for variant in api.phase_interventions(4, seed=47)}
    assert list(interventions) == ["as_trained", "reverse", "random", "remove_1", "remove_2", "remove_3", "remove_4"]
    assert interventions["random"] == api.phase_interventions(4, seed=47)[2]
    assert interventions["random"].source_bands not in {(1, 2, 3, 4), (4, 3, 2, 1)}
    for name in ("as_trained", "reverse", "random"):
        variant = interventions[name]
        changed = dense_groups(api.transform_bank(state, variant))
        torch.testing.assert_close(changed, before[torch.tensor(variant.source_bands) - 1])
        torch.testing.assert_close(changed.sum(0), before.sum(0))
        torch.testing.assert_close(changed.square().sum(), before.square().sum())
    torch.testing.assert_close(dense_groups(state), before)


def test_equalization_matches_active_norms_and_removal_zeroes_only_one_band():
    api = diagnostics()
    state = factor_state(torch.tensor([8., 7., 6., 5., 4., 3., 0., 0.]))
    before = dense_groups(state)
    variants = {variant.name: variant for variant in api.phase_interventions(4, seed=11, equalize=True)}
    equalized = dense_groups(api.transform_bank(state, variants["equalized_as_trained"]))
    reversed_equalized = dense_groups(api.transform_bank(state, variants["equalized_reverse"]))
    torch.testing.assert_close(reversed_equalized, equalized.flip(0))
    torch.testing.assert_close(equalized.square().sum(), before.square().sum())
    rms = equalized.flatten(1).norm(dim=1)
    torch.testing.assert_close(rms[:3], rms[0].expand(3))
    assert rms[3] == 0
    for index in range(4):
        expected = before.clone()
        expected[index] = 0
        torch.testing.assert_close(dense_groups(api.transform_bank(state, variants[f"remove_{index + 1}"])), expected)


def test_diagnostics_use_the_same_heldout_rows_and_leave_checkpoint_unchanged(tmp_path):
    api = diagnostics()
    task = tmp_path / "C-STANCE"
    task.mkdir()
    dev = [
        {"id": "seen-in-test", "prompt": "shared\ntext", "target": "skip"},
        {"id": "first", "prompt": "short", "target": "ok"},
        {"id": "second", "prompt": "a longer prompt", "target": "ok"},
    ]
    test = [{"id": "test", "prompt": "shared text", "target": "unused"}]
    for split, rows in (("dev", dev), ("test", test)):
        (task / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orders": {"order1": ["C-STANCE"]}}))
    config = Config(str(manifest), str(tmp_path), "order1", model="toy", method="spectral_unprotected",
                    eval_split="dev", exclude_test_prompt_duplicates=True, device="cpu", dtype="float32",
                    continuation="zero", primary_depths=(2, 4), eval_batch=4, max_length=64, max_new_tokens=1)
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS[config.method], 4, 2.0, "zero")
    bank.start_task(8)
    with torch.no_grad():
        for part in bank.parts():
            part.active.a.copy_(torch.eye(part.in_features)[:8])
            part.active.b.copy_(torch.eye(part.out_features)[:, :8])
            part.active.sigma.copy_(torch.arange(8., 0., -1.) * 0.1)
            part.active.spectral = True
        bank.finish_task()
        examples = [encode_pair(backend.tokenizer, row, config.max_length) for row in dev[1:]]
        batch = pack_examples(examples, backend.tokenizer.pad_token_id, "cpu")
        logits, targets = target_logits(backend, batch, 4)
        expected = F.cross_entropy(logits, targets).item()
    checkpoint = tmp_path / "stage-1.pt"
    torch.save({"config": asdict(config), "done": 1, "bank": bank.export(),
                "evaluation": signature_for_evaluation(config, dataset_hash(manifest))}, checkpoint)
    original_digest = dataset_hash(checkpoint)
    output = tmp_path / "diagnostics.json"
    api.main(["--checkpoint", str(checkpoint), "--output", str(output), "--generation"])
    result = json.loads(output.read_text())

    assert result["split"] == "dev" and result["task"] == "C-STANCE" and result["depth"] == 4
    assert result["count"] == 2 and result["checkpoint_sha256"] == dataset_hash(checkpoint) == original_digest
    assert result["variants"]["as_trained"]["ce"] == pytest.approx(expected)
    for name, variant in result["variants"].items():
        assert variant["generation"]["count"] == result["count"]
        assert variant["generation"]["ids_sha256"] == result["ids_sha256"]
        assert variant["target_tokens"] == targets.numel()
        assert variant["tokens_per_phase"] == [sum(len(example.ids) for example in examples)] * 4
        if name.startswith("remove_"):
            band = int(name[-1]) - 1
            assert variant["injected_delta_rms"][band] == 0
            assert all(rms > 0 for step, rms in enumerate(variant["injected_delta_rms"]) if step != band)


def test_cli_cannot_overwrite_checkpoint(tmp_path):
    api = diagnostics()
    checkpoint = tmp_path / "stage-1.pt"
    checkpoint.write_bytes(b"input")
    with pytest.raises(SystemExit, match="2"):
        api.main(["--checkpoint", str(checkpoint), "--output", str(checkpoint)])
    assert checkpoint.read_bytes() == b"input"
