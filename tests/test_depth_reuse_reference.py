"""Archive conversion must preserve the original FP32 projection arithmetic."""
import json

import pytest
import torch

from experiments.depth_reuse import deploy, evaluate
from experiments.long_training_retention.catalog import digest, sha
from experiments.loop_correction import deploy as legacy


def factors(count):
    gen = torch.Generator().manual_seed(101)
    return [dict(a=torch.randn(8, 17, generator=gen), b=torch.randn(13, 8, generator=gen))
            for _ in range(count)]


def projection(arm, count):
    branches = factors(count)
    if arm == "historical":
        return dict(subspace=None, updates=[(w["a"], w["b"]) for w in branches])
    return dict(all=dict(branches=branches))


@pytest.mark.parametrize("arm,count", [("fisher", 8), ("mixed", 1), ("historical", 7)])
def test_archive_fold_is_exact_and_keeps_one_product_for_fisher(arm, count):
    from experiments.depth_reuse.reference import convert

    original = {"q": projection(arm, count)}
    new = convert(original, arm)["q"]
    assert len(new["updates"]) == (count if arm == "historical" else 1)
    assert new["subspace"] is None
    if arm != "historical":
        (a, b), = new["updates"]
        assert torch.equal(a, torch.cat([x["a"] for x in factors(count)]))
        assert torch.equal(b, torch.cat([x["b"] for x in factors(count)], 1))
    for dtype in (torch.float32, torch.bfloat16):
        base = torch.linspace(-1, 1, 13 * 17, dtype=dtype).reshape(13, 17)
        expected = legacy.fold(base, original, "q", "inflora" if arm == "historical" else arm, 4)
        actual = deploy.fold(base, new)
        assert len(actual) == 4 and all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))


def test_historical_allows_a_projection_without_updates():
    from experiments.depth_reuse.reference import convert

    assert convert({"v": projection("historical", 0)}, "historical")["v"] == dict(subspace=None, updates=[])


def test_reject_untrained_or_malformed_archive_projections():
    from experiments.depth_reuse.reference import convert

    branches = factors(2)
    for bad in ([], [dict(branches[0], a=branches[0]["a"].half())],
                [dict(branches[0], b=branches[0]["b"][:, 1:])],
                [dict(branches[0], a=branches[0]["a"] * float("nan"))]):
        with pytest.raises(ValueError):
            convert({"v": dict(all=dict(branches=bad))}, "fisher")
    with pytest.raises(ValueError):
        convert({"v": dict(projection("historical", 1), subspace=torch.eye(2))}, "historical")


def mock_archive(monkeypatch, root, requested, tag):
    """Isolate the frozen source dependency while using the real evaluator and files."""
    from experiments.depth_reuse import reference

    monkeypatch.setenv("DEPTH_REUSE_ROOT", str(root))
    arm = requested.removesuffix("-packed")
    keys = evaluate.wanted(tag, arm, None)
    expected = dict(tag=tag, arm=arm, seed=101, depth=4, schedule=digest(keys), budget=256000)
    cuts = {k: dict(g=k * k, examples=256000 * k // keys[-1], tokens=100 * k) for k in keys}
    method = "inflora" if arm == "historical" else arm
    model = digest("model")
    proof = dict(tag=tag, method=method, budget=256000, model=model, path="archive/model.pt",
                 steps=[r["g"] for r in cuts.values()],
                 hashes=[model] if arm == "mixed" else [digest(k) for k in keys])
    seen = []

    def checkpoint(k):
        seen.append(k)
        layer = projection(arm, 1 if arm == "mixed" else k)
        return {name: layer for name in reference.TARGETS}, model if arm == "mixed" else digest(k)

    monkeypatch.setattr(evaluate, "course", lambda *args: (expected, cuts))
    monkeypatch.setattr(reference, "packed" if requested.endswith("-packed") else "native",
                        lambda *args: (proof, checkpoint))
    return expected, cuts, proof, seen


@pytest.mark.parametrize("tag,requested", [
    ("ouro-crg", "fisher"), ("ouro-trace", "historical"), ("ouro-crg", "mixed"),
    ("ouro-trace", "fisher-packed"), ("ouro-trace", "mixed-packed"),
])
def test_import_only_verified_prefixes_and_resumes_read_only(tmp_path, monkeypatch, tag, requested):
    from experiments.depth_reuse import reference

    root = tmp_path / ("packed" if requested.endswith("-packed") else "native")
    expected, cuts, proof, seen = mock_archive(monkeypatch, root, requested, tag)
    reference.run(tag, requested)
    arm = expected["arm"]
    folder = root / tag / "256000" / arm
    assert seen == list(cuts)
    assert not (folder.parent / "inflora").exists()
    cfg = json.loads((folder / "manifest.json").read_text())
    assert cfg["training"] == "external_archive" and cfg["archive"] == proof
    assert (cfg["source"] == "packed") == requested.endswith("-packed")
    assert cfg["compute"] == cfg["source"]
    assert not (folder / "complete.json").exists() and not (folder / "events.jsonl").exists()
    for k, key in zip(cuts, proof["hashes"], strict=True):
        info = evaluate.stage(folder, expected, cuts, k)
        assert info["archive"]["fingerprint"] == key and info["archive"]["model"] == proof["model"]
        assert info["training"] == "external_archive" and info["source"] == cfg["source"]
        assert info["optimizer_step_source"] == "archive_schedule"
        assert info["optimizer_step"] == (k * k if arm == "mixed" else 2 * k - 1)
        state = torch.load(folder / f"stage-{k}.pt", weights_only=True, map_location="cpu")
        assert len(state["core.0.q_proj"]["updates"]) == (k if arm == "historical" else 1)
        assert "elapsed" not in info and "peak" not in info
        panel = dict(position=1, task="dev", ids="ids", cap=12, decoder="ref")
        cell = evaluate.source(expected, info, panel)
        assert cell["method"] == arm and cell["checkpoint"] == digest(info)
    assert set(folder.glob("stage-*.pt")) == {folder / f"stage-{k}.pt" for k in cuts}
    before = {p: (sha(p), p.stat().st_mtime_ns) for p in folder.iterdir()}
    (folder / "eval").mkdir()
    reference.run(tag, requested)
    assert all((sha(p), p.stat().st_mtime_ns) == v for p, v in before.items())
    model = folder / f"stage-{max(cuts)}.pt"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError):
        reference.run(tag, requested)
    assert model.read_bytes() == b"changed"


def test_changed_prefix_or_boundary_never_publishes_and_active_run_is_untouched(tmp_path, monkeypatch):
    from experiments.depth_reuse import reference

    tag, arm = "ouro-trace", "fisher"
    _, _, proof, _ = mock_archive(monkeypatch, tmp_path, arm, tag)
    folder = tmp_path / tag / "256000" / arm
    for field in ("hashes", "steps"):
        old = proof[field][-1]
        proof[field][-1] = "wrong"
        with pytest.raises(ValueError):
            reference.run(tag, arm)
        assert not folder.exists()
        proof[field][-1] = old
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "train.lock"
    lock.write_bytes(b"active")
    with pytest.raises(ValueError):
        reference.run(tag, arm)
    assert list(folder.iterdir()) == [lock] and lock.read_bytes() == b"active"


def test_archives_cannot_claim_local_training_names_or_mislabel_packed_paths(tmp_path, monkeypatch):
    from experiments.depth_reuse import reference

    monkeypatch.setenv("DEPTH_REUSE_ROOT", str(tmp_path / "packed" / "native"))
    for arm in ("inflora", "ours", "../fisher", "mixed-packed", "fisher-packed"):
        with pytest.raises(ValueError):
            reference.run("ouro-trace", arm)
    monkeypatch.setenv("DEPTH_REUSE_ROOT", str(tmp_path / "packed"))
    for tag, budget in [("ouro-crg", 256000), ("ouro-trace", 128000)]:
        with pytest.raises(ValueError):
            reference.run(tag, "fisher-packed", budget)
    assert not list(tmp_path.iterdir())


def test_never_mix_an_external_native_archive_with_packed_training(tmp_path, monkeypatch):
    from experiments.depth_reuse import reference

    mock_archive(monkeypatch, tmp_path / "ouro-packed-101", "mixed", "ouro-trace")
    with pytest.raises(ValueError):
        reference.run("ouro-trace", "mixed")
    assert not list(tmp_path.iterdir())


def test_never_write_into_original_controls_or_follow_redirected_target(tmp_path, monkeypatch):
    from experiments.depth_reuse import reference

    controls = tmp_path / "original" / "controls"
    controls.mkdir(parents=True)
    monkeypatch.setenv("LOOP_CORRECTION_ROOT", str(controls.parent))
    redirected = tmp_path / "work"
    redirected.mkdir()
    (redirected / "ouro-trace").symlink_to(controls, target_is_directory=True)
    for target in (controls, redirected):
        mock_archive(monkeypatch, target, "mixed", "ouro-trace")
        with pytest.raises(ValueError):
            reference.run("ouro-trace", "mixed")
        assert not list(controls.iterdir())
