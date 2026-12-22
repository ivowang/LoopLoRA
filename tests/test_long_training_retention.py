"""Regression tests for exposure curves, committed prefixes and native replay."""

import pytest


def test_zero_rank_is_per_projection_and_skips_without_shifting_later_updates():
    from experiments.long_training_retention.catalog import history_shapes, prefix

    a, b, c, d = (["a", "A"], ["b", "B"], ["c", "C"], ["d", "D"])
    logs = [
        {"stage": 1, "factors": {"q": [a], "v": []}},
        {"stage": 2, "factors": {"q": [a], "v": [b]}},
        {"stage": 3, "factors": {"q": [a, c], "v": [b, d]}},
    ]
    per_stage = history_shapes("inflora", logs)
    w = {name: {"updates": rows, "subspace": None} for name, rows in logs[-1]["factors"].items()}
    assert prefix(w, per_stage[1])["q"]["updates"] == [a]
    assert prefix(w, per_stage[0])["v"]["updates"] == []
    assert prefix(w, per_stage[1])["v"]["updates"] == [b]
    assert w["v"]["updates"] == [b, d]
    logs[1]["factors"]["q"] = [d]
    with pytest.raises(ValueError):
        history_shapes("inflora", logs)


def test_fisher_prefix_frozen_and_complete():
    from experiments.long_training_retention.catalog import history_shapes, prefix

    logs = [{"branches": ["a"]}, {"branches": ["a", "b"]}]
    layers = {"q": {"all": {"branches": [1, 2]}}}
    assert prefix(layers, history_shapes("fisher", logs)[0])["q"]["all"]["branches"] == [1]
    assert layers["q"]["all"]["branches"] == [1, 2]
    with pytest.raises(ValueError):
        history_shapes("fisher", [logs[0], {"branches": ["x", "b"]}])
    with pytest.raises(ValueError):
        history_shapes("fisher", logs[::-1])


def test_inf_history_cannot_grow_two_updates_in_one_stage():
    from experiments.long_training_retention.catalog import history_shapes

    with pytest.raises(ValueError):
        history_shapes("inflora", [{"stage": 1, "factors": {"q": [[1, 2], [3, 4]]}}])


@pytest.mark.parametrize("method", ["fisher", "inflora"])
def test_frozen_merge_is_reversible_across_prefixes(method):
    import torch
    from types import SimpleNamespace
    from looplora.backends import Target
    from experiments.long_training_retention.native import installed

    model = torch.nn.Sequential(torch.nn.Linear(5, 7, bias=False)).requires_grad_(False)
    original = model[0]
    base = original.weight.detach().clone()
    backend = SimpleNamespace(step=1, model=model, targets=lambda: iter([Target("q", model, "0")]))
    a, b = torch.randn(8, 5), torch.randn(7, 8)
    data = (
        {"q": {"all": {"branches": [{"a": a, "b": b}]}}}
        if method == "fisher"
        else {"q": {"updates": [(a, b)], "subspace": None}}
    )
    eye = torch.eye(5)
    for _ in range(2):
        with installed(backend, method, data, 4) as bank:
            assert len(bank.layers) == 1
            assert torch.allclose(model(eye), (base + b @ a).T)
        assert model[0] is original and torch.equal(model[0].weight, base)


def test_only_diagonal_and_final_are_generated_and_final_task_is_shared():
    from experiments.long_training_retention.native import cells

    assert list(cells(3)) == [(1, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
    assert len(list(cells(10))) == 19


def test_regrade_uses_exact_text_and_rejects_unpaired_rows():
    from experiments.long_training_retention.measure import grade

    dev = [{"id": 1, "prompt": " X", "target": "a"}, {"id": 2, "prompt": "X", "target": "a"}]
    rows = [
        {"id": i, "prediction": p, "finish_reason": "stop", "generated_tokens": 2}
        for i, p in enumerate((" a", "a"), 1)
    ]
    g = grade("FOMC", dev, rows, 0.5)
    assert [x["value"] for x in g] == [0, 100] and [x["trim"] for x in g] == [100, 100]
    assert [x["cluster"] for x in g] == [0, 0]
    with pytest.raises(ValueError):
        grade("FOMC", dev, rows[::-1], 0.5)
    with pytest.raises(ValueError):
        grade("FOMC", dev, rows, 1)


def test_digest_guards_scores_even_if_generation_output_reordered():
    from experiments.long_training_retention.measure import unpack
    from experiments.long_training_retention.catalog import digest
    import gzip
    import hashlib
    import json

    items = [{"id": "1", "prediction": "abc"}, {"id": "2", "prediction": "xyz"}]
    payload = gzip.compress("".join(json.dumps(x) + "\n" for x in items).encode())
    info = dict(
        sha256=hashlib.sha256(payload).hexdigest(),
        rows_sha256=digest(items),
        texts=digest(["abc", "xyz"]),
        rows=2,
    )
    assert unpack(info, payload) == items
    with pytest.raises(ValueError):
        unpack(dict(info, rows_sha256=digest(items[::-1])), payload)
    with pytest.raises(ValueError):
        unpack(info, payload + b"x")


def test_legacy_layout_uses_native_ouro_and_no_packed_fallback(tmp_path):
    from experiments.long_training_retention.catalog import Run
    from experiments.long_training_retention.measure import archive_location

    r = Run("fisher", "ouro-trace", 64000)
    p, where = archive_location(tmp_path, r, 4053, False)
    assert "packed" not in str(p)
    assert str(p).endswith("report/ouro-trace/records.zip")
    assert where == "eval/ouro-trace/cl064/64000/primary"
    r = Run("inflora", "inkling-trace", 2000)
    assert archive_location(tmp_path, r, 128, True)[0].name == "inkling-trace.zip"
    assert archive_location(tmp_path, r, 128, False)[1] == "inflora/inkling-trace/2000/eval/000128/primary"


def test_inflora_trace_evidence_uses_zero_padded_stage(tmp_path):
    from experiments.long_training_retention.catalog import Run
    from experiments.long_training_retention.measure import evidence

    r = Run("inflora", "ouro-trace", 1000)
    assert evidence(tmp_path, r, 8).name == "inflora-1000-08.json"


@pytest.mark.parametrize("method", ["fisher", "inflora"])
def test_prefix_merge_uses_unmodified_bfloat16_base_and_restores_on_error(method):
    import torch
    from types import SimpleNamespace
    from looplora.backends import Target
    from experiments.long_training_retention.native import installed

    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)).requires_grad_(False)
    gen = torch.Generator().manual_seed(3)
    base = model[0].weight.clone()
    backend = SimpleNamespace(step=1, model=model, targets=lambda: iter([Target("v", model, "0")]))
    pairs = [(torch.randn(8, 8, generator=gen), torch.randn(8, 8, generator=gen)) for _ in range(4)]
    for k in [4, 1, 2]:
        if method == "fisher":
            data = {"v": {"all": {"branches": [{"a": a, "b": b} for a, b in pairs[:k]]}}}
            delta = torch.cat([b for a, b in pairs[:k]], 1) @ torch.cat([a for a, b in pairs[:k]])
        else:
            data = {"v": {"updates": pairs[:k], "subspace": None}}
            delta = torch.zeros(8, 8)
            for a, b in pairs[:k]:
                delta.addmm_(b, a)
        with pytest.raises(RuntimeError, match="interrupt"):
            with installed(backend, method, data, 3):
                assert torch.equal(
                    model(torch.eye(8, dtype=torch.bfloat16)), (base.float() + delta).bfloat16().T
                )
                raise RuntimeError("interrupt")
        assert torch.equal(model[0].weight, base)
