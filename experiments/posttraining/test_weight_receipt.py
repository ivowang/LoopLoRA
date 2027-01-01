from hashlib import sha256

import numpy as np
import pytest
import torch

from . import report, weight_receipt as wr
from .common import sha, write
from .paired_probe import order


def test_bf16_ties_and_two_independent_roundings():
    base = np.array([[0x3F80, 0x3F81, 0xBF80, 0xBF81]], dtype="<u2")
    half = np.array([[1, 1, -1, -1]], dtype="<f4") / 256
    one = np.ones((1, 1), dtype="<f4")
    warm = wr.fold(base, half, one)
    assert warm.tolist() == [[0x3F80, 0x3F82, 0xBF80, 0xBF82]]
    assert np.array_equal(wr.fold(warm, half, one), warm)
    assert not np.array_equal(wr.fold(base, 2 * half, one), warm)
    with pytest.raises(ValueError, match="finite"):
        wr.fold(base, half * np.nan, one)


def test_layer_order_and_packed_parameter_order_are_distinct():
    # Scalar projections. Distinct bytes for Q, K, V, gate and up.
    src = {}
    expected = {}
    layers = 12  # Lexicographic order places layer 10 before layer 2.
    warm = np.ones((layers, 2, 1, 1), dtype="<f4")
    delta = warm.copy()
    delta[:, 1] *= 2
    for name in (
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.early_exit_gate.bias",
        "model.early_exit_gate.weight",
    ):
        src[name] = expected[name] = np.array([0x4000], dtype="<u2")
    for i in range(layers):
        p = f"model.layers.{i}."
        for k in (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
            "mlp.down_proj",
            "self_attn.o_proj",
        ):
            src[p + k + ".weight"] = expected[p + k + ".weight"] = np.array([0x3F80], dtype="<u2")
        src[p + "mlp.gate_proj.weight"] = np.array([0x4000], dtype="<u2")
        src[p + "mlp.up_proj.weight"] = np.array([0x4040], dtype="<u2")
        expected[p + "mlp.gate_up_proj.weight"] = np.array([0x4000, 0x4040], dtype="<u2")
        for proj, value in zip("qkv", (0x3F80, 0x4000 + i, 0x4000), strict=True):
            src[p + f"self_attn.{proj}_proj.weight"] = np.array([[value]], dtype="<u2")
        expected[p + "self_attn.qkv_proj.weight"] = np.array(
            [0x4040, 0x4000 + i, 0x40A0], dtype="<u2"
        )
    hashes, full = wr.checksums(src, (warm, warm), {"seq-rl-128": (warm, delta)}, layers)
    packed = b"".join(expected[k].tobytes() for k in sorted(expected))
    assert full == dict(
        parameters_sha=sha256(packed).hexdigest(),
        parameter_bytes=len(packed),
        parameter_tensors=5 + 8 * layers,
    )
    for point, q, v in (("start", 0x4000, 0x4040), ("seq-rl-128", 0x4040, 0x40A0)):
        qkv = np.array([[q, 0x4000 + i, v] for i in range(layers)], dtype="<u2")
        assert hashes[point] == sha256(qkv).hexdigest()
    damaged = {**src, "model.layers.0.self_attn.k_proj.weight": np.zeros((2, 1), dtype="<u2")}
    with pytest.raises(ValueError, match="QKV shape"):
        wr.checksums(damaged, (warm, warm), {}, layers)
    del src["model.layers.0.mlp.gate_proj.weight"]
    with pytest.raises(ValueError, match="layout"):
        wr.checksums(src, (warm, warm), {"seq-rl-128": (warm, delta)}, layers)


def test_checkpoint_is_bound_to_step_and_warm_source(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_ROOT", str(tmp_path))
    folder = tmp_path / "runs/seq-rl"
    folder.mkdir(parents=True)
    file = folder / "step-128.pt"
    a = torch.ones(24, 2, 8, 2048)
    b = torch.zeros(24, 2, 2048, 8)
    torch.save({"a": a, "b": b}, file)
    fp = sha256(a.numpy().tobytes() + b.numpy().tobytes()).hexdigest()
    cfg = dict(arm="seq-rl", model="base", warm="warm")
    write(folder / "config.json", cfg)
    journal = folder / "steps/128.json"
    row = dict(arm="seq-rl", step=128, adapter=fp, checkpoint=sha(file))
    write(journal, row)
    args = ("seq-rl", 128, "base", "warm")
    factors, receipt = wr.adapter(*args)
    assert receipt == dict(checkpoint_sha=sha(file), adapter_sha=fp)
    assert np.array_equal(factors[0], a.numpy()) and np.array_equal(factors[1], b.numpy())
    with pytest.raises(ValueError):
        wr.adapter(*args[:3], "wrong")
    for k, v in (("step", 64), ("checkpoint", "edited"), ("adapter", "edited")):
        write(journal, {**row, k: v})
        with pytest.raises(ValueError):
            wr.adapter(*args)


def test_cpu_file_round_trip_skips_only_unfinished_steps(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setenv("PS_ROOT", str(tmp_path))
    monkeypatch.setenv("BASE_MODEL", str(tmp_path))
    monkeypatch.setattr(wr, "WIDTH", 1)
    monkeypatch.setattr(wr, "RANK", 1)
    source = {
        k: torch.ones(1, 1, dtype=torch.bfloat16)
        for names in wr.packed_layout(24).values()
        for k in names
    }
    model = tmp_path / "model.safetensors"
    save_file(source, model)
    monkeypatch.setattr(wr, "verified_corpus", lambda: {"base_weights": sha(model)})
    folder = tmp_path / "runs/warm"
    folder.mkdir(parents=True)
    checkpoint = folder / "step-096.pt"
    a = torch.ones(24, 2, 1, 1)
    torch.save({"a": a, "b": a.clone()}, checkpoint)
    fp = sha256(a.numpy().tobytes() * 2).hexdigest()
    cfg = dict(arm="warm", model=sha(model), warm=None)
    receipt = dict(checkpoint=sha(checkpoint), adapter=fp)
    write(folder / "config.json", cfg)
    write(folder / "steps/096.json", dict(arm="warm", step=96, **receipt))
    write(folder / "complete.json", dict(signature=cfg, **receipt))
    (row,) = wr.run(False)
    assert row["point"] == "start" and row["qkv_bytes"] == 144
    assert (
        row["qkv_sha"] == sha256(np.array([0x4000, 0x3F80, 0x4000] * 24, dtype="<u2")).hexdigest()
    )
    with pytest.raises(FileNotFoundError, match="seq-sft-064"):
        wr.run(True)
    write(tmp_path / "runs/seq-sft/steps/064.json", {})
    with pytest.raises(FileNotFoundError, match="seq-sft-064"):
        wr.run(False)
    write(folder / "complete.json", dict(signature=cfg, **{**receipt, "adapter": "changed"}))
    with pytest.raises(ValueError, match="warm run"):
        wr.run(False)


def test_complete_export_requires_both_probe_orders_and_entire_arc_history(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_ROOT", str(tmp_path))
    monkeypatch.setattr(report, "OUT", tmp_path)
    rows = {}
    for part in ("early", "end"):
        for direction in ("forward", "reverse"):
            for j, p in enumerate(order(part, direction), start=1):
                q = sha256(p.encode()).hexdigest()
                rows[p] = dict(
                    point=p, qkv_sha=q, parameters_sha="full" if p == "seq-rl-128" else ""
                )
                file = tmp_path / f"paired-{part}-{direction}/{p}.json"
                meta = dict(point=p, qkv=q, part=part, direction=direction, position=j)
                write(file, meta)
    monkeypatch.setattr(wr, "rebuild", lambda complete: {p: dict(r) for p, r in rows.items()})
    probe = []
    for action in (
        "fresh",
        "repeat",
        "reload",
        "other_without_draw",
        "back_without_draw",
        "other",
        "back_after_draw",
        "repeat_after_draw",
    ):
        p = "mixed-rl-128" if action.startswith("other") else "seq-rl-128"
        probe.append(dict(action=action, point=p, qkv=rows[p]["qkv_sha"]))
    probe[0]["parameters"] = "full"
    for gpu in (0, 3):
        history = tmp_path / f"diagnostics/arc-history-g{gpu}.json"
        write(history, probe)
    initial = tmp_path / "diagnostics/arc-history.json"
    write(initial, [{**probe[0], "qkv": "altered"}, *probe[1:]])
    with pytest.raises(ValueError, match="QKV mismatch"):
        wr.run(False)
    write(initial, [{k: v for k, v in entry.items() if k != "parameters"} for entry in probe])
    out = tmp_path / "folded-weights.csv"
    file.unlink()
    assert len(wr.run(False)) == 13 and not out.exists()
    with pytest.raises(FileNotFoundError):
        wr.run(True)
    for field, value in (("qkv", "changed"), ("direction", "wrong"), ("position", 77)):
        write(file, {**meta, field: value})
        with pytest.raises(ValueError):
            wr.run(True)
    write(file, meta)
    for bad in (
        probe[:-1],
        [{**probe[0], "parameters": "wrong"}, *probe[1:]],
        [*probe[:-1], {**probe[-1], "qkv": "edited"}],
    ):
        write(history, bad)
        with pytest.raises(ValueError):
            wr.run(True)
    assert not out.exists()
    write(history, probe)
    checked = {row["point"]: row for row in wr.run(True)}
    assert len(checked) == 13 and all(r["paired_probes"] == 2 for r in checked.values())
    assert checked["seq-rl-128"]["arc_probes"] == 3
    assert checked["seq-rl-128"]["parameter_probes"] == 2
    assert checked["mixed-rl-128"]["parameter_probes"] == 0
    assert len(out.read_text().splitlines()) == 14
