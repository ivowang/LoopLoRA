import copy
import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest
import torch


def storage():
    return import_module("experiments.trace-native-ce-seed11.inkling_storage")


def test_official_tensor_manifest_preserves_bits_names_and_shape():
    m = storage()
    t = torch.tensor([-0., 0., -1.25], dtype=torch.bfloat16)
    row = m.tensor_record(t)
    assert row == {"shape": [3], "bytes": 6, "dtype": "torch.bfloat16",
                   "sha256": hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}
    assert row != m.tensor_record(t.abs())
    assert row != m.tensor_record(t.view(3, 1))
    assert row != m.tensor_record(t.view(torch.int16))
    first = {"a": row, "b": m.tensor_record(t.float())}
    assert m.state_digest(first) == m.state_digest(dict(reversed(list(first.items()))))
    assert m.state_digest(first) != m.state_digest({"x": row, "b": first["b"]})


def test_reject_a_changed_reference_or_cache_even_if_metadata_matches(monkeypatch):
    m = storage()
    tensors = {"a": torch.tensor([1., -0.]), "b": torch.tensor([0.], dtype=torch.bfloat16)}
    records = {name: m.tensor_record(t) for name, t in tensors.items()}
    identity = {"loader": "pinned", "model": "pinned"}
    monkeypatch.setattr(m, "STATE_SHA256", m.state_digest(records))
    monkeypatch.setattr(m, "PACKED", {"b"})
    index = {"state_dict": records, "settings": identity}
    m.check_cache(index, identity, {"a": tensors["a"]}, set(records))
    bad = copy.deepcopy(index)
    bad["state_dict"]["b"]["dtype"] = "torch.float16"
    for metadata, expected, rest, keys in [
        (bad, identity, {"a": tensors["a"]}, set(records)),
        (index, {}, {"a": tensors["a"]}, set(records)),
        (index, identity, {"a": tensors["a"].abs()}, set(records)),
        (index, identity, tensors, set(records)),
        (index, identity, {}, set(records)),
        (index, identity, {"a": tensors["a"]}, {"a"}),
    ]:
        with pytest.raises(ValueError):
            m.check_cache(metadata, expected, rest, keys)


def test_validate_tensor_stream_including_the_final_partial_group():
    m = storage()
    inputs = {str(i): torch.tensor([i, -0.]) for i in range(17)}
    expected = {name: m.tensor_record(t) for name, t in inputs.items()}
    m.check_tensors(iter(inputs.items()), expected)
    for key in ("0", "11", "16"):
        with pytest.raises(ValueError, match=f"at {key}"):
            m.check_tensors(((name, t.abs() if name == key else t) for name, t in inputs.items()), expected)


def test_packed_training_rejects_another_worker_geometry_before_io(monkeypatch, tmp_path):
    m = storage()
    for devices, dtype, device, checkpointing in [(2, torch.bfloat16, "cuda", True),
                                                  (1, torch.float32, "cuda", True),
                                                  (1, torch.bfloat16, "cuda:1", True),
                                                  (1, torch.bfloat16, "cuda", False)]:
        monkeypatch.setattr(torch.cuda, "device_count", lambda: devices)
        with pytest.raises(ValueError, match="single"):
            m.load_packed(tmp_path, tmp_path, device, dtype, checkpointing=checkpointing)


def test_reproduce_separate_autograd_edges_at_inkling_device_boundaries():
    class Layer(torch.nn.Module):
        def forward(self, *args):
            return args

    text = torch.nn.Module()
    text.layers = torch.nn.ModuleList([Layer() for _ in range(24)])
    text.final_input = Layer()
    storage().preserve_transfer_edges(text)
    h, b, msg = [torch.ones(2, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    for i, layer in enumerate(text.layers):
        hidden, blocks, message = layer(h, b, msg)
        assert (hidden is not h) == (i in (0, 6, 18))
        assert (blocks is not b) == (1 <= i <= 5 or 7 <= i <= 12 or 18 <= i <= 23)
        assert message is msg
        assert torch.equal(hidden, h) and torch.equal(blocks, b)
        assert hidden.requires_grad and blocks.requires_grad
    returned_b, returned_h = text.final_input(b, h)
    assert returned_b is b and returned_h is not h
    (returned_h + returned_b).sum().backward()
    assert torch.equal(h.grad, b.grad) and h.grad.sum() == 2
    frozen = h.detach()
    assert text.layers[18](frozen, frozen) == (frozen, frozen)


def test_bf16_residual_sum_can_have_identical_loss_and_different_gradients():
    class Residual(torch.nn.Module):
        def forward(self, hidden, blocks):
            return -256 * blocks + 256 * blocks

    text = torch.nn.Module()
    text.layers = torch.nn.ModuleList([Residual() for _ in range(24)])
    text.final_input = Residual()
    storage().preserve_transfer_edges(text)
    for i, expected in [(17, 0), (18, 1), (23, 1)]:
        x = torch.ones(1, dtype=torch.bfloat16, requires_grad=True)
        loss = text.layers[i](torch.zeros_like(x), x) + x
        loss.backward()
        assert loss.item() == 1
        assert x.grad.item() == expected


def test_gpu_transfer_controls_match_archived_two_device_updates_only_with_copies():
    m = storage()
    folder = Path(m.__file__).parent / "report/efficiency"
    reference = {name: json.loads((folder / f"inkling-{file}.json").read_bytes())
                 for name, file in (("cryptarithm", "train"), ("FOMC", "fisher-prelude"),
                                    ("MeetingBank", "fisher-forward"))}
    for mode in ("no", "with"):
        receipt = json.loads((folder / f"inkling-single-{mode}-copies.json").read_bytes())
        assert (receipt["status"] == "passed") == (mode == "with")
        assert receipt["state_entries"] == 693 and receipt["expanded"] == 40
        assert receipt["weights_sha256"] == import_module("looplora.inkling").INKLING_WEIGHT_SHA256
        assert receipt["codec_sha256"] == hashlib.sha256((folder.parents[1] / "packed_experts.py").read_bytes()).hexdigest()
        for task in ("cryptarithm", "FOMC", "MeetingBank"):
            values = receipt[task]
            if task == "MeetingBank":
                ref = reference[task]["trials"][2]
                assert [v["mode"] for v in values] == ["original", "reuse-forward"]
                common = {"sampled_tokens_sha256", "rng_states_sha256", "observations", "target_tokens"}
                derivative = {"gradients_sha256", "summaries_sha256"}
            else:
                ref = reference[task]["measurements"][-1]
                assert len(values) == 3 and reference[task]["exact_parity"]
                common = {"loss", "tokens", "updates", "padded_tokens", "mean_weighted_regularizer",
                          "trainable_parameters", "clip_fraction", "epochs"}
                derivative = {"adapter_sha256", "gradients_sha256"}
            for i, result in enumerate(values):
                assert all(result[k] == ref[k] for k in common)
                measured = derivative | ({"fisher", "fisher_sha256"} if i == 2 else set())
                differences = {k for k in measured if result[k] != ref[k]}
                assert differences == set(result["different"])
                assert differences == (set() if mode == "with" else measured)
