"""CPU checks for the packed native Q/V intervention and cache lifetime."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def cache():
    return import_module("experiments.cross-loop-prediction-seed11.cache")


def factors(out, first):
    return torch.randn(8, 5), torch.randn(out, 8), torch.randn(8, 8), first


def reference(state, alpha, x, output, previous):
    a, b, r, first = state
    z = x.float() @ a.T
    if previous is None and not first:
        return output
    residual = z if previous is None else z - (previous.float() @ a.T) @ r.T
    return (output.float() + alpha * (residual @ b.T)).to(output)


@pytest.mark.parametrize("capture, depth", [(True, 4), (False, 3)])
@torch.inference_mode()
def test_only_previous_loop_of_each_flat_token_is_used(cache, capture, depth):
    torch.manual_seed(11)
    branch = cache.Branch(5, 3, depth, "cpu", capture)
    worker = SimpleNamespace(probes={"q": branch})
    addresses = [x.data_ptr() for x in branch.buffers()]
    for first, alpha in ((False, 0.12), (True, -0.4), (False, 0.0)):
        state = factors(3, first)
        cache.replace(worker, {"q": state} if alpha else None, alpha)
        assert addresses and [x.data_ptr() for x in branch.buffers()] == addresses
        for count in (9, 2, 2, 1):
            previous = None
            for index in range(depth):
                x = torch.randn(count, 5).bfloat16()
                original = torch.randn(count, 3).bfloat16()
                expected = reference(state, alpha, x, original, previous)
                actual = branch(index, x, original.clone())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                previous = x
            assert branch.last is None


def test_malformed_probe_cannot_partially_replace_previous_factors(cache):
    branches = {k: cache.Branch(5, 3, 4, "cpu", True) for k in ("q", "v")}
    worker = SimpleNamespace(probes=branches)
    state = {k: factors(3, True) for k in branches}
    cache.replace(worker, state, 1.0)
    for bad in (
        {"q": state["q"]},
        {"q": factors(3, False), "v": factors(2, False)},
        state | {"v": (*state["v"][:2], torch.full((8, 8), torch.nan), True)},
    ):
        with pytest.raises(ValueError):
            cache.replace(worker, bad, -0.4)
        for key, branch in branches.items():
            torch.testing.assert_close(branch.a, state[key][0])
    with pytest.raises(ValueError):
        cache.replace(worker, None, 1.0)


def test_missing_pass_and_changed_layout_are_rejected(cache):
    branch = cache.Branch(5, 3, 3, "cpu", True)
    with pytest.raises(RuntimeError):
        branch(1, torch.ones(2, 5), torch.zeros(2, 3))
    branch(0, torch.ones(2, 5), torch.zeros(2, 3))
    with pytest.raises(RuntimeError):
        branch(1, torch.ones(1, 5), torch.zeros(1, 3))


class PackedLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class PackedAttention(nn.Module):
    q_size, kv_size = 4, 2
    split_sizes = (4, 2, 4, 1, 2, 2, 1)

    def __init__(self):
        super().__init__()
        self.qkv_proj = PackedLinear(5, 8, bias=False, dtype=torch.bfloat16)
        self.qkvr = nn.Linear(5, sum(self.split_sizes), bias=False, dtype=torch.bfloat16)

    def _project(self, x_q, x_k, x_v):
        sizes = self.split_sizes
        data = list(self.qkvr(x_q).split(sizes, dim=-1)[:6])
        data[4] = self.qkvr(x_k).split(sizes, dim=-1)[4]
        data[5] = self.qkvr(x_v).split(sizes, dim=-1)[5]
        return data

    def forward(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0, current_ut=None):
        if current_ut is not None:
            return self.qkv_proj(x_q)[0].split((4, 2, 2), dim=-1)
        if x_k is None:
            x_k = x_v = x_q
        return self._project(x_q, x_k, x_v)


@pytest.mark.parametrize("model", ["ouro", "inkling"])
@torch.inference_mode()
def test_packed_qkv_changes_only_q_v_using_native_pass_and_streams(cache, model):
    torch.manual_seed(11)
    layers = [SimpleNamespace(attn=PackedAttention(), self_attn=PackedAttention()) for _ in range(24)]
    worker = SimpleNamespace(
        model=SimpleNamespace(layers=layers, total_ut_steps=4),
        text_config=SimpleNamespace(num_loop_passes=3, loop_core_layers=range(6, 18)),
    )
    cache.install(worker, model)
    core = range(24) if model == "ouro" else range(6, 18)
    probe = {
        f"core.{i}.{key}_proj": factors(size, first)
        for i in core
        for key, size, first in [("q", 4, True), ("v", 2, False)]
    }
    assert worker.probes.keys() == probe.keys()
    cache.replace(worker, probe, 0.25)
    for i in (core.start, core.stop - 1):
        previous_q = previous_v = None
        for step in range(4 if model == "ouro" else 3):
            x, k, v = torch.randn(3, 9, 5).bfloat16()
            if model == "ouro":
                attn, v = layers[i].self_attn, x
                expected = list((x @ attn.qkv_proj.weight.T).split((4, 2, 2), dim=-1))
                actual = attn(None, x, current_ut=step)
            else:
                attn = layers[i].attn
                if step == 0:
                    k = v = x
                    actual = attn(None, x, pass_idx=step)
                else:
                    actual = attn(None, x, k, v, None, None, step)
                expected = PackedAttention._project(attn, x, k, v)
            expected[0] = reference(probe[f"core.{i}.q_proj"], 0.25, x, expected[0], previous_q)
            expected[-1] = reference(probe[f"core.{i}.v_proj"], 0.25, v, expected[-1], previous_v)
            previous_q, previous_v = x, v
            torch.testing.assert_close(list(actual), expected, rtol=0, atol=0)


def test_decoder_switches_anchors_and_scores_observed_tokens_in_order(monkeypatch, cache):
    decode = import_module("experiments.cross-loop-prediction-seed11.decode")
    branch = cache.Branch(5, 3, 4, "cpu", True)
    worker = SimpleNamespace(probes={"q": branch})
    config = SimpleNamespace(model="ouro", train_depth=4, max_length=16)

    def generate(requests, sampling, use_tqdm):
        if hasattr(sampling, "logprobs"):
            assert sampling.logprobs == 1 and sampling.ignore_eos and sampling.temperature == 0.0
            outputs = []
            for request in requests:
                ids = request["prompt_token_ids"]
                tokens = [ids[-1] + i + 1 for i in range(sampling.max_tokens)]
                probs = [{t: SimpleNamespace(logprob=-t)} for t in tokens]
                result = SimpleNamespace(token_ids=tokens, logprobs=probs)
                outputs.append(SimpleNamespace(prompt_token_ids=ids, outputs=[result]))
            return outputs
        assert sampling.prompt_logprobs == sampling.max_tokens == 1
        outputs = []
        for request in requests:
            ids = request["prompt_token_ids"]
            probs = [None] + [
                {99: SimpleNamespace(logprob=-0.1), t: SimpleNamespace(logprob=-t)} for t in ids[1:]
            ]
            outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=probs))
        return outputs

    loaded = []
    engine = SimpleNamespace(
        generate=generate,
        apply_model=lambda f: [f(worker)],
        llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False),
    )
    backend = SimpleNamespace(
        engine=engine,
        tokenizer=object(),
        sampling_params=SimpleNamespace,
        restore=loaded.append,
        predict_details=lambda rows, depth, task: (rows, [depth, task]),
    )
    monkeypatch.setattr(decode.inp, "config", lambda model, bench: config)
    monkeypatch.setattr(decode, "_backend", lambda cfg, depth: backend)
    decoder = decode.Decoder("ouro", "trace")
    with pytest.raises(RuntimeError):
        decoder.predict(["row"], "FOMC")
    decoder.anchor("A")
    decoder.set_probe({"q": factors(3, True)}, 0.2)
    assert branch.enabled and decoder.tokenizer is backend.tokenizer
    assert decoder.logprobs([[1, 2, 3], [4, 5]]) == [[-2, -3], [-5]]
    samples = decoder.sample_logprobs([[1], [3, 4]], steps=3)
    assert samples == [([1, 2, 3, 4], [-2, -3, -4]), ([3, 4, 5, 6, 7], [-5, -6, -7])]
    assert [scores[-3:] for scores in decoder.logprobs([ids for ids, _ in samples])] == [
        probs for _, probs in samples
    ]
    assert decoder.predict(["row"], "FOMC") == (["row"], [4, "FOMC"])
    engine.llm_engine.has_unfinished_requests = lambda: True
    with pytest.raises(RuntimeError):
        decoder.set_probe(None, 0.0)
    engine.llm_engine.has_unfinished_requests = lambda: False
    decoder.anchor("B")
    assert loaded == ["A", "B"] and not branch.enabled


def test_fp32_guard_rejects_reduced_matmul_precision(monkeypatch, cache):
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    with pytest.raises(RuntimeError, match="FP32"):
        cache.require_fp32()
