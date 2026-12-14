from types import SimpleNamespace
from importlib import import_module

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from looplora.inkling_vllm import (
    InklingPromptVLLM,
    InklingVLLM,
    _allow_prompt_embeddings,
    _normalized_embeddings,
    _restore_worker,
    _set_worker_head,
)


def test_reloading_q_and_v_folds_from_original_weights(tmp_path):
    core = range(6, 18)
    sizes = (4, 2, 4, 1, 2, 2, 1)
    layers = []
    bank, original, expected = {}, {}, {}
    for index in range(24):
        projection = nn.Linear(3, sum(sizes), bias=False, dtype=torch.bfloat16)
        projection.weight.data.fill_(-10)
        attention = SimpleNamespace(qkvr=projection, split_sizes=sizes)
        layers.append(SimpleNamespace(attn=attention))
        if index in core:
            for target, shard, key in (("q_proj", 0, "wq_du"), ("v_proj", 5, "wv_dv")):
                name = f"core.{index}.{target}"
                weight = torch.full((sizes[shard], 3), index, dtype=torch.bfloat16)
                a = torch.tensor([[1., 0., 2.]])
                b = torch.arange(1, sizes[shard] + 1).float().unsqueeze(1)
                bank[name] = {"all": {"branches": [{"a": a, "b": b}]}}
                original[f"model.llm.layers.{index}.attn.{key}.weight"] = weight
                expected[index, shard] = (weight.float() + b @ a).to(weight)
    model = SimpleNamespace(model=SimpleNamespace(layers=layers),
                            text_config=SimpleNamespace(num_loop_passes=3, loop_core_layers=core))
    checkpoint = tmp_path / "base.safetensors"
    save_file(original, checkpoint)
    config = SimpleNamespace(method="lora", train_depth=3, half_life=2., continuation="last")

    for _ in range(2):
        _restore_worker(model, weights=checkpoint, bank=bank, config=config, depth=3)
        for index, layer in enumerate(layers):
            for shard, weight in enumerate(layer.attn.qkvr.weight.split(sizes, dim=0)):
                torch.testing.assert_close(weight, expected.get((index, shard), torch.full_like(weight, -10.)))

    bank["core.6.v_proj"] = {"all": {"branches": []}}
    bank["core.17.q_proj"] = {"all": {"branches": [{"a": torch.empty(1, 2), "b": torch.empty(4, 1)}]}}
    with pytest.raises(ValueError, match="shape"):
        _restore_worker(model, weights=checkpoint, bank=bank, config=config, depth=3)
    torch.testing.assert_close(layers[6].attn.qkvr.weight.split(sizes)[5], expected[6, 5])


def test_prompt_assembly_reuses_the_native_token_embedding_and_preserves_prefixes():
    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4, dtype=torch.bfloat16)
            self.embed_norm = nn.RMSNorm(4, eps=1e-6, dtype=torch.bfloat16)

        def embed_input_ids(self, ids):
            return self.embed_norm(self.embed_tokens(ids))

    text = Text()
    model = SimpleNamespace(model=text, text_config=SimpleNamespace(padded_vocab_size=8, vocab_size=7))
    engine = object.__new__(InklingPromptVLLM)
    engine.embedding, engine.vocab_size = _normalized_embeddings(model)
    engine.length = 2
    ids = [[1, 2, 3], [0]]
    prefixes = torch.arange(16).reshape(2, 2, 4).float() - 8

    assert engine.vocab_size == 7
    for index, assembled in enumerate(engine.inputs(ids, prefixes)):
        torch.testing.assert_close(assembled[:2], prefixes[index].to(torch.bfloat16))
        torch.testing.assert_close(assembled[2:], text.embed_input_ids(torch.tensor(ids[index])))


def test_prompt_initializer_restores_the_native_guard_even_after_a_failure():
    class Base:
        def __init__(self, *, vllm_config, prefix=""):
            if vllm_config.model_config.enable_prompt_embeds:
                raise ValueError("native prompt embedding guard")
            if prefix:
                raise RuntimeError(prefix)

    class Native(Base):
        pass

    config = SimpleNamespace(model_config=SimpleNamespace(enable_prompt_embeds=True))
    with _allow_prompt_embeddings(Native):
        Native(vllm_config=config)
        assert config.model_config.enable_prompt_embeds
        with pytest.raises(RuntimeError, match="setup failure"):
            Native(vllm_config=config, prefix="setup failure")
        assert config.model_config.enable_prompt_embeds
    assert "__init__" not in Native.__dict__
    with pytest.raises(ValueError, match="native prompt embedding guard"):
        Native(vllm_config=config)


def test_hide_head_adds_float_residual_after_native_softcap_and_can_be_reset():
    class CappedHead(nn.Module):
        def forward(self, lm_head, hidden):
            return 30 * (lm_head(hidden)[..., :3] / 30).tanh()

    head = nn.Linear(2, 4, bias=False, dtype=torch.bfloat16)
    head.weight.data.fill_(25.)
    capped_head = CappedHead()
    worker = SimpleNamespace(lm_head=head, logits_processor=capped_head,
                             text_config=SimpleNamespace(vocab_size=3))
    hidden = torch.tensor([[2., 2.]], dtype=torch.bfloat16)
    input_factor = torch.tensor([[3., 1.]])
    output_factor = torch.tensor([[1.], [3.], [4.]])
    base = capped_head(head, hidden)
    delta = F.linear(F.linear(hidden.float(), input_factor), output_factor)

    _set_worker_head(worker, factors=(input_factor, output_factor))
    torch.testing.assert_close(capped_head(head, hidden), base.float() + delta)
    _set_worker_head(worker, factors=(input_factor, -output_factor))
    torch.testing.assert_close(capped_head(head, hidden), base.float() - delta)
    with pytest.raises(ValueError, match="vocabulary"):
        _set_worker_head(worker, factors=(input_factor, torch.ones(4, 1)))
    torch.testing.assert_close(capped_head(head, hidden), base.float() - delta)
    _set_worker_head(worker, factors=None)
    torch.testing.assert_close(capped_head(head, hidden), base)


def test_inkling_rejects_non_native_depth_before_creating_an_engine():
    with pytest.raises(ValueError, match="three-pass"):
        InklingVLLM(None, depth=2)


def test_inkling_text_batches_match_prompt_lengths_and_preserve_sample_order():
    batches = []

    def generate(requests, params, *, use_tqdm):
        ids = [row["prompt_token_ids"] for row in requests]
        batches.append(ids)
        return [SimpleNamespace(prompt_token_ids=source, outputs=[SimpleNamespace(token_ids=[source[0]])])
                for source in ids]

    backend = object.__new__(InklingVLLM)
    backend.config = SimpleNamespace(eval_batch=2)
    backend.sampling_params = SimpleNamespace
    backend.engine = SimpleNamespace(generate=generate)
    sources = [[1], [2, 2], [3, 3, 3], [4, 4], [5]]

    assert backend.generate_tokens(sources, 1) == [[1], [2], [3], [4], [5]]
    assert batches == [[sources[2], sources[1]], [sources[3], sources[0]], [sources[4]]]


def test_prompt_parity_bounds_rare_tokens_in_probability_space():
    preflight = import_module("experiments.inkling-mini-trace-crg-seed11.preflight")
    reference = torch.tensor([.01, *([.5] * 11)]).log()
    close = torch.tensor([.05, *([.5] * 11)]).log()
    observed = preflight.compare_prompt_probabilities(reference, close, "rare token")
    assert observed["max_absolute_error"] > .8
    assert observed["max_tail_probability_error"] == pytest.approx(.04)

    for probability in (.075, .20):
        mismatch = torch.tensor([probability, *([.5] * 11)]).log()
        with pytest.raises(ValueError, match="Prompt probability mismatch"):
            preflight.compare_prompt_probabilities(reference, mismatch, "wrong probability")
