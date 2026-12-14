from types import SimpleNamespace

import torch
from torch import nn

from looplora.inkling import InklingBackend, training_placement
from looplora.run import Config
from looplora.training import AdapterBank, METHODS


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        for name in ("q_proj", "v_proj"):
            projection = nn.Module()
            projection.linear = nn.Linear(4, 4, bias=False)
            setattr(self.self_attn, name, projection)

    def forward(self, hidden, *, cache_offset=0):
        return hidden + self.self_attn.q_proj.linear(hidden) + self.self_attn.v_proj.linear(hidden)


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            loop_num_passes=3, loop_layer_index_start=1, loop_layer_index_end=3,
        )
        self.embed_tokens = nn.Embedding(9, 4)
        self.layers = nn.ModuleList(TinyLayer() for _ in range(4))

    def forward(self, *, input_ids=None, inputs_embeds=None, attention_mask, use_cache):
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        hidden = self.layers[0](hidden)
        for index in range(self.config.loop_num_passes):
            offset = 0 if index == 0 else 3 + 2 * (index - 1)
            for layer in self.layers[1:3]:
                hidden = layer(hidden, cache_offset=offset)
        return SimpleNamespace(last_hidden_state=self.layers[-1](hidden))


class TinyInkling(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyText()
        self.config = self.model.config
        self.lm_head = nn.Linear(4, 7, bias=False)

    @staticmethod
    def logit_softcap(logits):
        return 30 * torch.tanh(logits / 30)


def test_inkling_native_readouts_targets_and_gradients():
    model = TinyInkling()
    backend = InklingBackend(model, SimpleNamespace(pad_token_id=0))
    expected_targets = {f"core.{layer}.{name}" for layer in (1, 2) for name in ("q_proj", "v_proj")}
    assert {target.name for target in backend.targets()} == expected_targets

    ids = torch.tensor([[2, 4, 6]])
    mask = torch.ones_like(ids)
    short, native = backend.hidden_at_depths(ids, mask, (2, 3))
    assert backend.calls == [1, 2, 3]
    assert model.config.loop_num_passes == 3
    torch.testing.assert_close(native, model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state)
    assert not torch.allclose(short, native)
    embedded = model.model.embed_tokens(ids).requires_grad_()
    equivalent, = backend.hidden_from_embeds(embedded, mask, (3,))
    torch.testing.assert_close(equivalent, native)
    torch.testing.assert_close(backend.project(equivalent), model.logit_softcap(model.lm_head(native).float()))
    backend.project(equivalent).sum().backward()
    assert embedded.grad is not None and all(param.grad is None for param in model.parameters())

    bank = AdapterBank(backend, METHODS["shared_fisher_lora"], 3, 2.0)
    bank.start_task(2)
    backend.project(backend.hidden(ids, mask, 3)).sum().backward()
    assert all(part.branches[0].b.grad is not None for part in bank.parts())


def test_inkling_placement_and_native_recipe():
    placement = training_placement(24, 6, 18, 0, 1)
    assert {placement[f"model.layers.{i}"] for i in range(6, 18)} == {0}
    assert {placement[f"model.layers.{i}"] for i in (*range(6), *range(18, 24))} == {1}
    assert placement["model.message_input"] == placement["lm_head"] == 0
    config = Config(
        "data.json", "run", "order1", model="inkling", method="shared_fisher_lora",
        train_depth=3, depths=(3,), primary_depths=(3,), shared_fisher_readouts=(2, 2, 2, 3, 3, 3),
        eval_backend="vllm", deferred_evaluation=True, frozen_reference="frozen.json",
    )
    config.validate()
