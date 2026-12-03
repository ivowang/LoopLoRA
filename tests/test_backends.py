import torch

from looplora.adapters import AdaptedLinear, Basis
from looplora.backends import load_backend
from looplora.training import CausalBatch, encode_pair, pack_examples, target_logits


def test_toy_backend_unrolls_and_adapter_receives_gradient_at_each_step():
    backend = load_backend("toy", device="cpu", dtype=torch.float32)
    targets = list(backend.targets())
    wrappers = []
    for target in targets:
        layer = AdaptedLinear(getattr(target.parent, target.attribute), Basis("exponential", 4),
                              lambda: backend.step, target.slices)
        setattr(target.parent, target.attribute, layer)
        layer.start_task(2)
        wrappers.append(layer)
    ids = torch.tensor([[8, 11, 19, 14]])
    state = backend.hidden(ids, torch.ones_like(ids), depth=4)
    assert backend.calls == [1, 2, 3, 4]
    backend.project(state[:, -1]).square().mean().backward()
    assert all(wrapper.parts["all"].branches[-1].b.grad.abs().sum() > 0 for wrapper in wrappers)
    assert backend.generate(ids, torch.ones_like(ids), 5, 3).shape[0] == 1


def test_target_only_lm_head_and_preserved_target_in_truncated_pairs():
    backend = load_backend("toy", device="cpu", dtype=torch.float32)
    entry = encode_pair(backend.tokenizer, {"prompt": "context " * 5, "target": "ABC"}, 10)
    assert len(entry.ids) == 10 and len(entry.target_ids) == 4
    batch = pack_examples([entry], backend.tokenizer.pad_token_id, "cpu")
    logits, gold = target_logits(backend, batch, 2)
    assert logits.shape == (4, backend.tokenizer.vocab_size)
    assert torch.equal(gold, torch.tensor(entry.target_ids))
    assert backend.calls == [1, 2]


def test_shifted_masking_with_padding():
    backend = load_backend("toy", device="cpu", dtype=torch.float32)
    bt = CausalBatch(torch.tensor([[4, 2, 0], [3, 10, 2]]),
                     torch.tensor([[1, 1, 0], [1, 1, 1]]),
                     torch.tensor([[-100, 2, -100], [-100, 10, 2]]))
    _, gold = target_logits(backend, bt, 2)
    assert gold.tolist() == [2, 10, 2]
