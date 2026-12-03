import pytest
import torch
from transformers.cache_utils import DynamicCache


def _kv(batch, length, offset=0):
    values = torch.arange(offset, offset + batch * length * 12, dtype=torch.float32).view(batch, length, 3, 4)
    keys = values.transpose(1, 2)
    return keys, keys.mul(-0.5)


def test_cache_uses_active_lengths_and_reuses_per_layer_storage():
    from looplora.fast_cache import AppendOnlyCache

    dynamic = DynamicCache()
    capacity = 11
    cache = AppendOnlyCache(capacity)
    pointers = {}
    assert isinstance(cache, DynamicCache)
    assert cache.layer_class_to_replicate is not None
    assert not cache.is_compileable

    offset = 0
    for length in (4, 1, 2):
        positions = torch.arange(offset, offset + length)
        for layer in (0, 2, 7):
            assert cache.get_seq_length(layer) == dynamic.get_seq_length(layer) == offset
            assert cache.get_mask_sizes(positions, layer) == dynamic.get_mask_sizes(positions, layer) == (offset + length, 0)
            assert cache.get_max_cache_shape(layer) == dynamic.get_max_cache_shape(layer) == -1
            keys, values = _kv(2, length, offset * 100 + layer * 1000)
            real = cache.update(keys, values, layer, {"cache_position": positions})
            expected = dynamic.update(keys, values, layer, {"cache_position": positions})
            for actual, reference in zip(real, expected, strict=True):
                assert actual.shape == reference.shape == (2, 3, offset + length, 4)
                assert torch.equal(actual, reference)
                assert actual.untyped_storage().nbytes() == 2 * 3 * capacity * 4 * actual.element_size()
            current_ptrs = tuple(tensor.data_ptr() for tensor in real)
            assert pointers.setdefault(layer, current_ptrs) == current_ptrs
            assert cache[layer] == real
        offset += length
    assert len(cache) == len(dynamic) == 8
    assert cache.get_seq_length() == 7
    assert cache[1] == (None, None)


def test_capacity_overflow_preserves_cached_tokens():
    from looplora.fast_cache import AppendOnlyCache

    cache = AppendOnlyCache(3)
    prefix = _kv(2, 2)
    cache.update(*prefix, 0)
    with pytest.raises(ValueError, match="capacity"):
        cache.update(*_kv(2, 2, 100), 0)
    assert cache.get_seq_length() == 2
    for actual, expected in zip(cache[0], prefix, strict=True):
        assert torch.equal(actual, expected)
    cache.update(*_kv(2, 1, 200), 0)
    assert cache.get_seq_length() == 3


@pytest.mark.parametrize("capacity", [0, -1])
def test_cache_requires_positive_capacity(capacity):
    from looplora.fast_cache import AppendOnlyCache

    with pytest.raises(ValueError, match="capacity"):
        AppendOnlyCache(capacity)


def test_appending_after_crop_and_batch_reorder_matches_dynamic_cache():
    from looplora.fast_cache import AppendOnlyCache

    cache = AppendOnlyCache(8)
    dynamic = DynamicCache()
    for candidate in (cache, dynamic):
        candidate.update(*_kv(2, 3), 0)
        candidate.crop(-1)
        candidate.reorder_cache(torch.tensor([1, 0, 1]))
    update = _kv(3, 1, 200)
    for actual, expected in zip(cache.update(*update, 0), dynamic.update(*update, 0), strict=True):
        assert torch.equal(actual, expected)
    assert cache.get_seq_length() == dynamic.get_seq_length() == 3


def test_left_padded_greedy_generation_matches_dynamic_cache():
    from transformers import LlamaConfig, LlamaForCausalLM

    from looplora.fast_cache import AppendOnlyCache

    config = LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=32,
        bos_token_id=1, pad_token_id=0, eos_token_id=None,
    )
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = LlamaForCausalLM(config).eval()
    ids = torch.tensor([[0, 0, 1, 2], [1, 8, 6, 7], [0, 1, 2, 3]])
    mask = ids.ne(0).long()
    kwargs = dict(attention_mask=mask, max_new_tokens=5, do_sample=False, return_dict_in_generate=True, output_scores=True)
    cache = AppendOnlyCache(ids.shape[-1] + kwargs["max_new_tokens"])
    with torch.inference_mode():
        stock = model.generate(ids, past_key_values=DynamicCache(), **kwargs)
        optimized = model.generate(ids, past_key_values=cache, **kwargs)
    assert optimized.past_key_values is cache
    assert torch.equal(optimized.sequences, stock.sequences)
    assert cache.get_seq_length() == stock.past_key_values.get_seq_length() == 8
    for actual, expected in zip(optimized.scores, stock.scores, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
