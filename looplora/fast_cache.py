"""Preallocated KV storage with the active-length semantics used by Ouro."""

from functools import partial

from torch import Tensor, promote_types
from transformers.cache_utils import DynamicCache, DynamicLayer


class _AppendOnlyLayer(DynamicLayer):
    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity
        self._key_storage = None
        self._value_storage = None

    def _append(self, states: Tensor, active: Tensor, storage: Tensor | None, start: int, end: int) -> Tensor:
        if start and (active.shape[:-2] != states.shape[:-2] or active.shape[-1] != states.shape[-1]):
            raise ValueError("Incoming states must match the cached batch, head, and head dimensions.")
        if active.device != states.device:
            raise ValueError("Incoming states and cache must be on the same device.")
        dtype = states.dtype if active.dtype == states.dtype else promote_types(active.dtype, states.dtype)
        shape = (*states.shape[:-2], self.capacity, states.shape[-1])
        # Cropping keeps the active prefix in this storage. A batch reorder, selection,
        # or repeat can replace the active tensor, in which case repack that prefix once.
        if (
            storage is None or storage.shape != shape or storage.dtype != dtype or storage.device != states.device
            or (start and active.data_ptr() != storage.data_ptr())
        ):
            storage = states.new_empty(shape, dtype=dtype)
            if start:
                storage[..., :start, :].copy_(active)
        storage[..., start:end, :].copy_(states)
        return storage

    def update(
        self, key_states: Tensor, value_states: Tensor, cache_kwargs: dict | None = None
    ) -> tuple[Tensor, Tensor]:
        start = self.get_seq_length()
        length = key_states.shape[-2]
        end = start + length
        if end > self.capacity:
            raise ValueError(f"KV cache capacity {self.capacity} cannot hold {end} tokens.")
        if value_states.shape[-2] != length:
            raise ValueError("Incoming key and value states must have the same token count.")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        keys = self._append(key_states, self.keys, self._key_storage, start, end)
        values = self._append(value_states, self.values, self._value_storage, start, end)
        self._key_storage, self._value_storage = keys, values
        self.keys, self.values = keys[..., :end, :], values[..., :end, :]
        return self.keys, self.values


class AppendOnlyCache(DynamicCache):
    """Append cache for inference, sized to the padded prompt plus its decode budget.

    Recurrent layer slots are created on demand. Only the populated prefix is exposed
    to attention and Transformers' dynamic mask and position calculations.
    """

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("KV cache capacity must be a positive integer.")
        super().__init__()
        self.capacity = capacity
        self.layer_class_to_replicate = partial(_AppendOnlyLayer, capacity)
