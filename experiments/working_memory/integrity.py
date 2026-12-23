"""Independent digests of the actual folded Q/V tensors on both sides of a checkpoint."""

from hashlib import sha256

import torch

from looplora.inflora_layer import InfLoRALinear


def tensor_hash(t):
    data = t.detach().contiguous().view(torch.uint8).cpu().numpy()
    h = sha256(str((t.dtype, tuple(t.shape))).encode())
    h.update(data)
    return h.hexdigest()


@torch.no_grad()
def training_weights(bank):
    if bank is None:
        return {}
    bank.set_folded(True)
    try:
        result = {}
        for name, layer in bank.layers.items():
            if isinstance(layer, InfLoRALinear):
                weight = layer.merged_weight if layer.merged_weight is not None else layer.base.weight
            else:
                weight = layer._merged_base
            result[name] = tensor_hash(weight)
        return result
    finally:
        bank.set_folded(False)


@torch.no_grad()
def worker_weights(runner, model):
    layers = runner.get_model().model.layers
    result = {}
    indices = range(len(layers)) if model == "ouro" else range(6, 18)
    for index in indices:
        if model == "ouro":
            module = layers[index].self_attn
            q, _, v = module.qkv_proj.weight.split((module.q_size, module.kv_size, module.kv_size), dim=0)
        else:
            module = layers[index].attn
            parts = module.qkvr.weight.split(module.split_sizes, dim=0)
            q, v = parts[0], parts[5]
        result[f"core.{index}.q_proj"] = tensor_hash(q)
        result[f"core.{index}.v_proj"] = tensor_hash(v)
    return result

