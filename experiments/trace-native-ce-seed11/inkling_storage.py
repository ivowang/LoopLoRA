"""Lossless storage of frozen Inkling experts for a single training worker.

The reference is the text model materialized by the released BF16 loader.
Never cast the loaded state dict wholesale. Some of its tensors are FP32.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from time import monotonic

import torch

from looplora.inkling import (INKLING_CORE, INKLING_DEPTH, INKLING_WEIGHT_FILE,
                              InklingBackend, load_inkling, verified_weight_digest)
from looplora.run import event, write_json, write_weights
from .packed_experts import install_projection


PROJECTIONS = {"gate_up_proj": "w13", "down_proj": "w2"}
PACKED = {f"model.layers.{i}.mlp.experts.{key}" for i in range(20) for key in PROJECTIONS}
# All 693 names, shapes, dtypes, lengths and byte hashes of the official model.
STATE_SHA256 = "d7697b838d0f74768e136f3a93a86ea55701c006e8bf9504e20ac04a4ea7fd2e"


def tensor_record(tensor):
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return {"shape": list(tensor.shape), "bytes": tensor.nbytes, "dtype": str(tensor.dtype),
            "sha256": sha256(memoryview(data.numpy())).hexdigest()}


def state_digest(records):
    return sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(snapshot):
    return {"model": verified_weight_digest(snapshot), "loader": sha256(getsource(load_inkling).encode()).hexdigest()}


def text_config(snapshot):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True).get_text_config()
    core = (config.loop_layer_index_start, config.loop_layer_index_end)
    if core != INKLING_CORE or config.loop_num_passes != INKLING_DEPTH or config.num_hidden_layers != 24:
        raise ValueError("Expected the original three-pass Inkling configuration.")
    if getattr(config, "quantization_config", None) is not None:
        del config.quantization_config
    return config


def prepare_cache(snapshot, cache):
    """Materialize the official CPU model once. Only 653 unchanged tensors are cached."""
    from transformers import Inkling2LoopForCausalLM

    start = monotonic()
    cache.mkdir(parents=True, exist_ok=True)
    if any((cache / name).exists() for name in ("weights.json", "rest.pt")):
        raise FileExistsError(f"Select an empty Inkling cache directory, found files at {cache}.")
    settings = identity(snapshot)
    model, info = Inkling2LoopForCausalLM.from_pretrained(
        str(snapshot), config=text_config(snapshot), dtype=torch.bfloat16, attn_implementation="eager",
        experts_implementation="grouped_mm", use_kernels=False, output_loading_info=True, local_files_only=True)
    unexpected = [key for key in info.get("unexpected_keys", ()) if not key.startswith("model.visual.")]
    if info.get("missing_keys") or info.get("mismatched_keys") or unexpected:
        raise ValueError(f"Incomplete Inkling text weights {info!r}.")
    state = model.state_dict()
    records = {name: tensor_record(tensor) for name, tensor in state.items()}
    if state_digest(records) != STATE_SHA256:
        raise ValueError("The reference BF16 conversion changed.")
    write_weights(cache / "rest.pt", {k: v.contiguous() for k, v in state.items() if k not in PACKED})
    write_json(cache / "weights.json", {"settings": settings, "state_dict": records, "seconds": monotonic() - start})


def check_cache(index, settings, rest, expected):
    records = index["state_dict"]
    if (settings != index["settings"] or state_digest(records) != STATE_SHA256
            or set(records) != expected or set(rest) != expected - PACKED):
        raise ValueError("The reference, tensor names or frozen weight index changed.")
    check_tensors(rest.items(), records)


def check_tensors(tensors, records):
    """Overlap CPU SHA-256 checks with the next materialization. Keep one expansion on CUDA."""
    def verify(name, tensor):
        if tensor_record(tensor) != records[name] or not tensor.is_contiguous():
            raise ValueError(f"Invalid frozen Inkling weight at {name}.")

    pending = deque()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, tensor in tensors:
            pending.append(pool.submit(verify, name, tensor.detach().cpu()))
            del tensor
            if len(pending) == 6:
                pending.popleft().result()
        for future in pending:
            future.result()


def expanded_projections(model):
    for name in sorted(PACKED):
        owner, attr = name.rsplit(".", 1)
        yield name, getattr(model.get_submodule(owner), attr)


def packed_model(snapshot, cache, settings, records):
    from safetensors import safe_open
    from transformers import Inkling2LoopForCausalLM

    config = text_config(snapshot)
    config._attn_implementation = "eager"
    config._experts_implementation = "grouped_mm"
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config).bfloat16().requires_grad_(False)
    rest = torch.load(cache / "rest.pt", map_location="cpu", mmap=True, weights_only=True)
    check_cache(records, settings, rest, set(model.state_dict()))
    info = model.load_state_dict(rest, assign=True, strict=False)
    if set(info.missing_keys) != PACKED or info.unexpected_keys:
        raise ValueError("Unexpected projections during frozen weight restoration.")
    with safe_open(str(snapshot / INKLING_WEIGHT_FILE), framework="pt", device="cpu") as f:
        for i in range(20):
            for key, short in PROJECTIONS.items():
                prefix = f"model.llm.layers.{i}.mlp.experts.{short}_weight"
                values = [f.get_tensor(prefix + tag) for tag in ("", "_scale", "_amax", "_outer_scale_denominator")]
                install_projection(model.model.layers[i].mlp.experts, key, *values)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("The frozen Inkling model still contains meta tensors.")
    return model


def preserve_transfer_edges(text):
    """Reproduce the distinct backward edges created by the reference device transfers.

    The block history feeds two residuals in a layer. On two devices their
    contributions accumulate into that layer's copy first. Reusing the source
    directly can reorder BF16 additions even with identical forward activations.
    History is extended on the incoming hidden state's device at 0, 6, 12 and 18.
    """
    def copy_inputs(index):
        def copy(_module, args):
            hidden, blocks, *rest = args
            if index in (0, 6, 18) and hidden.requires_grad:
                hidden = hidden.to(device=hidden.device, copy=True)
            if (1 <= index <= 5 or 7 <= index <= 12 or 18 <= index <= 23) and blocks.requires_grad:
                blocks = blocks.to(device=blocks.device, copy=True)
            return hidden, blocks, *rest
        return copy

    def readout(_module, args):
        blocks, hidden = args
        return blocks, hidden.to(device=hidden.device, copy=True)

    for i, layer in enumerate(text.layers):
        layer.register_forward_pre_hook(copy_inputs(i))
    text.final_input.register_forward_pre_hook(readout)


def load_packed(snapshot, cache, device, dtype, *, checkpointing):
    device = torch.device(device)
    if (device.type != "cuda" or device.index not in (None, 0) or torch.cuda.device_count() != 1
            or dtype != torch.bfloat16 or not checkpointing):
        raise ValueError("Expected a single CUDA worker with BF16 and activation checkpointing.")
    from transformers import AutoTokenizer

    start = monotonic()
    settings = identity(snapshot)
    index = json.loads((cache / "weights.json").read_bytes())
    model = packed_model(snapshot, cache, settings, index).to("cuda:0")
    event("inkling_compact_storage", tensors=len(index["state_dict"]), bytes=torch.cuda.memory_allocated())
    check_tensors(expanded_projections(model), index["state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if (not all(layer.gradient_checkpointing for layer in model.model.layers)
            or model.config._attn_implementation != "eager" or model.config._experts_implementation != "grouped_mm"):
        raise ValueError("Unexpected checkpointing, attention or MoE execution mode.")
    if model.config.n_layers_per_attn_res_block != 6:
        raise ValueError("Unexpected Inkling residual block boundaries.")
    preserve_transfer_edges(model.model)
    proof = {"state_sha256": STATE_SHA256, "settings": settings, "checked": len(index["state_dict"]),
             "expanded": len(PACKED), "device_bytes": torch.cuda.memory_allocated(), "seconds": monotonic() - start}
    event("inkling_storage_verified", **proof)
    return InklingBackend(model, tokenizer), proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the reference Inkling text weight cache on CPU.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    prepare_cache(args.snapshot, args.cache)
