"""Differentiable text readouts for the pinned Inkling 2 Mini Base checkpoint."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import file_digest

import torch

from looplora.backends import Backend, Target, checkpointed_calibration


INKLING_WEIGHT_FILE = "model-00001-of-00001.safetensors"
INKLING_WEIGHT_BYTES = 19_526_019_168
INKLING_WEIGHT_SHA256 = "7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0"
INKLING_DEPTH = 3
INKLING_CORE = (6, 18)


@lru_cache(maxsize=4)
def _verified_weight_digest(path, size, modified, changed, inode):
    if size != INKLING_WEIGHT_BYTES:
        raise ValueError(f"Unexpected size of the pinned Inkling checkpoint {path}.")
    with path.open("rb") as weights:
        digest = file_digest(weights, "sha256").hexdigest()
    if digest != INKLING_WEIGHT_SHA256:
        raise ValueError(f"SHA-256 mismatch for the pinned Inkling checkpoint {path}.")
    return digest


def verified_weight_digest(snapshot):
    path = snapshot / INKLING_WEIGHT_FILE
    stat = path.stat()
    return _verified_weight_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def training_placement(layers, core_start, core_end, primary, secondary):
    placement = {
        f"model.layers.{index}": primary if core_start <= index < core_end else secondary
        for index in range(layers)
    }
    for name in ("model.embed_tokens", "model.message_input", "model.final_input", "model.norm", "lm_head"):
        placement[name] = primary
    return placement


class InklingBackend(Backend):
    # The official router, attention summaries and message gates use explicit FP32 operations.
    preserve_model_precision = True

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.core_start = model.config.loop_layer_index_start
        self.core_end = model.config.loop_layer_index_end
        self.native_depth = model.config.loop_num_passes
        self.readout_device = model.lm_head.weight.device
        self.model.model.layers[self.core_start].register_forward_pre_hook(self._record_pass, with_kwargs=True)

    def _record_pass(self, _layer, _args, kwargs):
        offset = kwargs.get("cache_offset", 0)
        if offset:
            index = offset - (len(self.model.model.layers) - self.core_start)
            width = self.core_end - self.core_start
            if index < 0 or index % width:
                raise RuntimeError(f"Unexpected recurrent cache offset {offset}.")
            self.step = 2 + index // width
        else:
            self.step = 1
        self.calls.append(self.step)

    @contextmanager
    def depth_config(self, depth):
        if not 1 <= depth <= self.native_depth:
            raise ValueError("Inkling readouts must be within the released loop count.")
        self.begin(depth)
        config = self.model.model.config
        saved = config.loop_num_passes
        config.loop_num_passes = depth
        try:
            yield
        finally:
            config.loop_num_passes = saved

    def targets(self):
        for index in range(self.core_start, self.core_end):
            attention = self.model.model.layers[index].self_attn
            for name in ("q_proj", "v_proj"):
                yield Target(f"core.{index}.{name}", getattr(attention, name), "linear")

    def calibration_context(self):
        return checkpointed_calibration(self.model.model.layers)

    def postprocess_logits(self, logits):
        return self.model.logit_softcap(logits.float())

    def _readout(self, attention_mask, depth, **inputs):
        with self.depth_config(depth):
            output = self.model.model(attention_mask=attention_mask, use_cache=False, **inputs)
            self.verify_calls(depth)
        return output.last_hidden_state.to(self.readout_device)

    def hidden(self, input_ids, attention_mask, depth):
        return self._readout(attention_mask, depth, input_ids=input_ids)

    def hidden_from_embeds(self, embeddings, attention_mask, depths):
        return tuple(self._readout(attention_mask, depth, inputs_embeds=embeddings) for depth in depths)

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask, depth, max_new_tokens, *, use_cache=True):
        with self.depth_config(depth):
            sequences = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                            do_sample=False, use_cache=use_cache, max_new_tokens=max_new_tokens,
                                            pad_token_id=self.tokenizer.pad_token_id)
        if not self.calls or self.calls != list(range(1, depth + 1)) * (len(self.calls) // depth):
            raise RuntimeError(f"Inkling generation did not unroll at depth {depth}.")
        return sequences[:, input_ids.shape[1]:]


def load_inkling(snapshot, device, dtype, *, checkpointing):
    from accelerate import dispatch_model
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.device_count() != 2 or device.index not in (0, None):
        raise ValueError("Inkling BF16 training requires a worker with two visible CUDA devices and primary cuda:0.")
    if dtype != torch.bfloat16:
        raise ValueError("Use the pinned BF16 Inkling training recipe.")
    verified_weight_digest(snapshot)
    kwargs = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), **kwargs)
    config = AutoConfig.from_pretrained(str(snapshot), **kwargs).get_text_config()
    core = (config.loop_layer_index_start, config.loop_layer_index_end)
    if core != INKLING_CORE or config.loop_num_passes != INKLING_DEPTH or config.num_hidden_layers != 24:
        raise ValueError("Expected the native three-pass Inkling 2 Mini Base architecture.")
    if getattr(config, "quantization_config", None) is not None:
        del config.quantization_config
    model, info = Inkling2LoopForCausalLM.from_pretrained(
        str(snapshot), config=config, dtype=dtype, attn_implementation="eager",
        experts_implementation="grouped_mm", use_kernels=False, output_loading_info=True, **kwargs,
    )
    unexpected = sorted(key for key in info.get("unexpected_keys", ()) if not key.startswith("model.visual."))
    if info.get("missing_keys") or info.get("mismatched_keys") or unexpected:
        raise ValueError(f"Inkling text weight conversion is incomplete: {info!r}")
    placement = training_placement(config.num_hidden_layers, *core, 0, 1)
    dispatch_model(model, device_map=placement, main_device=0)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return InklingBackend(model, tokenizer)
