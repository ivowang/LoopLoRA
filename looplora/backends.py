from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import os
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MODEL_REVISIONS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c"),
}


@dataclass(frozen=True)
class Target:
    name: str
    parent: nn.Module
    attribute: str
    slices: tuple[tuple[str, int, int], ...] = ()


class Backend:
    supports_padded_generation = True

    def __init__(self, model, tokenizer):
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.step = 1
        self.calls: list[int] = []

    def begin(self, depth: int):
        if depth < 1:
            raise ValueError("Recurrence depth must be at least one.")
        self.calls.clear()

    def project(self, hidden: Tensor) -> Tensor:
        return self.model.lm_head(hidden)

    def hidden_at_depths(self, input_ids, attention_mask, depths):
        return tuple(self.hidden(input_ids, attention_mask, depth) for depth in depths)

    def verify_calls(self, depth: int):
        if self.calls != list(range(1, depth + 1)):
            raise RuntimeError(f"Expected {depth} recurrent calls, got {self.calls}.")

    def cache_bytes_per_token(self, depth: int) -> int:
        return 0

    def calibration_context(self):
        return nullcontext()


class OuroBackend(Backend):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        for i, block in enumerate(self.model.model.layers):
            block.register_forward_pre_hook(self._loop_hook(i == 0), with_kwargs=True)

    def _loop_hook(self, first):
        def before_loop(_module, _args, kwargs):
            self.step = kwargs["current_ut"] + 1
            if first:
                self.calls.append(self.step)
        return before_loop

    @contextmanager
    def depth_config(self, depth: int):
        self.begin(depth)
        inner = self.model.model
        saved = inner.total_ut_steps, self.model.config.total_ut_steps
        inner.total_ut_steps = self.model.config.total_ut_steps = depth
        try:
            yield
        finally:
            inner.total_ut_steps, self.model.config.total_ut_steps = saved

    def targets(self):
        for i, layer in enumerate(self.model.model.layers):
            for attribute in ("q_proj", "v_proj"):
                yield Target(f"core.{i}.{attribute}", layer.self_attn, attribute)

    def cache_bytes_per_token(self, depth: int) -> int:
        cfg = self.model.config
        width = cfg.num_key_value_heads * (cfg.head_dim or cfg.hidden_size // cfg.num_attention_heads)
        return 2 * width * cfg.num_hidden_layers * depth * next(self.model.parameters()).element_size()

    @contextmanager
    def calibration_context(self):
        # HF's individual decoder layers only checkpoint in training mode.
        # Leave their children in evaluation mode while collecting model scores.
        blocks = [layer for layer in self.model.model.layers if layer.gradient_checkpointing]
        states = [layer.training for layer in blocks]
        try:
            for layer in blocks:
                layer.training = True
            yield
        finally:
            for layer, state in zip(blocks, states, strict=True):
                layer.training = state

    def hidden(self, input_ids, attention_mask, depth: int):
        return self.hidden_at_depths(input_ids, attention_mask, (depth,))[0]

    def hidden_at_depths(self, input_ids, attention_mask, depths):
        depth = max(depths)
        if min(depths) < 1:
            raise ValueError("Readout depths must be positive.")
        with self.depth_config(depth):
            _, states, _ = self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            self.verify_calls(depth)
            if len(states) != depth:
                raise RuntimeError("Ouro did not return each loop's normalized state.")
            return tuple(states[d - 1] for d in depths)

    def gate_probabilities(self, input_ids, attention_mask, depth: int):
        with self.depth_config(depth):
            _, _, gates = self.model.model(input_ids=input_ids, attention_mask=attention_mask,
                                           use_cache=False)
            hazards = torch.stack([gate.squeeze(-1).float().sigmoid() for gate in gates], dim=-1)
            previous = F.pad((1 - hazards[..., :-1]).cumprod(dim=-1), (1, 0), value=1)
            return torch.cat((hazards[..., :-1] * previous[..., :-1], previous[..., -1:]), dim=-1)

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask, depth: int, max_new_tokens: int, *, use_cache=True):
        from looplora.fast_cache import AppendOnlyCache

        # The active-prefix cache exposes the actual mask sizes and grows across
        # recurrent layer indices, without copying the existing prefix on append.
        cache = {"past_key_values": AppendOnlyCache(input_ids.shape[-1] + max_new_tokens)} if use_cache else {}
        with self.depth_config(depth):
            sequence = self.model.generate(input_ids, attention_mask=attention_mask, exit_at_step=depth - 1,
                                           pad_token_id=self.tokenizer.pad_token_id,
                                           do_sample=False, max_new_tokens=max_new_tokens, use_cache=use_cache,
                                           **cache)
        self.verify_generation_calls(depth)
        return sequence[:, input_ids.shape[1]:]

    def verify_generation_calls(self, depth: int):
        if not self.calls or len(self.calls) % depth or any(
            step != index % depth + 1 for index, step in enumerate(self.calls)
        ):
            raise RuntimeError(f"Generation did not unroll in groups of {depth} steps.")


class HuginnBackend(Backend):
    supports_padded_generation = False

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        original = model.core_block_forward
        original_init = model.initialize_state
        self._state_rngs = None

        def recurrent(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step):
            self.step = int(current_step) + 1
            self.calls.append(self.step)
            return original(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step)

        model.core_block_forward = recurrent

        def initialize_state(input_embeds, scale=1.0):
            if self._state_rngs is None:
                return original_init(input_embeds, scale=scale)
            std = model.config.init_values["std"] * scale
            states = torch.zeros_like(input_embeds)
            if std > 0:
                for state, generator in zip(states, self._state_rngs, strict=True):
                    nn.init.trunc_normal_(state, std=std, a=-3 * std, b=3 * std, generator=generator)
                states.mul_(model.emb_scale)
            return states

        model.initialize_state = initialize_state

    def targets(self):
        for i, layer in enumerate(self.model.transformer.core_block):
            q, k, v = layer.attn.chunks
            yield Target(f"core.{i}.Wqkv", layer.attn, "Wqkv", (("q", 0, q), ("v", q + k, q + k + v)))

    def cache_bytes_per_token(self, depth: int) -> int:
        transformer = self.model.transformer
        _, k, v = transformer.core_block[0].attn.chunks
        layers = len(transformer.prelude) + depth * len(transformer.core_block) + len(transformer.coda)
        return (k + v) * layers * next(self.model.parameters()).element_size()

    def hidden(self, input_ids, attention_mask, depth: int):
        self.begin(depth)
        model = self.model
        transformer = model.transformer
        freqs = model.freqs_cis[:, :input_ids.shape[1]]
        embeds = transformer.wte(input_ids) * model.emb_scale
        # The pinned implementation uses causal attention with no padding mask.
        # Training batches are right-padded and padded targets are ignored.
        for i, block in enumerate(transformer.prelude):
            embeds = block(embeds, freqs, torch.tensor(i), None, None)
        state, *_ = model.iterate_forward(embeds, None, freqs, torch.tensor(len(transformer.prelude) - 1),
                                         None, None, (0, depth))
        for i, block in enumerate(transformer.coda, start=1):
            state = block(state, freqs, torch.tensor(-i), None, None)
        self.verify_calls(depth)
        return transformer.ln_f(state)

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask, depth: int, max_new_tokens: int, *, use_cache=True,
                 sample_seeds=None):
        if not bool(attention_mask.all()):
            raise ValueError("Huginn generation needs unpadded prompts.")
        self.begin(depth)
        if sample_seeds is not None:
            self._state_rngs = [torch.Generator(device=input_ids.device).manual_seed(s) for s in sample_seeds]
        try:
            sequence = self.model.generate(input_ids, attention_mask=attention_mask, num_steps=depth,
                                           pad_token_id=self.tokenizer.pad_token_id,
                                           do_sample=False, max_new_tokens=max_new_tokens, use_cache=use_cache)
        finally:
            self._state_rngs = None
        if not self.calls or len(self.calls) % depth or any(
            step != index % depth + 1 for index, step in enumerate(self.calls)
        ):
            raise RuntimeError(f"Generation did not unroll in groups of {depth} steps.")
        return sequence[:, input_ids.shape[1]:]


class ByteTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 259

    def encode(self, text, add_special_tokens=False):
        ids = [byte + 3 for byte in text.encode("utf-8")]
        return [1] + ids if add_special_tokens else ids

    def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return bytes(int(i) - 3 for i in tokens if 3 <= i < 259).decode("utf-8", errors="replace")


class ToyLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                 nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x, mask):
        z = self.norm(x)
        q, k, v = (linear(z)[:, None] for linear in (self.q_proj, self.k_proj, self.v_proj))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).squeeze(1))
        return x + self.mlp(x)


class ToyLM(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.embed = nn.Embedding(ByteTokenizer.vocab_size, width)
        self.pos = nn.Embedding(4096, width)
        self.core = nn.ModuleList(ToyLayer(width) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, ByteTokenizer.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight


class ToyBackend(Backend):
    def targets(self):
        for i, block in enumerate(self.model.core):
            for name in ("q_proj", "v_proj"):
                yield Target(f"core.{i}.{name}", block, name)

    def hidden(self, input_ids, attention_mask, depth: int):
        return self.hidden_at_depths(input_ids, attention_mask, (depth,))[0]

    def hidden_at_depths(self, input_ids, attention_mask, depths):
        depth = max(depths)
        if min(depths) < 1:
            raise ValueError("Readout depths must be positive.")
        self.begin(depth)
        size = input_ids.shape[1]
        indices = torch.arange(size, device=input_ids.device)
        pos = (attention_mask.cumsum(-1) - 1).clamp_min(0)
        x = embeds = self.model.embed(input_ids) + self.model.pos(pos)
        mask = (indices[:, None] >= indices)[None, None] & attention_mask[:, None, None, :].bool()
        states = {}
        for step in range(1, depth + 1):
            self.step = step
            self.calls.append(step)
            x = 0.8 * x + 0.2 * embeds
            for block in self.model.core:
                x = block(x, mask)
            if step in depths:
                states[step] = self.model.norm(x)
        return tuple(states[d] for d in depths)

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask, depth: int, max_new_tokens: int, *, use_cache=True):
        length = input_ids.shape[1]
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = self.project(self.hidden(input_ids, attention_mask, depth)[:, -1])
            token = logits.argmax(-1).masked_fill(done, self.tokenizer.pad_token_id)
            input_ids = torch.cat((input_ids, token[:, None]), dim=-1)
            attention_mask = F.pad(attention_mask, (0, 1), value=1)
            done |= token == self.tokenizer.eos_token_id
            if bool(done.all()):
                break
        return input_ids[:, length:]


def load_backend(model: str, device, dtype=torch.bfloat16, cache_dir=None, *, checkpointing=False,
                 toy_checkpoint=None) -> Backend:
    if model == "toy":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(187)
            network = ToyLM()
        if toy_checkpoint:
            network.load_state_dict(torch.load(toy_checkpoint, map_location="cpu", weights_only=True))
        return ToyBackend(network.to(device=device, dtype=dtype), ByteTokenizer())

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model not in MODEL_REVISIONS:
        raise ValueError(f"Unsupported recurrent backend: {model}.")
    repo, revision = MODEL_REVISIONS[model]
    local_path = os.environ.get(f"LOOPLORA_{model.upper()}_SNAPSHOT")
    if local_path:
        if not Path(local_path, "config.json").is_file():
            raise FileNotFoundError(f"Missing model config in {local_path}.")
        repo, revision = local_path, None
    kwargs = dict(revision=revision, cache_dir=cache_dir, trust_remote_code=True,
                  local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(repo, **kwargs)
    model_options = {"attn_implementation": "sdpa"} if model == "ouro" else {}
    network = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, **model_options, **kwargs)
    network = network.to(device)
    if checkpointing:
        network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if model == "ouro":
        return OuroBackend(network, tokenizer)
    return HuginnBackend(network, tokenizer)
