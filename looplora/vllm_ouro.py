"""Loop-dependent Q/V corrections for the native vLLM 0.18 Ouro model."""

from torch import nn
from torch.nn import functional as F
from vllm.model_executor.models.ouro import OuroForCausalLM


class LoopAttention(nn.Module):
    def __init__(self, native, depth, rank):
        super().__init__()
        self.qkv_proj = native.qkv_proj
        self.rotary_emb = native.rotary_emb
        self.attn = native.attn
        self.o_proj = native.o_proj
        self.q_size = native.q_size
        self.kv_size = native.kv_size
        weight = self.qkv_proj.weight
        self.register_buffer("q_down", weight.new_zeros(depth, rank, weight.shape[1]), persistent=False)
        self.register_buffer("q_up", weight.new_zeros(depth, self.q_size, rank), persistent=False)
        self.register_buffer("v_down", weight.new_zeros(depth, rank, weight.shape[1]), persistent=False)
        self.register_buffer("v_up", weight.new_zeros(depth, self.kv_size, rank), persistent=False)

    def forward(self, positions, hidden_states, current_ut):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q + F.linear(F.linear(hidden_states, self.q_down[current_ut]), self.q_up[current_ut])
        v = v + F.linear(F.linear(hidden_states, self.v_down[current_ut]), self.v_up[current_ut])
        q, k = self.rotary_emb(positions, q, k)
        out, _ = self.o_proj(self.attn[current_ut](q, k, v))
        return out


class LoopLoRAOuroForCausalLM(OuroForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1 or self.quant_config:
            raise ValueError("LoopLoRA evaluation uses a single GPU with unquantized native Ouro weights.")
        rank = self.config.looplora_correction_rank
        for layer in self.model.layers:
            layer.self_attn = LoopAttention(layer.self_attn, self.model.total_ut_steps, rank)
