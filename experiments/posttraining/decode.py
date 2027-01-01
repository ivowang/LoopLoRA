"""Synchronous, single-GPU Ouro sampler. No weights or KV shared across steps."""

from functools import partial
from hashlib import sha256
import os
import math

import torch


def prompt_ids(tokenizer, content):
    if not content.strip() or any(s in content for s in tokenizer.all_special_tokens):
        raise ValueError("Invalid user turn")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True
    )


def seed_for(split, uid, j):
    return int.from_bytes(sha256(f"101/{split}/{uid}/{j}".encode()).digest()[:8], "big") >> 1


def materialize(out, need_lp):
    ids = list(out.token_ids)
    if not ids or out.finish_reason not in ("length", "stop"):
        raise ValueError("Invalid generation")
    data = {"ids": ids, "end": out.finish_reason}
    if need_lp:
        old = [float(d[t].logprob) for t, d in zip(ids, out.logprobs, strict=True)]
        if not all(math.isfinite(x) for x in old):
            raise FloatingPointError("Invalid behavior probability")
        data["old"] = old
    return data


@torch.inference_mode()
def install(model, weights):
    checks = []
    for layer, src in zip(model.model.layers, weights, strict=True):
        dst = layer.self_attn.qkv_proj.weight
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError("Incorrect target weights")
        dst.copy_(src)
        checks.append(torch.all(dst == src))
    return torch.stack(checks).all().item()


class Decoder:
    def __init__(self, depth=4, memory=0.56, parallel=32, window=2048):
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise ValueError("Run in process for weight synchronization")
        from vllm import LLM

        if not 1 <= depth <= 4:
            raise ValueError(depth)
        path = os.environ["BASE_MODEL"]
        self.llm = LLM(
            model=path,
            tokenizer=path,
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=window,
            seed=101,
            gpu_memory_utilization=memory,
            max_num_seqs=parallel,
            max_num_batched_tokens=2048,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            generation_config="vllm",
            disable_log_stats=True,
            hf_overrides={"total_ut_steps": depth},
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, *range(16, parallel + 1, 8)]},
        )
        self.window = window
        self.tok = self.llm.get_tokenizer()
        if self.tok.eos_token_id != 0 or self.tok.convert_tokens_to_ids("<|im_end|>") != 2:
            raise ValueError("Incompatible tokenizer")

    def update(self, policy):
        result = self.llm.apply_model(partial(install, weights=policy.effective))
        if result != [True]:
            raise RuntimeError(f"Weight synchronization failed {result}")

    def generate(self, prompts, split, group=1, limit=1024, temp=1.0, logps=False):
        """Rows are (id, input token ids). Grouped in input order; one seed per draw."""
        from vllm import SamplingParams

        inputs, params = [], []
        for uid, ids in prompts:
            if len(ids) + limit > self.window or not ids:
                raise ValueError(f"Input {uid} longer than the context")
            for j in range(group):
                inputs.append({"prompt_token_ids": ids})
                params.append(
                    SamplingParams(
                        temperature=temp,
                        top_p=1.0,
                        top_k=-1,
                        seed=seed_for(split, uid, j),
                        max_tokens=limit,
                        logprobs=0 if logps else None,
                        detokenize=False,
                        stop_token_ids=[2],
                    )
                )
        outs = self.llm.generate(inputs, params, use_tqdm=False)
        results = []
        for x, row in zip(inputs, outs, strict=True):
            if row.prompt_token_ids != x["prompt_token_ids"] or len(row.outputs) != 1:
                raise ValueError("Requested order or group size not preserved")
            results.append(materialize(row.outputs[0], logps))
        return results

    def choose(self, rows):
        """Argmax over the original next-token logits restricted to valid options."""
        from vllm import SamplingParams

        inputs = [{"prompt_token_ids": r["p"]} for r in rows]
        params = [
            SamplingParams(temperature=0, max_tokens=1, detokenize=False, allowed_token_ids=r["allow"])
            for r in rows
        ]
        outs = self.llm.generate(inputs, params, use_tqdm=False)
        results = []
        for inp, row, out in zip(inputs, rows, outs, strict=True):
            if out.prompt_token_ids != inp["prompt_token_ids"]:
                raise ValueError("Classification order error")
            reply = materialize(out.outputs[0], False)
            if len(reply["ids"]) != 1 or reply["ids"][0] not in row["allow"]:
                raise ValueError("Did not produce exactly one option")
            reply["end"] = "choice"
            results.append(reply)
        return results


def answer(tok, ids):
    return tok.decode(
        ids[:-1] if ids and ids[-1] in (0, 2) else ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
