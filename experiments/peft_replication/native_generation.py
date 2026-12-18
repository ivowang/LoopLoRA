"""Direct Ouro generate with the built-in, growable Transformers cache.

The two original TRACE batchers and the two adapter merges remain independent.
Keep the padded inputs and completion IDs observable so a CPU auditor can rebuild
each batch and verify the text, the stop reason and the recurrent KV layout.
"""
from functools import lru_cache
from importlib.util import find_spec
from inspect import getfile
from pathlib import Path

import torch

from experiments.ouro_crg_full_sft.common import digest, read, sha, snapshot
from experiments.ouro_crg_full_sft.decode import truncate
from experiments.ouro_crg_full_sft.extension.trace_runtime import EVAL_BATCH, EVAL_CAPACITY, groups
from looplora.run import EVAL_TOKENS
from looplora.training import prompt_ids
from .ouro_native import ARCHIVE, TAG
from .protocol import HERE, check, inputs, settings

CACHE = "dynamic_full"
DEPTH, LAYERS = 4, 24
SLOTS = DEPTH * LAYERS
EOS, VOCAB = 0, 49152


def identity(training):
    lib = Path(find_spec("transformers").origin).parent
    hf = ("generation/configuration_utils.py", "generation/utils.py", "cache_utils.py",
          "masking_utils.py", "integrations/sdpa_attention.py")
    files = ("native_generation.py", "native_decode.py", "decode.py")
    return dict(tag=TAG, training=training, cache_implementation=CACHE, use_cache=True,
                cache="transformers.DynamicCache", depth=DEPTH, cache_layers=SLOTS,
                eos=EOS, pad=EOS, vocab=VOCAB, do_sample=False, batch_rows=EVAL_BATCH,
                capacity=EVAL_CAPACITY, caps={t:EVAL_TOKENS[t] for t in settings(TAG)[2]},
                sources={name:sha(HERE/name) for name in files},
                transformers_sources={name:sha(lib/name) for name in hf},
                model=sha(snapshot()/"modeling_ouro.py"))


def binding(training, archived):
    record = identity(training)
    if archived:
        check(record == read(HERE/"preflight"/ARCHIVE/"generation.json"),
              "Different native generation recipe or source")
    return record


def validate_model(backend):
    from looplora.backends import OuroBackend
    model, tok = backend.model, backend.tokenizer
    source = snapshot()/"modeling_ouro.py"
    check(type(backend) is OuroBackend and type(model).__name__ == "OuroForCausalLM" and
          sha(Path(getfile(type(model)))) == sha(source) and
          model.config._attn_implementation == "sdpa" and not model.training and
          not model.is_gradient_checkpointing and
          model.config.total_ut_steps == model.model.total_ut_steps == DEPTH and
          model.config.num_hidden_layers == len(model.model.layers) == LAYERS and
          model.generation_config.eos_token_id == tok.eos_token_id == tok.pad_token_id == EOS and
          model.config.vocab_size == len(tok) == VOCAB, "Unexpected native evaluation model")


@torch.inference_mode()
def generate(backend, ids, mask, cap, *, scores=False):
    """Use only GenerationMixin options. No external cache or attention replacement."""
    from transformers.cache_utils import DynamicCache, DynamicLayer
    width = ids.shape[1]
    check(ids.ndim == 2 and ids.shape == mask.shape and width > 0 and 0 < cap <= 2048-width,
          "Invalid generation shape")
    with backend.depth_config(DEPTH):
        result = backend.model.generate(
            ids, attention_mask=mask, exit_at_step=DEPTH-1, pad_token_id=EOS, do_sample=False,
            max_new_tokens=cap, use_cache=True, cache_implementation=CACHE,
            return_dict_in_generate=True, output_scores=scores)
    backend.verify_generation_calls(DEPTH)
    steps = result.sequences.shape[1] - width
    check(0 < steps <= cap and len(backend.calls) == DEPTH*steps and
          torch.equal(result.sequences[:, :width], ids), "Unexpected prompt or loop count")
    cache = result.past_key_values
    check(type(cache) is DynamicCache and len(cache.layers) == SLOTS and
          all(type(layer) is DynamicLayer and layer.get_seq_length() == width+steps-1
              for layer in cache.layers), "Invalid recurrent KV cache")
    return result


def padded(prompts, block):
    width = max(len(prompts[i]) for i in block)
    ids, masks = [], []
    for i in block:
        n = len(prompts[i])
        ids.append([EOS]*(width-n) + prompts[i])
        masks.append([0]*(width-n) + [1]*n)
    return ids, masks


class Recorder:
    """Expose the existing batcher interface and collect each official call."""
    def __init__(self, backend):
        self.backend = backend
        self.model, self.tokenizer = backend.model, backend.tokenizer
        self.cache_bytes_per_token = backend.cache_bytes_per_token
        self.blocks = []

    def generate(self, ids, mask, depth, cap):
        check(depth == DEPTH, "Incorrect generation depth")
        result = generate(self.backend, ids, mask, cap)
        tokens = result.sequences[:,ids.shape[1]:]
        self.blocks.append((digest([ids.tolist(),mask.tolist()]), cap, tokens.tolist()))
        return tokens


def item(tok, row, token_ids, cap):
    check(0 < len(token_ids) <= cap and all(type(x) is int and 0 <= x < VOCAB for x in token_ids),
          "Invalid native token IDs")
    seq, reason = truncate(token_ids, EOS)
    check(seq == token_ids and (reason == "stop" or len(seq) == cap), "Invalid native termination")
    text = tok.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(id=row["id"], prediction=text, generated_tokens=len(seq), finish_reason=reason,
                token_ids=seq)


def layout(signature, width, block, steps):
    return dict(input_sha256=signature, width=width, count=len(block), steps=steps,
                depth=DEPTH, cache_layers=SLOTS, kv_length=width+steps-1)


def collect(recorder, task, rows, results, sizes, replay):
    tok = recorder.tokenizer
    cap = EVAL_TOKENS[task]
    prompts = [prompt_ids(tok, row["prompt"], 2048-cap) for row in rows]
    items, receipts, batches = [None]*len(rows), [], []
    for block, recorded in zip(groups(prompts, cap, EVAL_CAPACITY), recorder.blocks, strict=True):
        signature, maximum, sequences = recorded
        ids, mask = padded(prompts, block)
        width, steps = len(ids[0]), len(sequences[0])
        check(signature == digest([ids, mask]) and maximum == cap, "Unexpected generation inputs")
        for i, seq in zip(block, sequences, strict=True):
            clipped, _ = truncate(seq, EOS)
            check(len(seq) == steps and all(x == EOS for x in seq[len(clipped):]), "Post-EOS token")
            row = item(tok, rows[i], clipped, cap)
            expected = ("id","prediction") if replay else ("id","prediction","generated_tokens","finish_reason")
            check(results[i] == {k:row[k] for k in expected}, "Independent text decoder disagreement")
            items[i] = row
        check(steps == max(items[i]["generated_tokens"] for i in block), "Wrong decode length")
        batches.append([width, len(block)])
        receipts.append(layout(signature, width, block, steps))
    check(len(results) == len(items) and all(items) and
          (sizes == [] if replay else [list(s) for s in sizes] == batches), "Generation batch drift")
    return items, batches, receipts


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot(), trust_remote_code=True, local_files_only=True)
    check(tok.eos_token_id == EOS and len(tok) == VOCAB, "Incorrect auditing tokenizer")
    return tok


@lru_cache(maxsize=8)
def audit_inputs(task):
    rows = inputs(TAG,"dev")[settings(TAG)[2].index(task)]
    cap = EVAL_TOKENS[task]
    tok = tokenizer()
    prompts = [prompt_ids(tok, row["prompt"], 2048-cap) for row in rows]
    return rows, prompts


def verify_blocks(info, predictions, recipe):
    task = info["source"]["task"]
    cap = EVAL_TOKENS[task]
    rows, prompts = audit_inputs(task)
    tok = tokenizer()
    check(info["recipe"] == recipe and info["rows_sha256"] == digest(predictions)
          and len(predictions) == len(rows), "Wrong native generation receipt")
    for row, pred in zip(rows, predictions, strict=True):
        check(pred == item(tok, row, pred["token_ids"], cap), "Wrong native tokens or prediction")
    batches, receipts = [], []
    for indices in groups(prompts, cap, EVAL_CAPACITY):
        ids, masks = padded(prompts, indices)
        steps = max(len(predictions[i]["token_ids"]) for i in indices)
        width = len(ids[0])
        batches.append([width, len(indices)])
        receipts.append(layout(digest([ids, masks]), width, indices, steps))
    check(info["batches"] == batches and info["cache_batches"] == receipts,
          "Changed native input, batching or cache length")
