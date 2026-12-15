"""Run the repository's native Ouro greedy decoder, retaining completion metadata."""

import torch

from looplora.run import EVAL_TOKENS
from looplora.training import prompt_ids
from .common import CONTEXT

EVAL_BATCH = 50


def truncate(tokens, eos):
    """Count the first EOS, and exclude left-over pads of other sequences' steps."""
    try:
        end = tokens.index(eos) + 1
    except ValueError:
        return tokens, "length"
    return tokens[:end], "stop"


@torch.inference_mode()
def predict(backend, task, records, depth):
    tok = backend.tokenizer
    limit = EVAL_TOKENS[task]
    if (backend.model.training or backend.model.model.total_ut_steps != depth
            or backend.model.config.total_ut_steps != depth
            or backend.model.generation_config.eos_token_id != tok.eos_token_id):
        raise ValueError("Wrong inference mode, depth or EOS")
    prompts = [prompt_ids(tok, row["prompt"], CONTEXT-limit) for row in records]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    predictions = [None]*len(order)
    for start in range(0, len(order), EVAL_BATCH):
        indices = order[start:start+EVAL_BATCH]
        width = max(len(prompts[i]) for i in indices)
        pads = [width-len(prompts[i]) for i in indices]
        ids = [[tok.pad_token_id]*n + prompts[i] for i, n in zip(indices, pads, strict=True)]
        masks = [[0]*n + [1]*(width-n) for n in pads]
        generated = backend.generate(torch.tensor(ids, device="cuda"),
                                     torch.tensor(masks, device="cuda"), depth, limit)
        for i, seq in zip(indices, generated.tolist(), strict=True):
            tokens, reason = truncate(seq, tok.eos_token_id)
            if reason == "length" and len(tokens) != limit:
                raise ValueError("Short generation without EOS")
            text = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            predictions[i] = (text, reason, len(tokens))
    return predictions
