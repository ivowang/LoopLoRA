"""Use the historical tokenizer and row order, with one causal shift per target."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from experiments.ouro_crg_full_sft import common
from experiments.peft_replication.protocol import check, rows
from looplora.run import EVAL_TOKENS
from looplora.training import Encoded, encode_pair, pack_examples, prompt_ids
from . import CHOICE, MATRICES, ROWS, TASKS


def dev(source, task):
    """Load only the requested dev split. All its rows survived the historical filter."""
    check(task in TASKS, "Unregistered task")
    check(common.sha(common.ARCHIVE) == common.MANIFEST_SHA, "Changed CRG manifest")
    info = [r for r in rows("splits") if r["benchmark"] == "crg"][TASKS[task][0] - 1]
    data = common.rows(source / "audit/inputs", task, "dev")
    ids = common.digest([r["id"] for r in data])
    check(info["task"] == task and len(data) == ROWS and ids == info["dev_ids_sha256"],
          "Changed dev task, count or ID order")
    return data, ids


@dataclass
class Example:
    encoded: Encoded
    digits: list[bool] | None = None
    other: int | None = None


def prepare(tok, task, record):
    check(task in TASKS, "Unregistered task")
    check(tok.bos_token_id == tok.eos_token_id == 0, "Wrong Ouro special tokens")
    cap = EVAL_TOKENS[task]
    source = prompt_ids(tok, record["prompt"], common.CONTEXT - cap)
    raw = [0] + tok.encode(record["prompt"], add_special_tokens=False)
    check(raw == source and len(raw) >= 2 and 0 not in raw[1:], "Changed or truncated prefix")
    encoded = encode_pair(tok, record, common.CONTEXT)
    text = record["target"]
    body = tok.encode(text, add_special_tokens=False)
    check(encoded is not None and body and 0 not in body and len(body) + 1 <= cap
          and tok.decode(body, clean_up_tokenization_spaces=False) == text
          and encoded.target_ids == body + [0] and encoded.ids == source + body + [0],
          "Changed target or prompt/target boundary")
    out = Example(encoded)
    if task in MATRICES:
        units = [tok.decode([i], clean_up_tokenization_spaces=False) for i in body]
        check(units == list(text) and set(text) <= set("0123456789 \n"), "Ambiguous matrix token")
        out.digits = [u.isdigit() for u in units]
        check(any(out.digits) and not all(out.digits), "Missing matrix digits or separators")
    elif task == CHOICE:
        options = [tok.encode(str(value), add_special_tokens=False) for value in (True, False)]
        check(all(len(x) == 1 for x in options) and options[0] != options[1] and body in options,
              "Invalid single-token choice")
        out.other = options[1 - options.index(body)][0]
    return out


@dataclass
class Batch:
    ids: torch.Tensor
    attention: torch.Tensor
    row: torch.Tensor
    pos: torch.Tensor
    gold: torch.Tensor
    grid: torch.Tensor
    masks: dict
    counts: dict
    other: torch.Tensor | None


def batch(items, device):
    """Build indices on CPU. Ouro supplies arange(width) positions for right padding."""
    pack = pack_examples([x.encoded for x in items], 0, "cpu")
    row, pos = torch.where(pack.labels[:, 1:] != -100)
    gold = pack.labels[row, pos + 1]
    lengths = torch.tensor([len(x.encoded.target_ids) for x in items])
    # A compact [batch, max_target] index into the flattened row-major gold logits.
    col = torch.arange(int(lengths.max()))[None, :]
    start = lengths.cumsum(0) - lengths
    grid = (start[:, None] + col).clamp_max(len(gold) - 1)
    masks = dict(answer=col < lengths[:, None] - 1, target=col < lengths[:, None],
                 eos=col == lengths[:, None] - 1)
    check(torch.equal(gold, pack.ids[row, pos + 1]) and torch.all(gold[grid[masks["eos"]]] == 0),
          "Invalid causal shift or EOS")
    if items[0].digits is not None:
        digit = torch.tensor([x.digits + [False] * (grid.shape[1] - len(x.digits)) for x in items])
        masks.update(digit=digit, syntax=masks["answer"] & ~digit)
    other = None if items[0].other is None else torch.tensor([x.other for x in items], device=device)
    counts = {"n_" + k: m.sum(1).numpy() for k, m in masks.items() if k not in ("target", "eos")}
    return Batch(*(x.to(device) for x in (pack.ids, pack.attention, row, pos, gold, grid)),
                 {k: m.to(device) for k, m in masks.items()}, counts, other)


def score(b, logits):
    check(logits.ndim == 2 and len(logits) == len(b.gold), "Unexpected number of target logits")
    lp = -F.cross_entropy(logits.float(), b.gold, reduction="none").double()
    grid = lp[b.grid]
    output = {k + "_logp": grid.masked_fill(~mask, 0.).sum(1) / mask.sum(1)
              for k, mask in b.masks.items()}
    if b.other is not None:
        first = b.grid[:, 0]
        margin = logits[first, b.gold[first]].float() - logits[first, b.other].float()
        output.update(margin=margin, choice_correct=margin > 0, choice_tie=margin == 0)
    return output
