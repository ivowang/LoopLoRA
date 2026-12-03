from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from looplora.adapters import AdaptedLinear, Basis, uniform_gram


@dataclass(frozen=True)
class Method:
    basis: str
    regularizer: str = "none"
    train_old: bool = True
    learn_amplitude: bool = True
    reuse: bool = False
    dropout: bool = False
    equal_step_rank: bool = False


METHODS = {
    "looplora": Method("exponential", "fisher"),
    "uniform": Method("exponential", "uniform"),
    "static_fisher": Method("static", "fisher"),
    "static_uniform": Method("static", "uniform"),
    "static": Method("static"),
    "temporal": Method("exponential"),
    "temporal_frozen": Method("exponential", "fisher", train_old=False),
    "own_fisher": Method("exponential", "own"),
    "latest_fisher": Method("exponential", "latest"),
    "step_fisher": Method("exponential", "step"),
    "bins": Method("bins", "fisher"),
    "three": Method("three", "fisher"),
    "seq": Method("static", learn_amplitude=False, reuse=True),
    "seq_dropout": Method("static", learn_amplitude=False, reuse=True, dropout=True),
    "dict_dropout": Method("static", dropout=True),
    "per_step": Method("independent", train_old=False),
    "per_step_equal": Method("independent", train_old=False, equal_step_rank=True),
    "o_lora": Method("static", "orthogonality", train_old=False, learn_amplitude=False),
    "frozen": Method("static"),
}


@dataclass
class Encoded:
    ids: list[int]
    target_ids: list[int]


@dataclass
class CausalBatch:
    ids: Tensor
    attention: Tensor
    labels: Tensor


def keep_context(tokens: list[int], budget: int) -> list[int]:
    if budget < 1:
        raise ValueError("At least one prompt token is required.")
    if len(tokens) <= budget:
        return tokens
    prefix = min(128, budget // 2)
    return tokens[:prefix] + tokens[-(budget - prefix):]


def prompt_ids(tokenizer, prompt: str, budget: int) -> list[int]:
    prefix = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    tokens = prefix + list(tokenizer.encode(prompt, add_special_tokens=False))
    if not tokens:
        tokens = [tokenizer.eos_token_id]
    return keep_context(tokens, budget)


def encode_pair(tokenizer, record, max_length) -> Encoded | None:
    response = list(tokenizer.encode(record["target"], add_special_tokens=False))
    if tokenizer.eos_token_id is not None:
        response.append(tokenizer.eos_token_id)
    if not response or len(response) >= max_length:
        return None
    source = prompt_ids(tokenizer, record["prompt"], max_length - len(response))
    return Encoded(source + response, response)


def pack_examples(examples: Sequence[Encoded], pad_id: int, device) -> CausalBatch:
    length = max(len(example.ids) for example in examples)
    ids, attention, labels = [], [], []
    for example in examples:
        padding = length - len(example.ids)
        ids.append(example.ids + [pad_id] * padding)
        attention.append([1] * len(example.ids) + [0] * padding)
        labels.append([-100] * (length - len(example.target_ids) - padding) +
                      example.target_ids + [-100] * padding)
    return CausalBatch(*(torch.tensor(data, device=device) for data in (ids, attention, labels)))


def target_logits(backend, batch: CausalBatch, depth: int):
    states = backend.hidden(batch.ids, batch.attention, depth)
    targets = batch.labels[:, 1:]
    valid = targets != -100
    return backend.project(states[:, :-1][valid]), targets[valid]


class AdapterBank:
    def __init__(self, backend, method: Method, train_depth: int, half_life: float,
                 continuation="last", survival=0.5):
        if not 0 < survival <= 1:
            raise ValueError("Dropout survival must be in (0, 1].")
        self.backend, self.method, self.survival = backend, method, survival
        self.basis = Basis(method.basis, train_depth, half_life, continuation)
        self.layers = {}
        self.mask = None
        for target in list(backend.targets()):
            original = getattr(target.parent, target.attribute)
            layer = AdaptedLinear(original, self.basis, self.current_step, target.slices,
                                  self.current_mask if method.dropout else None)
            setattr(target.parent, target.attribute, layer)
            self.layers[target.name] = layer

    def current_step(self):
        return self.backend.step

    def current_mask(self):
        return None if self.mask is None else self.mask[self.backend.step - 1]

    def parts(self):
        return [part for layer in self.layers.values() for part in layer.parts.values()]

    def requires_calibration(self):
        return self.method.regularizer in {"fisher", "uniform", "step", "latest", "own"}

    def start_task(self, rank):
        for part in self.parts():
            part.start_task(rank, train_old=self.method.train_old, reuse=self.method.reuse,
                            learn_amplitude=self.method.learn_amplitude,
                            equal_step_rank=self.method.equal_step_rank)

    def finish_task(self):
        for part in self.parts():
            part.finish_task()

    @torch.no_grad()
    def temporal_ratio(self):
        if self.basis.kind != "exponential":
            return None
        parts = self.parts()
        values = parts[0].history.new_zeros(2)
        for part in parts:
            endpoints = part.coefficients().double()
            center = endpoints[:, 1]
            difference = endpoints[:, 0] - center
            gram = part.direction_gram()
            values += torch.stack((difference @ gram @ difference, center @ gram @ center))
        drift, steady = values.clamp_min(0).tolist()
        return math.sqrt(drift / steady) if steady > 0 else None

    def penalty(self):
        mode = self.method.regularizer
        if mode == "orthogonality":
            rows = []
            for part in self.parts():
                fresh = part.branches[-1].a
                prior = part.branches[:-1]
                if prior:
                    rows.append(sum((fresh @ branch.a.T).square().sum() for branch in prior))
            return sum(rows) if rows else next(self.backend.model.parameters()).new_zeros(())
        anchor = mode if mode in {"own", "latest"} else "history"
        return torch.stack([part.penalty(anchor) for part in self.parts()]).sum()

    def set_folded(self, enabled):
        for layer in self.layers.values():
            layer.set_folded(enabled)

    def export(self):
        return {name: {key: part.export() for key, part in layer.parts.items()}
                for name, layer in self.layers.items()}

    def restore(self, state):
        if self.layers.keys() != state.keys():
            raise ValueError("Checkpoint contains a different target projection manifest.")
        self.set_folded(False)
        for name, layer in self.layers.items():
            if layer.parts.keys() != state[name].keys():
                raise ValueError(f"Checkpoint contains different output slices in {name}.")
            for key, part in layer.parts.items():
                part.restore(state[name][key])


def _autocast(bank, device):
    weight = next(bank.backend.model.parameters())
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                          enabled=weight.dtype == torch.bfloat16)


def batch_groups(examples, effective_batch, rng):
    if effective_batch < 1:
        raise ValueError("Effective batch size must be positive.")
    items = list(examples)
    rng.shuffle(items)
    # Sort within small random windows to reduce padding without letting length set the epoch order.
    window = 16 * effective_batch
    for start in range(0, len(items), window):
        window_items = sorted(items[start:start + window], key=lambda x: len(x.ids))
        groups = [window_items[i:i + effective_batch] for i in range(0, len(window_items), effective_batch)]
        rng.shuffle(groups)
        yield from groups


def train_stage(bank, examples, *, device, depth, seed, micro_batch, effective_batch, epochs,
                learning_rate, strength, stage, report=None):
    if not examples:
        raise ValueError("No viable training examples in this stage.")
    if micro_batch < 1 or effective_batch < micro_batch or epochs < 1:
        raise ValueError("Invalid microbatch, effective batch, or epoch count.")
    model = bank.backend.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0, fused=torch.device(device).type == "cuda")
    rng = random.Random(seed)
    sampler = torch.Generator(device=device).manual_seed(seed + 8891)
    pad_id = bank.backend.tokenizer.pad_token_id
    sum_loss, tokens, processed_tokens, updates = 0., 0, 0, 0
    start = time.monotonic()
    for _ in range(epochs):
        for group in batch_groups(examples, effective_batch, rng):
            n_tgt = sum(len(x.target_ids) for x in group)
            optimizer.zero_grad(set_to_none=True)
            loss_device = torch.zeros((), device=device)
            for i in range(0, len(group), micro_batch):
                batch = pack_examples(group[i:i + micro_batch], pad_id, device)
                if bank.method.dropout:
                    keep = torch.rand((depth, batch.ids.shape[0]), device=device, generator=sampler) < bank.survival
                    bank.mask = keep.to(torch.float32) / bank.survival
                with _autocast(bank, device):
                    logits, gold = target_logits(bank.backend, batch, depth)
                    loss = F.cross_entropy(logits.float(), gold, reduction="sum") / n_tgt
                loss.backward()
                loss_device += loss.detach()
                processed_tokens += batch.ids.numel()
            bank.mask = None
            if strength and stage > 1 and bank.method.regularizer != "none":
                regularizer = bank.penalty()
                if regularizer.requires_grad:
                    (strength * regularizer / (stage - 1)).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            sum_loss += float(loss_device) * n_tgt
            tokens += n_tgt
            updates += 1
            if report and (updates == 1 or updates % 10 == 0):
                report({"update": updates, "target_tokens": tokens,
                        "loss": sum_loss / tokens, "grad_norm": float(grad_norm),
                        "seconds": round(time.monotonic() - start, 2)})
    model.eval()
    return {"updates": updates, "tokens": tokens, "padded_tokens": processed_tokens,
            "loss": sum_loss / tokens, "seconds": time.monotonic() - start}


def calibrate(bank, examples, *, device, depth, seed, micro_batch, width):
    if not examples:
        raise ValueError("The Fisher calibration split is empty.")
    model = bank.backend.model
    model.eval()
    bank.set_folded(False)
    parts = bank.parts()
    basis = bank.basis
    pad_id = bank.backend.tokenizer.pad_token_id
    per_step = bank.method.regularizer == "step"
    size = depth if per_step else basis.size
    totals = torch.zeros((len(parts), size, size), device=device, dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(seed)
    n_tgt, start = 0, time.monotonic()
    for i in range(0, len(examples), micro_batch):
        batch = pack_examples(examples[i:i + micro_batch], pad_id, device)
        for part in parts:
            part.prepare_probe(width, per_step=per_step, generator=generator)
        try:
            with bank.backend.calibration_context():
                with _autocast(bank, device):
                    logits, gold = target_logits(bank.backend, batch, depth)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                sampled = torch.multinomial(log_probs.detach().exp(), 1, generator=generator)
                score = log_probs.gather(1, sampled).sum()
                grads = torch.autograd.grad(score, [part.probe for part in parts])
            flat = torch.stack([grad.float().flatten(1) for grad in grads]) if (
                all(grad.shape == grads[0].shape for grad in grads)
            ) else None
            if flat is None:
                for total, grad in zip(totals, grads, strict=True):
                    entries = grad.float().flatten(1)
                    total.add_(entries @ entries.T / width)
            else:
                totals.add_(flat @ flat.transpose(-1, -2) / width)
            n_tgt += gold.numel()
        finally:
            for part in parts:
                part.clear_probe()
    totals /= n_tgt
    if per_step:
        time_basis = totals.new_tensor([basis.weights(t) for t in range(1, depth + 1)])
    trace_sum = 0.
    for part, gram in zip(parts, totals, strict=True):
        if per_step:
            full = time_basis.T @ gram @ time_basis
            step = time_basis.T @ torch.diag(gram.diag()) @ time_basis
            gram = uniform_gram(full, basis, source=step)
        elif bank.method.regularizer == "uniform":
            gram = uniform_gram(gram, basis)
        part.observe(gram)
        trace_sum += float(gram.trace())
    if not math.isfinite(trace_sum):
        raise FloatingPointError("Nonfinite calibration Gram.")
    return {"tokens": n_tgt, "trace_sum": trace_sum, "seconds": time.monotonic() - start}
