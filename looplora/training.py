from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
import random
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import AdaptedLinear, Basis, ProjectionAdapter, uniform_gram
from looplora.inflora import input_basis, update_subspace
from looplora.inflora_layer import InfLoRALinear
from looplora.o_lora import OLoRAAdapter
from looplora.sd_lora import SDLoRAAdapter


@dataclass(frozen=True)
class Method:
    basis: str
    regularizer: str = "none"
    train_old: bool = True
    learn_amplitude: bool = True
    reuse: bool = False
    dropout: bool = False
    equal_step_rank: bool = False
    adapter: str = "dictionary"
    recipe: str | None = None
    spectral_order: str = "descending"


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
    "o_lora": Method("static", "orthogonality", adapter="o_lora",
                     recipe="released input-factor L1, lambda2=0, alpha=32, dropout=0.1"),
    "sd_lora": Method("static", adapter="sd_lora", recipe="paper-form Frobenius-normalized directions"),
    "inflora": Method("static", adapter="inflora", recipe="paper-form projected activation SVD with DualGPM"),
    "looplora_spectral": Method("independent", "spectral_joint", adapter="spectral", train_old=False,
                                recipe="descending singular bands and joint historical Fisher"),
    "spectral_diag": Method("independent", "spectral_diagonal", adapter="spectral", train_old=False,
                            recipe="descending singular bands and per-loop historical Fisher"),
    "spectral_unprotected": Method("independent", adapter="spectral", train_old=False),
    "spectral_reverse": Method("independent", adapter="spectral", train_old=False, spectral_order="ascending"),
    "spectral_independent": Method("independent", adapter="spectral", train_old=False, spectral_order="free"),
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


def readout_losses(backend, batch, depth, auxiliary_depth_weight):
    if auxiliary_depth_weight:
        shallow, deep = backend.hidden_at_depths(batch.ids, batch.attention, (2, depth))
        targets = batch.labels[:, 1:]
        valid = targets != -100
        gold = targets[valid]
        main = F.cross_entropy(backend.project(deep[:, :-1][valid]).float(), gold, reduction="sum")
        auxiliary = F.cross_entropy(backend.project(shallow[:, :-1][valid]).float(), gold, reduction="sum")
        return main, auxiliary
    logits, gold = target_logits(backend, batch, depth)
    return F.cross_entropy(logits.float(), gold, reduction="sum"), None


class AdapterBank:
    def __init__(self, backend, method: Method, train_depth: int, half_life: float,
                 continuation="last", survival=0.5):
        if not 0 < survival <= 1:
            raise ValueError("Dropout survival must be in (0, 1].")
        self.backend, self.method, self.survival = backend, method, survival
        self.basis = Basis(method.basis, train_depth, half_life,
                           "zero" if method.adapter == "spectral" else continuation)
        self.layers = {}
        self.mask = None
        projection = {"sd_lora": SDLoRAAdapter, "o_lora": OLoRAAdapter}.get(method.adapter, ProjectionAdapter)
        if method.adapter == "spectral":
            from looplora.spectral import SpectralAdapter

            projection = partial(SpectralAdapter, order=method.spectral_order)
        for target in list(backend.targets()):
            original = getattr(target.parent, target.attribute)
            if method.adapter == "inflora":
                layer = InfLoRALinear(original, self.basis, self.current_step, target.slices)
            else:
                layer = AdaptedLinear(original, self.basis, self.current_step, target.slices,
                                      self.current_mask if method.dropout else None, part_type=projection)
            setattr(target.parent, target.attribute, layer)
            self.layers[target.name] = layer

    def current_step(self):
        return self.backend.step

    def current_mask(self):
        return None if self.mask is None else self.mask[self.backend.step - 1]

    def parts(self):
        return [part for layer in self.layers.values() for part in layer.parts.values()]

    def requires_calibration(self):
        return self.method.regularizer in {"fisher", "uniform", "step", "latest", "own",
                                           "spectral_joint", "spectral_diagonal"}

    def start_task(self, rank, *, covariances=None):
        if self.method.adapter == "spectral":
            for layer in self.layers.values():
                layer.start_task(rank)
            return
        if self.method.adapter == "sd_lora":
            parts = self.parts()
            amplitude = nn.Parameter(parts[0].history.new_zeros(1, dtype=torch.float32))
            for part in parts:
                part.start_task(rank, amplitude=amplitude)
            return
        if self.method.adapter == "o_lora":
            for part in self.parts():
                part.start_task(rank)
            return
        if self.method.adapter == "inflora":
            if covariances is None or covariances.keys() != self.layers.keys():
                raise ValueError("InfLoRA requires current-task activations for every target projection.")
            for name, layer in self.layers.items():
                layer.start_task(input_basis(covariances[name], layer.subspace, rank))
            return
        for part in self.parts():
            part.start_task(rank, train_old=self.method.train_old, reuse=self.method.reuse,
                            learn_amplitude=self.method.learn_amplitude,
                            equal_step_rank=self.method.equal_step_rank)

    def finish_task(self):
        for layer in self.layers.values():
            layer.finish_task()

    def update_inflora_memory(self, covariances, *, threshold):
        for name, layer in self.layers.items():
            layer.subspace = update_subspace(covariances[name], layer.subspace, threshold)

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
        if mode in {"spectral_joint", "spectral_diagonal"}:
            from looplora.spectral_fisher import penalty

            return penalty(self.parts(), diagonal=mode == "spectral_diagonal")
        if mode == "orthogonality":
            rows = []
            for part in self.parts():
                fresh = part.branches[-1].a
                prior = part.branches[:-1]
                if prior:
                    historical = torch.cat([branch.a for branch in prior], dim=0)
                    rows.append((historical @ fresh.T).abs().sum())
            return sum(rows) if rows else next(self.backend.model.parameters()).new_zeros(())
        anchor = mode if mode in {"own", "latest"} else "history"
        return torch.stack([part.penalty(anchor) for part in self.parts()]).sum()

    def set_folded(self, enabled):
        for layer in self.layers.values():
            layer.set_folded(enabled)

    def export(self):
        if self.method.adapter == "inflora":
            return {name: layer.export() for name, layer in self.layers.items()}
        return {name: {key: part.export() for key, part in layer.parts.items()}
                for name, layer in self.layers.items()}

    def restore(self, state):
        if self.layers.keys() != state.keys():
            raise ValueError("Checkpoint contains a different target projection manifest.")
        self.set_folded(False)
        for name, layer in self.layers.items():
            if self.method.adapter == "inflora":
                layer.restore(state[name])
                continue
            if layer.parts.keys() != state[name].keys():
                raise ValueError(f"Checkpoint contains different output slices in {name}.")
            for key, part in layer.parts.items():
                part.restore(state[name][key])
        if self.method.adapter == "sd_lora":
            first, *others = self.parts()
            for part in others:
                for reference, branch in zip(first.branches, part.branches, strict=True):
                    if not torch.equal(reference.c, branch.c):
                        raise ValueError("SD-LoRA checkpoint contains inconsistent shared amplitudes.")
                    branch.c = reference.c


@torch.no_grad()
def activation_covariances(bank, examples, *, device, depth, micro_batch):
    """Accumulate the current task's non-padding projection inputs over all loops."""
    if not examples or micro_batch < 1:
        raise ValueError("Activation collection requires examples and a positive batch size.")
    model = bank.backend.model
    model.eval()
    covariances = {
        name: torch.zeros((layer.base.in_features, layer.base.in_features), device=device, dtype=torch.float32)
        for name, layer in bank.layers.items()
    }
    counts = dict.fromkeys(covariances, 0)
    pad_id = bank.backend.tokenizer.pad_token_id

    def accumulate(name):
        def hook(_module, args):
            x = args[0].flatten(0, 1).index_select(0, valid).float()
            with torch.autocast(device_type=x.device.type, enabled=False):
                covariances[name].addmm_(x.T, x)
            counts[name] += x.shape[0]

        return hook

    handles = [layer.register_forward_pre_hook(accumulate(name)) for name, layer in bank.layers.items()]
    try:
        for offset in range(0, len(examples), micro_batch):
            batch = pack_examples(examples[offset:offset + micro_batch], pad_id, device)
            valid = batch.attention.flatten().nonzero(as_tuple=True)[0]
            bank.backend.hidden(batch.ids, batch.attention, depth)
    finally:
        for handle in handles:
            handle.remove()
    expected = depth * sum(len(example.ids) for example in examples)
    if any(count != expected for count in counts.values()):
        raise RuntimeError("InfLoRA activation collection missed a recurrent projection invocation.")
    return covariances, expected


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


def microbatches(examples, batch_size, token_budget):
    start = 0
    while start < len(examples):
        end = start + 1
        longest = len(examples[start].ids)
        while end < len(examples) and end - start < batch_size:
            length = max(longest, len(examples[end].ids))
            if token_budget and length * (end - start + 1) > token_budget:
                break
            longest = length
            end += 1
        yield examples[start:end]
        start = end


def train_stage(bank, examples, *, device, depth, seed, micro_batch, effective_batch, epochs,
                learning_rate, strength, stage, report=None, auxiliary_depth_weight=0.,
                spectral_warmup=.10, spectral_ramp=.10, spectral_sigma_lr_scale=20., microbatch_tokens=0,
                sd_amplitude_lr=0.):
    if not examples:
        raise ValueError("No viable training examples in this stage.")
    if micro_batch < 1 or effective_batch < micro_batch or epochs < 1:
        raise ValueError("Invalid microbatch, effective batch, or epoch count.")
    if auxiliary_depth_weight and depth <= 2:
        raise ValueError("The shallow loss requires a terminal depth greater than 2.")
    model = bank.backend.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    if not trainable and bank.method.adapter == "inflora":
        model.eval()
        return {"updates": 0, "tokens": 0, "padded_tokens": 0, "loss": None, "seconds": 0.,
                "trainable_parameters": 0}
    spectral_parts = bank.parts() if bank.method.adapter == "spectral" else []
    optimizer_groups = params
    schedule = None
    amplitudes = []
    if spectral_parts:
        total = epochs * math.ceil(len(examples) / effective_batch)
        if total < 2:
            raise ValueError("Spectral training requires at least two updates for warm-up and hard routing.")
        warm = max(1, min(total - 1, round(total * spectral_warmup)))
        requested_ramp = max(1, round(total * spectral_ramp)) if spectral_ramp else 0
        ramp = min(total - warm - 1, requested_ramp)
        schedule = {"warmup_updates": warm, "ramp_updates": ramp, "hard_updates": total - warm - ramp,
                    "sigma_learning_rate": learning_rate * spectral_sigma_lr_scale}
        amplitudes = [part.active.sigma for part in spectral_parts]
        amplitude_lr = schedule["sigma_learning_rate"]
    elif bank.method.adapter == "sd_lora":
        amplitudes = [branch.c for branch in bank.parts()[0].branches if branch.c.requires_grad]
        amplitude_lr = sd_amplitude_lr or learning_rate
    if amplitudes:
        ids = {id(parameter) for parameter in amplitudes}
        optimizer_groups = [
            {"params": [parameter for parameter in params if id(parameter) not in ids]},
            {"params": amplitudes, "lr": amplitude_lr},
        ]
    optimizer = torch.optim.AdamW(optimizer_groups, lr=learning_rate, weight_decay=0,
                                  fused=torch.device(device).type == "cuda")
    rng = random.Random(seed)
    sampler = torch.Generator(device=device).manual_seed(seed + 8891)
    pad_id = bank.backend.tokenizer.pad_token_id
    sum_loss, sum_auxiliary, sum_regularizer = 0., 0., 0.
    tokens, processed_tokens, updates, clipped = 0, 0, 0, 0
    epoch_metrics = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        prior_loss, prior_auxiliary, prior_tokens = sum_loss, sum_auxiliary, tokens
        for group in batch_groups(examples, effective_batch, rng):
            if schedule and updates == warm:
                for part in spectral_parts:
                    part.begin_spectral()
                optimizer.state.clear()
            if schedule and warm <= updates <= warm + ramp:
                gamma = (updates - warm + 1) / (ramp + 1)
                for part in spectral_parts:
                    part.set_transition(gamma)
            n_tgt = sum(len(x.target_ids) for x in group)
            optimizer.zero_grad(set_to_none=True)
            losses = torch.zeros(3, device=device)
            for subset in microbatches(group, micro_batch, microbatch_tokens):
                batch = pack_examples(subset, pad_id, device)
                if bank.method.dropout:
                    keep = torch.rand((depth, batch.ids.shape[0]), device=device, generator=sampler) < bank.survival
                    bank.mask = keep.to(torch.float32) / bank.survival
                with _autocast(bank, device):
                    main, auxiliary = readout_losses(bank.backend, batch, depth, auxiliary_depth_weight)
                    loss = main if auxiliary is None else main + auxiliary_depth_weight * auxiliary
                (loss / n_tgt).backward()
                losses[0] += main.detach()
                if auxiliary is not None:
                    losses[1] += auxiliary.detach()
                processed_tokens += batch.ids.numel()
            bank.mask = None
            if strength and stage > 1 and bank.method.regularizer != "none":
                regularizer = bank.penalty()
                if regularizer.requires_grad:
                    history_scale = 1 if bank.method.regularizer == "orthogonality" else stage - 1
                    regularizer = strength * regularizer / history_scale
                    regularizer.backward()
                    losses[2] = regularizer.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if schedule and updates >= warm:
                for part in spectral_parts:
                    part.project_parameters()
            main_value, auxiliary_value, regularizer_value = losses.tolist()
            sum_loss += main_value
            sum_auxiliary += auxiliary_value
            sum_regularizer += regularizer_value
            clipped += int(float(grad_norm) > 1)
            tokens += n_tgt
            updates += 1
            boundary = schedule and updates in {warm, warm + 1, warm + ramp + 1}
            if report and (boundary or updates == 1 or updates % 10 == 0):
                row = {"update": updates, "target_tokens": tokens, "loss": sum_loss / tokens,
                       "batch_loss": main_value / n_tgt, "regularizer": regularizer_value,
                       "grad_norm": float(grad_norm), "epoch": epoch, "seconds": round(time.monotonic() - start, 2)}
                if auxiliary_depth_weight:
                    row["auxiliary_loss"] = sum_auxiliary / tokens
                if schedule:
                    row["routing"] = "warmup" if updates <= warm else "ramp" if updates <= warm + ramp else "hard"
                    if row["routing"] == "hard" and boundary:
                        gradients = torch.stack([
                            part.active.b.grad.T.reshape(depth, -1).norm(dim=1)
                            for part in spectral_parts
                        ])
                        row["band_grad_norms"] = gradients.norm(dim=0).tolist()
                report(row)
        epoch_values = {"epoch": epoch, "target_tokens": tokens - prior_tokens,
                        "loss": (sum_loss - prior_loss) / (tokens - prior_tokens)}
        if auxiliary_depth_weight:
            epoch_values["auxiliary_loss"] = (sum_auxiliary - prior_auxiliary) / (tokens - prior_tokens)
        epoch_metrics.append(epoch_values)
        if report:
            report({"update": updates, **epoch_values, "epoch_end": True})
    model.eval()
    result = {"updates": updates, "tokens": tokens, "padded_tokens": processed_tokens, "loss": sum_loss / tokens,
              "seconds": time.monotonic() - start, "trainable_parameters": trainable, "epochs": epoch_metrics,
              "clip_fraction": clipped / updates, "mean_weighted_regularizer": sum_regularizer / updates}
    if schedule:
        per_projection = torch.stack([torch.as_tensor(part.phase_norms(), device=device) for part in spectral_parts])
        schedule["phase_norms"] = per_projection.norm(dim=0).tolist()
        result["spectral"] = schedule
    if bank.method.adapter == "sd_lora":
        result["sd_lora"] = {"amplitude_learning_rate": amplitude_lr,
                             "amplitudes": [float(branch.c.detach()) for branch in bank.parts()[0].branches]}
    if auxiliary_depth_weight:
        result["auxiliary_loss"] = sum_auxiliary / tokens
    return result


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
