from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
import random
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import AdaptedLinear, Basis
from looplora.inflora import activation_covariances, input_basis, update_subspace
from looplora.inflora_layer import InfLoRALinear
from looplora.inflora_residual import ResidualInfLoRALinear, residual_directions
from looplora.lora import IncrementalLoRAAdapter, LoRAAdapter, SharedFisherLoRAAdapter
from looplora.loop_response import ResponseAdapter, ResponseHistory
from looplora.o_lora import OLoRAAdapter
from looplora.sd_lora import SDLoRAAdapter
from looplora.spectral import SpectralAdapter
from looplora.spectral_fisher import penalty


@dataclass(frozen=True)
class Method:
    basis: str
    adapter: str
    regularizer: str = "none"
    recipe: str | None = None
    uses_inflora: bool = False
    spectral_routing: str = "fixed"
    response_tied: bool = False
    depth_gain: bool = False
    reverse_spectral_bands: bool = False
    spectral_bandwise_qr: bool = False

    @property
    def uses_spectral_fisher(self):
        return self.regularizer in {"spectral_joint", "spectral_diagonal"}

    @property
    def uses_shared_fisher(self):
        return self.regularizer == "shared_fisher"


METHODS = {
    "looplora_spectral": Method("independent", "spectral", "spectral_joint",
                                recipe="descending singular bands and joint historical Fisher"),
    "looplora_spectral_diagonal": Method("independent", "spectral", "spectral_diagonal",
                                         recipe="descending singular bands and block-diagonal historical Fisher"),
    "looplora_spectral_reverse": Method("independent", "spectral", "spectral_joint",
                                        reverse_spectral_bands=True,
                                        recipe="reverse assignment of descending bands and joint historical Fisher"),
    "looplora_spectral_bandwise": Method("independent", "spectral", "spectral_joint",
                                         spectral_bandwise_qr=True,
                                         recipe="bandwise orthogonalization and joint historical Fisher"),
    "looplora_spectral_gain": Method("independent", "spectral", "spectral_joint", spectral_routing="gain",
                                     recipe="learned scalar depth profile and joint historical Fisher"),
    "looplora_spectral_learned": Method("independent", "spectral", "spectral_joint", spectral_routing="learned",
                                        recipe="learned per-component depth profiles and joint historical Fisher"),
    "spectral_inflora": Method("independent", "spectral", uses_inflora=True,
                               recipe="descending singular bands in the fixed InfLoRA input subspace"),
    "spectral_inflora_shared": Method("independent", "spectral", uses_inflora=True, spectral_routing="shared",
                                      recipe="uniform depth profiles in the fixed InfLoRA input subspace"),
    "spectral_inflora_gain": Method("independent", "spectral", uses_inflora=True, spectral_routing="gain",
                                    recipe="learned scalar depth profile in the fixed InfLoRA input subspace"),
    "spectral_inflora_learned": Method("independent", "spectral", uses_inflora=True, spectral_routing="learned",
                                       recipe="learned per-component depth profiles in the fixed InfLoRA input subspace"),
    "lora": Method("static", "lora", recipe="fixed-rank sequential LoRA with alpha=rank and dropout=0"),
    "shared_fisher_lora": Method("static", "shared_fisher_lora", "shared_fisher",
                                 recipe="shared task increments with multi-readout Fisher"),
    "depth_gain_lora": Method("independent", "incremental_lora", depth_gain=True,
                              recipe="frozen prior LoRAs with learned task-level loop gains"),
    "shared_incremental_lora": Method("independent", "incremental_lora",
                                      recipe="frozen prior LoRAs with unit loop gains"),
    "sd_lora": Method("static", "sd_lora", recipe="paper-form Frobenius-normalized directions"),
    "o_lora": Method("static", "o_lora", "input_l1",
                    recipe="released input-factor L1, lambda2=0, alpha=32, dropout=0.1"),
    "inflora": Method("static", "inflora", uses_inflora=True,
                     recipe="paper-form projected activation SVD with DualGPM"),
    "inflora_residual": Method("static", "inflora_residual", uses_inflora=True,
                               recipe="direct InfLoRA with gradient-selected, centered loop corrections"),
    "loop_response": Method("independent", "loop_response", "response_joint",
                             recipe="signed loop schedules with joint readout budgets"),
    "loop_response_diagonal": Method("independent", "loop_response", "response_diagonal",
                                      recipe="signed loop schedules with per-round readout budgets"),
    "loop_response_tied": Method("independent", "loop_response", "response_joint", response_tied=True,
                                 recipe="tied loop schedules with joint readout budgets"),
    "loop_response_tied_diagonal": Method("independent", "loop_response", "response_diagonal",
                                          response_tied=True, recipe="tied schedules with per-round readout budgets"),
    "frozen": Method("static", "frozen"),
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


def make_adapter(original, method, basis, current_step, slices=()):
    if method.uses_inflora and slices:
        raise ValueError("InfLoRA uses individual Ouro Q/V projections.")
    if method.adapter == "inflora":
        return InfLoRALinear(original)
    if method.adapter == "inflora_residual":
        return ResidualInfLoRALinear(original, basis.train_depth, current_step)
    projections = {"spectral": partial(SpectralAdapter, routing=method.spectral_routing,
                                       reverse_bands=method.reverse_spectral_bands,
                                       bandwise_qr=method.spectral_bandwise_qr),
                   "loop_response": partial(ResponseAdapter, tied=method.response_tied),
                   "incremental_lora": partial(IncrementalLoRAAdapter, learn_gain=method.depth_gain),
                   "shared_fisher_lora": SharedFisherLoRAAdapter,
                   "lora": LoRAAdapter, "o_lora": OLoRAAdapter,
                   "sd_lora": SDLoRAAdapter, "frozen": SDLoRAAdapter}
    return AdaptedLinear(original, basis, current_step, slices, part_type=projections[method.adapter])


class AdapterBank:
    def __init__(self, backend, method: Method, train_depth: int, half_life: float,
                 continuation="last", survival=0.5):
        # Existing run settings carry the former dropout and half-life options.
        if not 0 < survival <= 1:
            raise ValueError("Dropout survival must be in (0, 1].")
        self.backend, self.method = backend, method
        self.basis = Basis(method.basis, train_depth, half_life,
                           "zero" if method.adapter == "spectral" else continuation)
        self.layers = {}
        self.inflora_projections = {}
        for target in list(backend.targets()):
            original = getattr(target.parent, target.attribute)
            layer = make_adapter(original, method, self.basis, self.current_step, target.slices)
            setattr(target.parent, target.attribute, layer)
            self.layers[target.name] = layer
            if method.uses_inflora:
                self.inflora_projections[target.name] = (layer if isinstance(layer, InfLoRALinear)
                                                         else layer.parts["all"])

    def current_step(self):
        return self.backend.step

    def parts(self):
        return [part for layer in self.layers.values() for part in layer.parts.values()]

    def requires_calibration(self):
        return self.method.uses_spectral_fisher or self.method.uses_shared_fisher

    def start_task(self, rank, *, covariances=None, directions=None):
        adapter = self.method.adapter
        if adapter == "frozen":
            raise ValueError("Frozen evaluation has no trainable adapters.")
        if self.method.uses_inflora:
            if covariances is None or covariances.keys() != self.layers.keys():
                raise ValueError("InfLoRA requires current-task activations for every target projection.")
            for name, projection in self.inflora_projections.items():
                directions = input_basis(covariances[name], projection.subspace, rank)
                if isinstance(projection, InfLoRALinear):
                    projection.start_task(directions)
                else:
                    self.layers[name].start_task(rank, directions=directions)
            if not any(projection.active_rank for projection in self.inflora_projections.values()):
                raise ValueError("InfLoRA has no available activation directions in any Q/V projection.")
        elif adapter == "loop_response":
            if directions is None or len(directions) != len(self.parts()):
                raise ValueError("Initialize one response direction basis per projection.")
            for layer in self.layers.values():
                layer.set_folded(False)
            for part, basis in zip(self.parts(), directions, strict=True):
                part.start_task(rank, directions=basis)
        elif adapter == "sd_lora":
            parts = self.parts()
            amplitude = nn.Parameter(parts[0].history.new_zeros(1, dtype=torch.float32))
            for part in parts:
                part.start_task(rank, amplitude=amplitude)
        elif self.method.depth_gain:
            logits = nn.Parameter(self.parts()[0]._anchor.new_zeros(self.basis.train_depth))
            for layer in self.layers.values():
                layer.start_task(rank, depth_logits=logits)
        else:
            for layer in self.layers.values():
                layer.start_task(rank)

    def finish_task(self, *, spectral_gamma=1.):
        options = {"gamma": spectral_gamma} if self.method.adapter == "spectral" else {}
        for layer in self.layers.values():
            layer.finish_task(**options)

    def penalty(self):
        if self.method.uses_shared_fisher:
            return torch.stack([part.history_penalty() for part in self.parts()]).sum()
        if self.method.uses_spectral_fisher:
            return penalty(self.parts(), diagonal=self.method.regularizer == "spectral_diagonal")
        if self.method.regularizer == "input_l1":
            return torch.stack([part.orthogonality_penalty() for part in self.parts()]).sum()
        return next(self.backend.model.parameters()).new_zeros((), dtype=torch.float32)

    def collect_inflora(self, examples, *, device, depth, micro_batch):
        if not examples or micro_batch < 1:
            raise ValueError("InfLoRA calibration requires examples and a positive batch size.")
        pad = self.backend.tokenizer.pad_token_id
        batches = (pack_examples(examples[i:i + micro_batch], pad, device)
                   for i in range(0, len(examples), micro_batch))
        return activation_covariances(self.backend, self.layers, batches, depth=depth)

    def update_inflora_memory(self, covariances, threshold):
        for name, projection in self.inflora_projections.items():
            projection.subspace = update_subspace(covariances[name], projection.subspace, threshold)

    def set_folded(self, enabled):
        for layer in self.layers.values():
            layer.set_folded(enabled)

    def export(self):
        return {name: (layer.export() if isinstance(layer, InfLoRALinear)
                       else {key: part.export() for key, part in layer.parts.items()})
                for name, layer in self.layers.items()}

    def restore(self, state):
        if self.layers.keys() != state.keys():
            raise ValueError("Checkpoint contains a different target projection manifest.")
        self.set_folded(False)
        for name, layer in self.layers.items():
            if isinstance(layer, InfLoRALinear):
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
        elif self.method.depth_gain:
            first, *others = self.parts()
            for part in others:
                for reference, branch in zip(first.branches, part.branches, strict=True):
                    if not torch.equal(reference.gains, branch.gains):
                        raise ValueError("Checkpoint contains inconsistent shared depth gains.")


def _autocast(bank, device):
    weight = next(bank.backend.model.parameters())
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                          enabled=weight.dtype == torch.bfloat16 and not getattr(
                              bank.backend, "preserve_model_precision", False))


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


def _initialize_residual(bank, examples, *, device, depth, micro_batch, microbatch_tokens,
                         auxiliary_depth_weight, rank):
    layers = [layer for layer in bank.inflora_projections.values() if layer.active_rank]
    model = bank.backend.model
    modes = [(module, module.training) for module in model.modules()]
    pad_id = bank.backend.tokenizer.pad_token_id
    tokens = 0
    try:
        model.eval()
        probes = [layer.start_probe() for layer in layers]
        sums = [probe.new_zeros(probe.shape, dtype=torch.float64) for probe in probes]
        with torch.enable_grad(), bank.backend.calibration_context():
            for subset in microbatches(examples, micro_batch, microbatch_tokens):
                batch = pack_examples(subset, pad_id, device)
                with _autocast(bank, device):
                    main, auxiliary = readout_losses(bank.backend, batch, depth, auxiliary_depth_weight)
                    loss = main if auxiliary is None else main + auxiliary_depth_weight * auxiliary
                gradients = torch.autograd.grad(loss, probes)
                for summed, gradient in zip(sums, gradients, strict=True):
                    summed.add_(gradient)
                tokens += sum(len(example.target_ids) for example in subset)
    finally:
        for layer in layers:
            layer.end_probe()
        for module, training in modes:
            module.training = training
    if not tokens:
        raise ValueError("Loop correction calibration requires labeled target tokens.")
    parameters = []
    for layer, summed in zip(layers, sums, strict=True):
        if not torch.isfinite(summed).all():
            raise FloatingPointError("Loop correction calibration produced nonfinite gradients.")
        layer.start_residual(*residual_directions(summed.div_(tokens), rank))
        if layer.residual_coefficients is not None:
            parameters.append(layer.residual_coefficients)
    return parameters, tokens


def train_stage(bank, examples, *, device, depth, seed, micro_batch, effective_batch, epochs,
                learning_rate, strength, stage, report=None, auxiliary_depth_weight=0.,
                spectral_warmup=.10, spectral_ramp=.10, spectral_sigma_lr_scale=20., microbatch_tokens=0,
                sd_amplitude_lr=0., spectral_gamma=1., spectral_route_lr=0.,
                residual_calibration=None, residual_calibration_batch=1, residual_rank=2,
                residual_warmup=.20, residual_learning_rate=0.,
                response_budget=.02, response_radius=3.5, response_coefficient_lr=.005, depth_gain_lr=0.):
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
    spectral_parts = bank.parts() if bank.method.adapter == "spectral" else []
    routing = bank.method.spectral_routing
    profile = routing != "fixed"
    optimizer_groups = params
    schedule = None
    residual = None
    response = None
    response_metrics = None
    residual_parameters = []
    amplitudes = []
    routers = []
    if spectral_parts:
        total = epochs * math.ceil(len(examples) / effective_batch)
        if total < 2:
            raise ValueError("Spectral training requires at least two updates for warm-up and spectral routing.")
        warm = max(1, min(total - 1, round(total * spectral_warmup)))
        requested_ramp = max(1, round(total * spectral_ramp)) if spectral_ramp and not profile else 0
        ramp = min(total - warm - 1, requested_ramp)
        schedule = {"warmup_updates": warm, "ramp_updates": ramp,
                    "sigma_learning_rate": learning_rate * spectral_sigma_lr_scale}
        if profile:
            schedule.update(routing=routing, profile_updates=total - warm, route_learning_rate=spectral_route_lr)
            routers = [part.active.route_logits for part in spectral_parts if part.active.route_logits is not None]
        else:
            schedule["hard_updates"] = total - warm - ramp
            if spectral_gamma != 1.:
                schedule["routed_updates"] = schedule.pop("hard_updates")
                schedule["terminal_gamma"] = spectral_gamma
        amplitudes = [part.active.sigma for part in spectral_parts]
        amplitude_lr = schedule["sigma_learning_rate"]
    elif bank.method.adapter == "loop_response":
        response = ResponseHistory(bank.parts(), diagonal=bank.method.regularizer == "response_diagonal",
                                   budget=response_budget, radius=response_radius)
        amplitudes = [part.active.coefficients for part in bank.parts()]
        amplitude_lr = response_coefficient_lr
        response_metrics = {"retracted_steps": 0, "min_scale": 1., "peak_predicted_kl": 0.,
                            "coefficient_parameters": sum(p.numel() for p in amplitudes)}
    elif bank.method.adapter == "sd_lora":
        amplitudes = [branch.c for branch in bank.parts()[0].branches if branch.c.requires_grad]
        amplitude_lr = sd_amplitude_lr or learning_rate
    elif bank.method.depth_gain:
        amplitudes = [bank.parts()[0].depth_logits]
        amplitude_lr = depth_gain_lr
    elif bank.method.adapter == "inflora_residual":
        total = epochs * math.ceil(len(examples) / effective_batch)
        warmup = max(1, min(total - 1, round(total * residual_warmup)))
        if total > 1 and (not residual_calibration or residual_calibration_batch < 1):
            raise ValueError("Loop corrections require labeled calibration examples and a positive batch size.")
        residual = {"warmup_updates": warmup, "updates": 0, "learning_rate": residual_learning_rate or learning_rate,
                    "calibration_target_tokens": 0, "calibration_seconds": 0.,
                    "projections": 0, "trainable_parameters": 0}
    if amplitudes:
        ids = {id(parameter) for parameter in (*amplitudes, *routers)}
        optimizer_groups = [
            {"params": [parameter for parameter in params if id(parameter) not in ids]},
            {"params": amplitudes, "lr": amplitude_lr},
        ]
        if routers:
            optimizer_groups.append({"params": routers, "lr": spectral_route_lr})
    optimizer = torch.optim.AdamW(optimizer_groups, lr=learning_rate, weight_decay=0,
                                  fused=torch.device(device).type == "cuda")
    rng = random.Random(seed)
    pad_id = bank.backend.tokenizer.pad_token_id
    sum_loss, sum_auxiliary, sum_regularizer = 0., 0., 0.
    tokens, processed_tokens, updates, clipped = 0, 0, 0, 0
    epoch_metrics = []
    start = time.monotonic()
    history_scale = stage - 1 if bank.requires_calibration() else 1
    for epoch in range(1, epochs + 1):
        prior_loss, prior_auxiliary, prior_tokens = sum_loss, sum_auxiliary, tokens
        for group in batch_groups(examples, effective_batch, rng):
            if residual is not None and updates == residual["warmup_updates"]:
                started = time.monotonic()
                residual_parameters, count = _initialize_residual(
                    bank, residual_calibration, device=device, depth=depth, micro_batch=residual_calibration_batch,
                    microbatch_tokens=microbatch_tokens, auxiliary_depth_weight=auxiliary_depth_weight,
                    rank=residual_rank,
                )
                if residual_parameters:
                    optimizer.add_param_group({"params": residual_parameters, "lr": residual["learning_rate"]})
                residual.update(calibration_target_tokens=count, calibration_seconds=time.monotonic() - started,
                                projections=len(residual_parameters),
                                trainable_parameters=sum(p.numel() for p in residual_parameters))
            if schedule and updates == warm:
                for part in spectral_parts:
                    part.begin_spectral()
                optimizer.state.clear()
            if schedule and not profile and warm <= updates <= warm + ramp:
                gamma = spectral_gamma * (updates - warm + 1) / (ramp + 1)
                for part in spectral_parts:
                    part.set_transition(gamma)
            n_tgt = sum(len(x.target_ids) for x in group)
            optimizer.zero_grad(set_to_none=True)
            losses = torch.zeros(3, device=device)
            for subset in microbatches(group, micro_batch, microbatch_tokens):
                batch = pack_examples(subset, pad_id, device)
                with _autocast(bank, device):
                    main, auxiliary = readout_losses(bank.backend, batch, depth, auxiliary_depth_weight)
                    loss = main if auxiliary is None else main + auxiliary_depth_weight * auxiliary
                (loss / n_tgt).backward()
                losses[0] += main.detach()
                if auxiliary is not None:
                    losses[1] += auxiliary.detach()
                processed_tokens += batch.ids.numel()
            if strength and stage > 1 and bank.method.regularizer != "none":
                regularizer = response.penalty() if response is not None else bank.penalty()
                if regularizer.requires_grad:
                    regularizer = strength * regularizer / history_scale
                    regularizer.backward()
                    losses[2] = regularizer.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if residual_parameters:
                torch.nn.utils.clip_grad_norm_(residual_parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if response is not None:
                response_step = response.retract()
                response_metrics["retracted_steps"] += int(response_step["scale"] < 1.)
                response_metrics["min_scale"] = min(response_metrics["min_scale"], response_step["scale"])
                response_metrics["peak_predicted_kl"] = max(response_metrics["peak_predicted_kl"],
                                                           response_step["max_predicted_kl"])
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
            residual_boundary = residual is not None and updates in {residual["warmup_updates"],
                                                                      residual["warmup_updates"] + 1}
            if report and (boundary or residual_boundary or updates == 1 or updates % 10 == 0):
                row = {"update": updates, "target_tokens": tokens, "loss": sum_loss / tokens,
                       "batch_loss": main_value / n_tgt, "regularizer": regularizer_value,
                       "grad_norm": float(grad_norm), "epoch": epoch, "seconds": round(time.monotonic() - start, 2)}
                if auxiliary_depth_weight:
                    row["auxiliary_loss"] = sum_auxiliary / tokens
                if schedule and profile:
                    row["routing"] = "warmup" if updates <= warm else routing
                elif schedule:
                    final_routing = "hard" if spectral_gamma == 1. else "routed"
                    row["routing"] = "warmup" if updates <= warm else "ramp" if updates <= warm + ramp else final_routing
                    if updates > warm + ramp and boundary:
                        gradients = torch.stack([part.band_gradient_norms() for part in spectral_parts])
                        row["band_grad_norms"] = gradients.norm(dim=0).tolist()
                if residual is not None:
                    row["residual_phase"] = "corrected" if residual_parameters else "shared"
                if response is not None:
                    row["response"] = response_step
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
    if residual is not None:
        if residual_parameters:
            residual["updates"] = updates - residual["warmup_updates"]
            centered = [layer.centered_coefficients().detach() for layer in bank.inflora_projections.values()
                        if layer.residual_coefficients is not None]
            residual["coefficient_norms"] = torch.cat(centered, dim=1).norm(dim=1).tolist()
        result["residual"] = residual
        result["trainable_parameters"] += residual["trainable_parameters"]
    if response is not None:
        result["response"] = response_metrics | {
            "final_update_rms": response_step["update_rms"],
            "final_predicted_kl": response.risks().detach().reshape(-1, 2).tolist(),
        } | response.diagnostics()
    if bank.method.adapter == "sd_lora":
        result["sd_lora"] = {"amplitude_learning_rate": amplitude_lr,
                             "amplitudes": [float(branch.c.detach()) for branch in bank.parts()[0].branches]}
    if bank.method.adapter == "incremental_lora":
        result["depth_gains"] = bank.parts()[0].active_gains().detach().tolist()
    if auxiliary_depth_weight:
        result["auxiliary_loss"] = sum_auxiliary / tokens
    return result
