"""HiDe-Prompt for causal generation with a frozen recurrent decoder."""

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_CONTRASTIVE_TEMPERATURE = .8
_VARIANCE_FLOOR = 1e-4
_TOKEN_VARIANCE_PRIOR_DOF = 4

_TII_LR = .01
_TII_STEPS = 64
_TII_SAMPLES_PER_STEP = 16
_TII_METRIC_SAMPLES = 64

_TAP_LR = .001
_TAP_ROUNDS = 16
_TAP_BATCH_SIZE = 32


@dataclass(frozen=True)
class _TokenMoments:
    """Task-local token frequencies and diagonal Gaussians for TAP replay.

    Repeated tokens each have a Gaussian. Singleton tokens share the last
    Gaussian, pooled over the task, so their counts can contribute to replay
    without saving any singleton token's observed feature.
    """

    token_ids: Tensor
    counts: Tensor
    means: Tensor
    variances: Tensor

    @classmethod
    def collect(cls, features, labels):
        token_ids, token_index, counts = labels.unique(return_inverse=True, return_counts=True)
        repeated = counts >= 2
        repeated_counts = counts[repeated]
        keep = repeated[token_index]
        group = (repeated.cumsum(dim=0) - 1)[token_index[keep]]
        observations = features[keep]

        means = features.new_zeros((repeated_counts.numel(), features.shape[1]))
        means.index_add_(0, group, observations)
        means /= repeated_counts[:, None]

        deviations = observations - means[group]
        squared_deviations = torch.zeros_like(means).index_add_(0, group, deviations.square())
        degrees = repeated_counts[:, None] - 1
        pooled_variance = squared_deviations.sum(dim=0) / degrees.sum().clamp_min(1)
        variances = ((squared_deviations + _TOKEN_VARIANCE_PRIOR_DOF * pooled_variance)
                     / (degrees + _TOKEN_VARIANCE_PRIOR_DOF))

        if len(means) < len(token_ids):
            if features.shape[0] == 1:
                # A one-position task has no aggregate feature statistics.
                pooled_mean = pooled_variance = torch.zeros_like(features[0])
            else:
                pooled_variance, pooled_mean = torch.var_mean(features, dim=0, correction=0)
            means = torch.cat((means, pooled_mean[None]))
            variances = torch.cat((variances, pooled_variance[None]))
            token_ids = torch.cat((token_ids[repeated], token_ids[~repeated]))
            counts = torch.cat((repeated_counts, counts[~repeated]))

        return cls(token_ids, counts, means, variances + _VARIANCE_FLOOR)

    def to(self, device, *, copy=False):
        return _TokenMoments(**{key: value.to(device, copy=copy) for key, value in vars(self).items()})

    def sample(self, size, generator):
        token_index = torch.multinomial(self.counts.float(), size, replacement=True, generator=generator)
        component = token_index.clamp_max(len(self.means) - 1)
        mean = self.means[component]
        noise = torch.randn(mean.shape, device=mean.device, generator=generator, dtype=mean.dtype)
        return mean + noise * self.variances[component].sqrt(), self.token_ids[token_index]


def _project(hidden, base_head, input_factor, output_factor, postprocess_logits):
    weight = base_head.weight.detach()
    bias = base_head.bias.detach() if base_head.bias is not None else None
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        base = F.linear(hidden.to(dtype=weight.dtype), weight, bias)
        if postprocess_logits is not None:
            base = postprocess_logits(base)
    return add_vocab_residual(base, hidden, input_factor, output_factor)


def add_vocab_residual(base, hidden, input_factor, output_factor):
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        return base.float() + F.linear(F.linear(hidden.float(), input_factor), output_factor)


class HiDePrompt(nn.Module):
    """WTP prompt ensemble, task identity inference, and token-head calibration.

    The caller owns the frozen decoder and computes within-task cross-entropy.
    Task inference uses unprompted source states. TAP uses the prompted states
    that predict the causal target tokens.
    """

    def __init__(self, hidden_size: int, length: int, vocab_size: int, head_rank: int = 8, momentum: float = .1):
        super().__init__()
        if min(hidden_size, length, vocab_size, head_rank) < 1 or not 0 <= momentum < 1:
            raise ValueError("HiDe-Prompt requires positive dimensions and momentum in [0, 1).")
        self.hidden_size = hidden_size
        self.length = length
        self.vocab_size = vocab_size
        self.momentum = momentum
        self.register_parameter("current_prompt", None)
        self.register_buffer("prompts", torch.empty(0, length, hidden_size, dtype=torch.float32))
        self.register_buffer("query_means", torch.empty(0, hidden_size, dtype=torch.float32))
        self.register_buffer("query_variances", torch.empty_like(self.query_means))
        self.register_buffer("reading_means", torch.empty_like(self.query_means))
        self.register_buffer("router_weight", torch.empty_like(self.query_means))
        self.register_buffer("router_bias", torch.empty(0, dtype=torch.float32))
        self.input_factor = nn.Parameter(torch.zeros(head_rank, hidden_size, dtype=torch.float32))
        self.output_factor = nn.Parameter(torch.zeros(vocab_size, head_rank, dtype=torch.float32))
        # Keep historical TAP moments on CPU outside calibration.
        self._token_moments: list[_TokenMoments] = []

    @property
    def stage_count(self) -> int:
        return len(self.prompts) + int(self.current_prompt is not None)

    @torch.no_grad()
    def begin_stage(self, *, seed: int, embedding_std: float):
        if self.current_prompt is not None:
            raise RuntimeError("Finish the active HiDe-Prompt stage before beginning another.")
        if len(self.prompts):
            prompt = self.prompts[-1].clone()
        else:
            if not math.isfinite(embedding_std) or embedding_std <= 0:
                raise ValueError("HiDe-Prompt requires a positive, finite embedding standard deviation.")
            generator = torch.Generator(device=self.prompts.device).manual_seed(seed)
            prompt = self.prompts.new_empty((self.length, self.hidden_size)).normal_(
                std=embedding_std, generator=generator)
            bound = self.hidden_size ** -.5
            self.input_factor.uniform_(-bound, bound, generator=generator)
        self.current_prompt = nn.Parameter(prompt)

    def train_prompt(self, batch_size: int) -> Tensor:
        if self.current_prompt is None:
            raise RuntimeError("Begin a HiDe-Prompt stage before requesting the training prompt.")
        prompt = self.current_prompt
        if len(self.prompts) and self.momentum:
            prompt = torch.lerp(prompt, self.prompts.mean(dim=0), self.momentum)
        return prompt.expand(batch_size, -1, -1)

    @torch.no_grad()
    def route(self, query: Tensor) -> Tensor:
        if not len(self.prompts):
            raise RuntimeError("Finish a HiDe-Prompt stage before routing.")
        with torch.autocast(device_type=self.prompts.device.type, enabled=False):
            query = query.to(device=self.prompts.device, dtype=torch.float32)
            return F.linear(query, self.router_weight, self.router_bias).argmax(dim=-1)

    def forward(self, query: Tensor) -> Tensor:
        return self.prompts[self.route(query)]

    def contrastive(self, reading: Tensor) -> Tensor:
        if not len(self.reading_means):
            return reading.new_zeros((), dtype=torch.float32)
        with torch.autocast(device_type=reading.device.type, enabled=False):
            current = F.normalize(reading.float(), dim=-1)
            previous = F.normalize(self.reading_means, dim=-1)
            past_similarity = current @ previous.T / _CONTRASTIVE_TEMPERATURE
            current_similarity = current @ current.T / _CONTRASTIVE_TEMPERATURE
            normalizer = torch.cat((past_similarity, current_similarity), dim=-1).logsumexp(dim=-1)
            # Average Eq. 9 over the minibatch to accompany mean causal CE.
            return (past_similarity.mean(dim=-1) - normalizer).mean()

    def head_parameters(self) -> tuple[nn.Parameter, nn.Parameter]:
        return self.input_factor, self.output_factor

    def project(self, hidden: Tensor, base_head: nn.Module, *,
                postprocess_logits: Callable[[Tensor], Tensor] | None = None) -> Tensor:
        return _project(hidden, base_head, *self.head_parameters(), postprocess_logits)

    @torch.no_grad()
    def head_delta(self) -> Tensor:
        with torch.autocast(device_type=self.input_factor.device.type, enabled=False):
            return self.output_factor.float() @ self.input_factor.float()

    @torch.inference_mode(False)
    @torch.no_grad()
    def finish_stage(self, queries: Tensor, reading: Tensor, features: Tensor, labels: Tensor,
                     base_head: nn.Module, *, seed: int,
                     postprocess_logits: Callable[[Tensor], Tensor] | None = None) -> dict:
        if self.current_prompt is None:
            raise RuntimeError("Begin a HiDe-Prompt stage before calibrating it.")

        for name, values in (("queries", queries), ("reading", reading), ("features", features)):
            if values.ndim != 2 or values.shape[1] != self.hidden_size or len(values) == 0:
                raise ValueError(f"HiDe-Prompt {name} must be nonempty with shape [N, {self.hidden_size}].")
            if not torch.isfinite(values).all():
                raise ValueError(f"HiDe-Prompt {name} must be finite.")
        if reading.shape != queries.shape:
            raise ValueError("Each HiDe-Prompt query must have one instructed source state.")
        if (labels.shape != (len(features),) or labels.dtype not in (torch.int32, torch.int64)
                or (labels < 0).any() or (labels >= self.vocab_size).any()):
            raise ValueError("HiDe-Prompt needs one valid vocabulary ID per target-predicting state.")

        device = self.prompts.device
        if (base_head.weight.shape != (self.vocab_size, self.hidden_size)
                or base_head.weight.device != device):
            raise ValueError("HiDe-Prompt needs a vocabulary projection on the prompt device.")
        queries, reading, features = (values.detach().to(device=device, dtype=torch.float32)
                                      for values in (queries, reading, features))
        labels = labels.to(device=device, dtype=torch.long)
        variance, mean = torch.var_mean(queries, dim=0, correction=0)
        query_means = torch.cat((self.query_means, mean[None]))
        query_variances = torch.cat((self.query_variances, (variance + _VARIANCE_FLOOR)[None]))
        reading_means = torch.cat((self.reading_means, reading.mean(dim=0, keepdim=True)))
        prompts = torch.cat((self.prompts, self.train_prompt(1).detach()))
        moments = _TokenMoments.collect(features, labels)
        generator = torch.Generator(device=device).manual_seed(seed)

        router_weight, router_bias, tii = self._fit_router(query_means, query_variances.sqrt(), generator)
        replay_tasks = [task.to(device) for task in self._token_moments] + [moments]
        input_factor, output_factor, tap = self._fit_head(replay_tasks, base_head, generator, postprocess_logits)

        token_gaussians = int((moments.counts >= 2).sum().item())
        audit = {
            "stage_count": len(prompts),
            "tii_queries": len(queries),
            "tap_positions": len(features),
            "tap_token_gaussians": token_gaussians,
            "tap_pooled_tokens": len(moments.counts) - token_gaussians,
            "tap_single_position_prior": len(features) == 1,
            "tap_variance_prior_dof": _TOKEN_VARIANCE_PRIOR_DOF,
            "variance_floor": _VARIANCE_FLOOR,
            "contrastive_temperature": _CONTRASTIVE_TEMPERATURE,
            "prompt_momentum": self.momentum,
            "tap_head_rank": self.input_factor.shape[0],
            **tii,
            **tap,
        }
        saved_moments = moments.to("cpu")

        # Publish the calibrated stage only after both fits and transfers succeed.
        self.input_factor.copy_(input_factor)
        self.output_factor.copy_(output_factor)
        self.prompts = prompts
        self.query_means = query_means
        self.query_variances = query_variances
        self.reading_means = reading_means
        self.router_weight = router_weight.detach()
        self.router_bias = router_bias.detach()
        self._token_moments.append(saved_moments)
        self.current_prompt = None
        return audit

    @torch.enable_grad()
    def _fit_router(self, means, stds, generator):
        weight = F.pad(self.router_weight, (0, 0, 0, 1)).requires_grad_()
        bias = F.pad(self.router_bias, (0, 1)).requires_grad_()
        if len(means) == 1:
            return weight, bias, {
                "tii_lr": _TII_LR, "tii_steps": 0, "tii_virtual_per_task": 0, "tii_virtual_total": 0,
                "tii_ce_before": 0., "tii_ce_after": 0., "tii_accuracy": 1.,
            }

        def replay(per_task):
            noise = torch.randn((len(means), per_task, self.hidden_size), device=means.device,
                                generator=generator, dtype=means.dtype)
            states = means[:, None] + noise * stds[:, None]
            task_ids = torch.arange(len(means), device=means.device).repeat_interleave(per_task)
            return states.flatten(0, 1), task_ids

        optimizer = torch.optim.AdamW((weight, bias), lr=_TII_LR, weight_decay=0)
        eval_features, eval_labels = replay(_TII_METRIC_SAMPLES)
        with torch.autocast(device_type=means.device.type, enabled=False):
            with torch.no_grad():
                before = F.cross_entropy(F.linear(eval_features, weight, bias), eval_labels).item()

            for _ in range(_TII_STEPS):
                features, labels = replay(_TII_SAMPLES_PER_STEP)
                loss = F.cross_entropy(F.linear(features, weight, bias), labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                logits = F.linear(eval_features, weight, bias)
                after = F.cross_entropy(logits, eval_labels).item()
                accuracy = (logits.argmax(-1) == eval_labels).float().mean().item()

        if not math.isfinite(before) or not math.isfinite(after):
            raise ValueError("HiDe-Prompt task-identity calibration must produce finite losses.")
        virtual_per_task = _TII_STEPS * _TII_SAMPLES_PER_STEP
        return weight, bias, {
            "tii_lr": _TII_LR, "tii_steps": _TII_STEPS, "tii_virtual_per_task": virtual_per_task,
            "tii_virtual_total": len(means) * virtual_per_task,
            "tii_ce_before": before, "tii_ce_after": after, "tii_accuracy": accuracy,
        }

    @torch.enable_grad()
    def _fit_head(self, tasks, base_head, generator, postprocess_logits):
        input_factor, output_factor = (factor.detach().clone().requires_grad_() for factor in self.head_parameters())
        optimizer = torch.optim.AdamW((input_factor, output_factor), lr=_TAP_LR, weight_decay=0)

        def replay():
            features, labels = zip(*(task.sample(_TAP_BATCH_SIZE, generator) for task in tasks), strict=True)
            features, labels = torch.cat(features), torch.cat(labels)
            order = torch.randperm(len(labels), device=labels.device, generator=generator)
            return zip(features[order].split(_TAP_BATCH_SIZE), labels[order].split(_TAP_BATCH_SIZE), strict=True)

        @torch.no_grad()
        def score(batches):
            total_loss = input_factor.new_zeros(())
            correct = torch.zeros((), dtype=torch.long, device=total_loss.device)
            n = 0
            for features, labels in batches:
                logits = _project(features, base_head, input_factor, output_factor, postprocess_logits)
                total_loss += F.cross_entropy(logits, labels, reduction="sum")
                correct += (logits.argmax(-1) == labels).sum()
                n += len(labels)
            return (total_loss / n).item(), (correct / n).item()

        eval_batches = tuple(replay())
        before, _ = score(eval_batches)
        for _ in range(_TAP_ROUNDS):
            for features, labels in replay():
                logits = _project(features, base_head, input_factor, output_factor, postprocess_logits)
                loss = F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        after, accuracy = score(eval_batches)
        if not math.isfinite(before) or not math.isfinite(after):
            raise ValueError("HiDe-Prompt token-head calibration must produce finite losses.")
        virtual_per_task = _TAP_ROUNDS * _TAP_BATCH_SIZE
        return input_factor, output_factor, {
            "tap_lr": _TAP_LR, "tap_steps": _TAP_ROUNDS * len(tasks), "tap_batch_size": _TAP_BATCH_SIZE,
            "tap_virtual_per_task": virtual_per_task, "tap_virtual_total": virtual_per_task * len(tasks),
            "tap_ce_before": before, "tap_ce_after": after, "tap_accuracy": accuracy,
        }

    def checkpoint(self) -> dict:
        if self.current_prompt is not None:
            raise RuntimeError("Finish the active HiDe-Prompt stage before checkpointing.")
        return {
            "version": 1,
            "stage_count": self.stage_count,
            "momentum": self.momentum,
            **{key: value.to("cpu", copy=True) for key, value in self.state_dict().items()},
            "token_moments": [vars(task.to("cpu", copy=True)) for task in self._token_moments],
        }

    @classmethod
    def from_state(cls, state: dict, *, hidden_size: int, length: int, vocab_size: int,
                   head_rank: int = 8, momentum: float = .1, device="cpu"):
        if state["version"] != 1 or state["momentum"] != momentum:
            raise ValueError("Incompatible HiDe-Prompt checkpoint.")
        model = cls(hidden_size, length, vocab_size, head_rank, momentum).to(device)
        stages = state["stage_count"]
        token_moments = state["token_moments"]
        if stages != len(token_moments):
            raise ValueError("HiDe-Prompt checkpoint has incomplete token moments.")
        model.prompts.resize_(stages, length, hidden_size)
        for values in (model.query_means, model.query_variances, model.reading_means, model.router_weight):
            values.resize_(stages, hidden_size)
        model.router_bias.resize_(stages)
        model.load_state_dict({key: state[key] for key in model.state_dict()})
        model._token_moments = [_TokenMoments(**task).to("cpu", copy=True) for task in token_moments]
        return model
