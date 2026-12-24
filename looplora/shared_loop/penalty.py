"""Temporary, factorized history cost for a single shared-loop training stage."""

import math

import torch
from torch import Tensor, nn

from looplora.training import AdapterBank


def _stack(objects, attr):
    return torch.stack([getattr(obj, attr) for obj in objects])


def _inner_products(now, lag, like, *, entry=False):
    """Return [||T0||², <T0,T1>, ||T1||²] per projection from (A, B) pairs.

    The Gram matrices are rank by rank. Their off-diagonal blocks include
    every host/host, host/module and current/previous interaction.
    """
    if not now:
        return torch.zeros_like(like)
    cut = sum(a.size(1) for a, _ in now)
    a = torch.cat([a for a, _ in now + lag], dim=1)
    b = torch.cat([b for _, b in now + lag], dim=2)
    if entry:
        # Opposite host and module maps can have a tiny but positive joint
        # energy. Accumulate the fixed denominator once in higher precision.
        a, b = a.double(), b.double()
    gram = (b.mT @ b) * (a @ a.mT)
    return torch.stack([block.sum((1, 2)) for block in
                        (gram[:, :cut, :cut], gram[:, :cut, cut:], gram[:, cut:, cut:])], dim=1).to(like)


class _Group:
    """One batch of projections with matching widths and ranks."""

    def __init__(self, names, layers, hosts, kind, moments, zero):
        self.names = names
        self.layers = [layers[k] for k in names] if layers else []
        self.hosts = [hosts[k] for k in names] if hosts else []
        self.kind = kind
        self.raw = torch.stack([moments[k] for k in names]).to(zero)
        self.amplitudes = ()
        past = []
        if kind == "inflora":
            # The active InfLoRA input is frozen too. Its output factor alone
            # moves, while a shared module can move even at host rank zero.
            self.outputs = ()
            if self.hosts[0].active_rank:
                self.input = _stack(self.hosts, "input_factor").to(zero)
                self.outputs = tuple(h.output_factor for h in self.hosts)
            # Committed input/output pairs live on CPU. Transfer the batched
            # factors only for the entry energy. They cancel exactly from J.
            if self.hosts[0].updates:
                a = torch.stack([torch.cat([a for a, _ in h.updates]) for h in self.hosts]).to(zero)
                b = torch.stack([torch.cat([b for _, b in h.updates], dim=1) for h in self.hosts]).to(zero)
                past.append((a, b))
        elif kind == "sd_lora":
            branches = [p.branches for p in self.hosts]
            self.amplitudes = tuple(b.c for b in branches[0][:-1])
            if self.amplitudes:
                self.old_a = torch.stack([torch.cat([b.a for b in parts[:-1]]) for parts in branches])
                self.old_b = torch.stack([torch.cat([b.b for b in parts[:-1]], dim=1) for parts in branches])
                self.index = torch.tensor([i for i, b in enumerate(branches[0][:-1])
                                           for _ in range(b.a.size(0))], device=zero.device)
                self.c0 = torch.cat(self.amplitudes)
                past.append(self._old_directions(self.c0))

        # All stacks are independent storage, taken under no_grad at entry.
        self.entry = self._live()
        now, lag = self._split(self.entry)
        energies = _inner_products(past + now, lag, self.raw, entry=True)
        g00, g01, g11 = self.raw.unbind(1)
        ridge = .0005 * (g00 + g11)
        self.weights = torch.stack((g00 + ridge, 2 * g01, g11 + ridge), dim=1)
        self.denominator = (self.weights[:, 0] * energies[:, 0] + self.weights[:, 2] * energies[:, 2])
        valid = self.denominator > 0
        self.weights = (self.weights * valid[:, None]) / self.denominator.masked_fill(~valid, 1)[:, None]

    def _old_directions(self, c):
        return self.old_a, self.old_b * c.index_select(0, self.index)

    def _live(self):
        factors = []
        if self.kind == "inflora":
            if self.outputs:
                factors.append((self.input, torch.stack(self.outputs)))
        elif self.hosts:
            active = [p.branches[-1] for p in self.hosts]
            a, b = _stack(active, "a"), _stack(active, "b")
            if self.kind == "sd_lora":
                # Batched equivalent of sd_lora._direction_norm. Preserve the
                # native FP64 norm and its gradient, then scale in factor dtype.
                ad, bd = a.double(), b.double()
                sq = ((bd.mT @ bd) * (ad @ ad.mT)).sum((1, 2))
                norm = sq.clamp_min(torch.finfo(a.dtype).tiny).sqrt().to(a)
                b = b * (active[0].c / norm)[:, None, None]
            factors.append((a, b))
        if self.layers:
            a = _stack(self.layers, "a")
            factors.extend([(a, _stack(self.layers, "b0")), (a, _stack(self.layers, "b1"))])
        return factors

    def _split(self, pairs):
        return (pairs[:-1], pairs[-1:]) if self.layers else (pairs, [])

    def contributions(self):
        # Expand BA - B' A' as (B-B') A' + B (A-A'). This keeps arbitrarily
        # small displacements visible and gives exactly zero at stage entry.
        now, lag = self._split(list(zip(self._live(), self.entry, strict=True)))
        current, previous = [], []
        if self.amplitudes:
            current.append(self._old_directions(torch.cat(self.amplitudes) - self.c0))
        for pairs, result in ((now, current), (lag, previous)):
            for (a, b), (a0, b0) in pairs:
                result.append((a0, b - b0))
                if a is not a0:  # The frozen InfLoRA input is shared with the snapshot.
                    result.append((a - a0, b))
        return self.weights * _inner_products(current, previous, self.raw)


class Penalty:
    """Snapshot after start_task. Call once per effective update, before applying lambda."""

    @torch.no_grad()
    def __init__(self, layers: dict[str, nn.Module], bank: AdapterBank | None,
                 moments: dict[str, Tensor], mode: str = "joint"):
        if mode not in {"joint", "block", "free"}:
            raise ValueError(f"Unknown history mode: {mode}")
        hosts = bank.layers if bank else {}
        if layers and hosts and layers.keys() != hosts.keys():
            raise ValueError("The host and shared module must cover identical projections.")
        names = (layers or hosts).keys()
        if moments and (moments.keys() != names or any(g.shape != (3,) for g in moments.values())):
            raise ValueError("History requires three moments for every projection.")
        if layers:
            self.zero = next(iter(layers.values())).a.new_zeros(())
        elif hosts:
            anchor = next(p for h in hosts.values() for p in h.parameters() if p.requires_grad)
            self.zero = anchor.new_zeros(())
        else:
            self.zero = torch.zeros(())
        self.mode = mode
        self.projections = len(names)
        self.groups = []
        self.denominators = {}
        self.active = 0
        kind = bank.method.adapter if bank else None
        if kind not in {None, "lora", "sd_lora", "inflora"}:
            raise ValueError(f"Unsupported history host: {kind}")
        if hosts and kind != "inflora":
            hosts = {k: h.parts["all"] for k, h in hosts.items()}
        if kind == "sd_lora":
            # Sharing spans *all* Q and V projections, including different
            # output widths, and is required even in stage one and Free.
            first = next(iter(hosts.values())).branches
            for name, part in hosts.items():
                if len(first) != len(part.branches) or any(
                        ref.c is not branch.c for ref, branch in zip(first, part.branches, strict=True)):
                    raise ValueError(f"Expected globally shared SD-LoRA amplitudes in {name}.")
        if not moments or mode == "free":
            return

        groups = {}
        for name in names:
            key = (layers[name].a.shape, layers[name].b0.shape) if layers else ()
            if hosts:
                h = hosts[name]
                if kind == "inflora":
                    key += (h.base.weight.shape, h.active_rank, sum(a.size(0) for a, _ in h.updates))
                else:
                    key += (h.out_features, h.in_features, tuple(b.a.size(0) for b in h.branches))
            groups.setdefault(key, []).append(name)

        with torch.autocast(self.zero.device.type, enabled=False):
            self.groups = [_Group(keys, layers, hosts, kind, moments, self.zero) for keys in groups.values()]
        # One host read per stage, including validation and the skipped-layer report.
        rows = torch.cat([torch.column_stack((g.raw, g.denominator)) for g in self.groups]).tolist()
        ordered = (k for g in self.groups for k in g.names)
        for name, (x, y, z, m) in zip(ordered, rows, strict=True):
            if not all(map(math.isfinite, (x, y, z))) or min(x, z) < 0 or y * y > x * z * (1 + 1e-6):
                raise ValueError(f"Expected finite, positive semidefinite history for {name}.")
            if not math.isfinite(m) or m < 0:
                raise FloatingPointError(f"Invalid entry energy for {name}: {m}")
            self.denominators[name] = m
            self.active += int(m > 0)

    def _terms(self):
        with torch.autocast(self.zero.device.type, enabled=False):
            return torch.cat([group.contributions() for group in self.groups])

    def __call__(self) -> Tensor:
        if not self.active:
            return self.zero
        now, cross, lag = self._terms().unbind(1)
        loss = now + lag
        if self.mode == "joint":
            loss = loss + cross
        return loss.sum() / self.active

    @torch.no_grad()
    def diagnostics(self) -> dict:
        positive = [m for m in self.denominators.values() if m > 0]
        skipped = [k for k, m in self.denominators.items() if m == 0]
        now = cross = lag = 0.
        if self.active:
            now, cross, lag = (self._terms().sum(0) / self.active).tolist()
        block = now + lag
        joint = block + cross
        return {"mode": self.mode, "projections": self.projections, "active": self.active,
                "skipped": len(skipped), "zero_denominators": skipped,
                "min_denominator": min(positive, default=None), "max_denominator": max(positive, default=None),
                "now": now, "lag": lag, "cross": cross, "block": block, "joint": joint,
                "penalty": joint if self.mode == "joint" else block}
