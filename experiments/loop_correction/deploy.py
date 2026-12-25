"""Materialize shared or per-call Q/V once per stage in both generation backends."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from experiments.long_training_retention.catalog import Run, prefix, read_csv, require, sha, digest
from .prefix import root


def expected_stages(method, count):
    if method == "mixed":
        return [count]
    if method == "base":
        return [0]
    return list(range(1, count+1))


def decode_keys(count, panel):
    if panel == "readouts":
        yield from ((k, k) for k in range(1, count))
        yield from ((count, j) for j in range(1, count+1))
    elif panel == "matrix":
        yield from ((k, j) for k in range(1, count+1) for j in range(1, count+1))
    elif panel == "entry":
        yield from ((k-1, k) for k in range(1, count+1))
    elif panel == "final":
        yield from ((count, j) for j in range(1, count+1))
    else:
        raise ValueError(panel)


def mixed_checkpoint(source, tag, n):
    refs = read_csv(source/"experiments"/"inflora_scaling"/"controls"/(tag+".csv"))
    rows = [r for r in refs if int(r["budget"]) == n]
    hashes = {r["model"] for r in rows}
    require(len(rows) == (8 if tag.endswith("trace") else 10) and len(hashes) == 1,
            "Missing mixed control")
    if tag == "ouro-crg":
        step = int(rows[0]["step"])
        name = f"scaling-checkpoints-512k-20261216/factors/mixed/{step:04}.pt"
    else:
        folder = "replication-ouro-native-20261218" if tag == "ouro-trace" else "replication-20261217"
        name = f"{folder}/training/{tag}/mixed/models/{n}.pt"
    return name, hashes.pop()


@lru_cache(maxsize=2)
def reference(method, tag, n):
    from experiments.inflora_scaling.protocol import REPO
    if method == "mixed":
        name, key = mixed_checkpoint(REPO, tag, n)
        path = root()/"controls"/name
        require(sha(path) == key, "Wrong mixed checkpoint")
        return torch.load(path, weights_only=True, map_location="cpu"), None, dict(model=key)
    return Run(method, tag, n).verified(REPO, root()/"controls")


def checkpoint(method, tag, n, k):
    from experiments.ouro_crg_full_sft.common import read
    from experiments.inflora_scaling.protocol import settings, plan
    count = len(settings(tag)[2])
    require(k in expected_stages(method, count), "Unsupported stage")
    if method == "base":
        return None, "base"
    if method in ("fisher", "inflora", "mixed"):
        state, shapes, proof = reference(method, tag, n)
        if shapes is None:
            return state, proof["model"]
        return prefix(state, shapes[k-1]), proof["hashes"][k-1]
    require(method in ("ours", "shared", "plain"), "Unknown method")
    folder = root()/method/tag/str(n)
    cfg = read(folder/"manifest.json")
    meta = read(folder/f"stage-{k}.json")
    model = folder/f"stage-{k}.pt"
    require(cfg["tag"] == tag and cfg["budget"] == n and cfg["method"] == method and
            cfg["schedule"] == plan(tag, n).key and meta["stage"] == k and
            meta["signature"] == digest(cfg) and sha(model) == meta["weights"], "Stale model")
    return torch.load(model, weights_only=True, map_location="cpu"), meta["weights"]


def manifest(state, method, keys, depth):
    if method == "base":
        return
    if method in ("ours", "plain", "shared"):
        require(keys == state["keys"] and set(keys) == state["factors"].keys(), "Mismatched target order")
        c = state["c"]
        require(c.shape[:2] == (len(keys), depth) and torch.isfinite(c).all() and
                c.mean(1).abs().max() < 1e-6, "Invalid depth contrasts")
    else:
        require(set(keys) == state.keys(), "Mismatched baseline targets")


@torch.no_grad()
def fold(weight, state, name, method, depth):
    """Use identical FP32 factor products and exactly one cast after adding W0."""
    if method == "base":
        return [weight]*depth
    device = weight.device
    if method in ("ours", "plain", "shared"):
        branch, = state["factors"][name]["all"]["branches"]
        a, b = branch["a"].to(device), branch["b"].to(device)
        c = state["c"][state["keys"].index(name)].to(device)
        if c.shape != (depth, a.shape[0]):
            raise ValueError("Incompatible coefficients")
        return [(weight.float() + (b*(1.+cd)) @ a).to(weight.dtype) for cd in c]
    if method in ("mixed", "fisher"):
        branches = state[name]["all"]["branches"]
        b = torch.cat([x["b"] for x in branches], 1).to(device)
        a = torch.cat([x["a"] for x in branches], 0).to(device)
        delta = b @ a
    elif method == "inflora":
        delta = torch.zeros_like(weight, dtype=torch.float32)
        for a, b in state[name]["updates"]:
            delta.addmm_(b.to(device), a.to(device))
    else:
        raise ValueError(method)
    return [(weight.float() + delta).to(weight.dtype)] * depth


def hash_projection(h, name, tensors):
    h.update(name.encode())
    for i, w in enumerate(tensors):
        h.update(bytes([i]))
        h.update(memoryview(w.detach().contiguous().view(torch.uint8).cpu().numpy()))


class Projection(nn.Module):
    def __init__(self, backend, base, bundle):
        super().__init__()
        self.backend, self.bias, self.bundle = backend, base.bias, bundle

    @property
    def weight(self):
        step = self.backend.step
        if not 1 <= step <= len(self.bundle):
            raise ValueError("Pass index out of range")
        return self.bundle[step-1]

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


@contextmanager
def install_native(backend, state, method, depth):
    targets = list(backend.targets())
    manifest(state, method, [t.name for t in targets], depth)
    h = hashlib.sha256()
    old = []
    try:
        for target in targets:
            original = getattr(target.parent, target.attribute)
            old.append((target, original, original.weight._version))
            bundle = fold(original.weight, state, target.name, method, depth)
            hash_projection(h, target.name, bundle)
            setattr(target.parent, target.attribute, Projection(backend, original, bundle).eval())
        yield h.hexdigest()
    finally:
        for target, original, version in old:
            setattr(target.parent, target.attribute, original)
            require(original.weight._version == version, "Changed base weight")


class Layout:
    """TP1 eager attention. Select the matching fused weight before each call."""
    def __init__(self, index, attn, module, widths, model):
        self.name = [f"core.{index}.{p}_proj" for p in ("q", "v")]
        self.module, self.base, self.widths = module, module.weight, widths
        self.slots = (0, 2 if model == "ouro" else 5)
        self.key, self.pos = ("current_ut", 2) if model == "ouro" else ("pass_idx", 6)
        self.handle = attn.register_forward_pre_hook(self.enter, with_kwargs=True)
        self.count = 0

    def enter(self, module, args, kwargs):
        i = kwargs[self.key] if self.key in kwargs else args[self.pos]
        if i != self.count % len(self.layers):
            raise ValueError("Out-of-order loop during eager decoding")
        self.module.weight = self.layers[i]
        self.count += 1

    def load(self, state, method, depth, h):
        self.count = 0
        self.module.weight = self.base
        self.layers = []
        if method == "base":
            self.layers = [self.base]*depth
        else:
            unique = depth if method in ("ours", "plain", "shared") else 1
            layers = [nn.Parameter(self.base.detach().clone(), requires_grad=False) for _ in range(unique)]
            for slot, name in zip(self.slots, self.name, strict=True):
                original = self.base.split(self.widths)[slot]
                weights = fold(original, state, name, method, depth)
                for j, dst in enumerate(layers):
                    dst.split(self.widths)[slot].copy_(weights[j])
            self.layers = layers if unique > 1 else layers*depth
        for slot, name in zip(self.slots, self.name, strict=True):
            hash_projection(h, name, [row.split(self.widths)[slot] for row in self.layers])


class Worker:
    def __init__(self, layouts, depth):
        self.layouts, self.depth = layouts, depth

    @classmethod
    def from_engine(cls, engine, model, depth):
        runner = engine.engine.llm_engine.model_executor.driver_worker.worker.model_runner.get_model()
        if model == "ouro":
            ids = range(len(runner.model.layers))
            require(runner.model.total_ut_steps == depth == 4, "Ouro depth mismatch")
        else:
            ids = runner.text_config.loop_core_layers
            require(runner.text_config.num_loop_passes == depth == 3, "Inkling depth mismatch")
        layers = []
        for i in ids:
            layer = runner.model.layers[i]
            if model == "ouro":
                a = layer.self_attn
                layers.append(Layout(i, a, a.qkv_proj, (a.q_size, a.kv_size, a.kv_size), model))
            else:
                a = layer.attn
                layers.append(Layout(i, a, a.qkvr, tuple(a.split_sizes), model))
        return cls(layers, depth)

    @torch.inference_mode()
    def load(self, state, method):
        manifest(state, method, [name for lay in self.layouts for name in lay.name], self.depth)
        h = hashlib.sha256()
        for lay in self.layouts:
            lay.load(state, method, self.depth, h)
        return h.hexdigest()

    def check(self):
        values = {lay.count for lay in self.layouts}
        if len(values) != 1 or not min(values) or min(values) % self.depth:
            raise RuntimeError(f"Incomplete Q/V passes: {values}")
        for lay in self.layouts:
            lay.count = 0
        return min(values) // self.depth
