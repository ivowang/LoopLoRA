"""Uniform Q/V controls from frozen pre-merge factors. CPU reproducible."""

from copy import deepcopy
import hashlib
from math import isfinite, sqrt

from safetensors import safe_open
import torch

from experiments.inflora_scaling.evaluate import projection_key
from experiments.peft_replication.protocol import check
from . import archive, BUDGETS
from .intervention import modules, installed


def same_pair(old, new):
    """The dev rows differ. Training snapshots, their order and card must match."""
    p, q = old.spec, new.spec
    keys = ("k", "step", "model", "factors", "training_record", "projection")
    x, y = p["checkpoints"], q["checkpoints"]
    check(
        p["budget"] in BUDGETS
        and p["budget"] == q["budget"]
        and p["device_uuid"] == q["device_uuid"]
        and len(x) == len(y) == 2
        and [i["k"] for i in x] == [2, 3]
        and all(i["step"] == p["budget"] * i["k"] // 160 for i in x)
        and all(a[k] == b[k] for a, b in zip(x, y, strict=True) for k in keys),
        "Different training transition",
    )


def product(w, state):
    pairs = state["all"]["branches"]
    check(len(pairs) == 1, "Expected one LoRA branch")
    a, b = pairs[0]["a"], pairs[0]["b"]
    check(
        a.shape == (8, w.size(1))
        and b.shape == (w.size(0), 8)
        and a.dtype == b.dtype == torch.float32
        and a.device == b.device == w.device,
        "Bad shape, precision or device",
    )
    return b @ a


def interpolate(w, x, y, t):
    check(
        type(t) is int
        and 0 <= t <= 8
        and x.dtype == y.dtype == torch.float32
        and w.dtype == torch.bfloat16
        and w.shape == x.shape == y.shape,
        "Invalid interpolation",
    )
    return (w.float() + ((1 - t / 8) * x + (t / 8) * y)).to(w.dtype)


def moments(a, b, m):
    u = b.float() - a.float()
    v = m.float() - a.float()
    return tuple(
        float((x * y).sum(dtype=torch.float64)) for x, y in ((u, u), (u, v), (v, v))
    )


def effect(den, inner, size):
    check(
        den > 0 and size >= 0 and all(map(isfinite, (den, inner, size))),
        "Invalid norms",
    )
    s = inner / den
    check(size / den - s * s >= -1.0e-8, "Invalid squared residual")
    return dict(
        projected=s,
        off_axis=sqrt(max(size / den - s * s, 0.0)),
        relative_norm=sqrt(size / den),
    )


@torch.inference_mode()
def grid(source, n, pair):
    """Build the grid from the identical frozen checkpoint and verify both ends."""
    x, y = (archive.weights(source, n, r) for r in pair)
    weights = [{} for _ in range(9)]
    sums = [[0.0, 0.0, 0.0] for _ in range(9)]
    fingerprints = [hashlib.sha256() for _ in range(9)]
    check(torch.get_float32_matmul_precision() == "highest", "Require FP32 products")
    with safe_open(
        source / "ouro/model.safetensors", framework="pt", device="cpu"
    ) as f:
        for i in range(24):
            for part in ("q_proj", "v_proj"):
                name = f"core.{i}.{part}"
                base = f.get_tensor(f"model.layers.{i}.self_attn.{part}.weight")
                v2, v3 = (product(base, v[name]) for v in (x, y))
                row = [interpolate(base, v2, v3, t) for t in range(9)]
                for t, m in enumerate(row):
                    weights[t][name] = m
                    h = fingerprints[t]
                    h.update(name.encode())
                    h.update(m.view(torch.uint8).contiguous().numpy().tobytes())
                    for j, z in enumerate(moments(row[0], row[8], m)):
                        sums[t][j] += z
    check(weights[0].keys() == x.keys() == y.keys(), "Incomplete factors")
    # Canonicalize only diagnostics. FP64 reductions may differ at the last
    # digit across thread counts. Projection hashes cover every BF16 bit.
    meta = [
        dict(
            t=t,
            projection=h.hexdigest(),
            **{key: round(z, 11) for key, z in effect(*sums[t]).items()},
        )
        for t, h in enumerate(fingerprints)
    ]
    check(
        [meta[t]["projection"] for t in (0, 8)] == [r["projection"] for r in pair],
        "Interpolated endpoints do not match archived native Q/V hashes",
    )
    check(
        len({r["projection"] for r in meta}) == 9, "Duplicate interpolated projection"
    )
    return weights, meta


@torch.inference_mode()
def on_card(backend, weights, expected):
    arm = deepcopy(modules(backend))
    with installed(backend, arm):
        targets = list(backend.targets())
        check(len(targets) == len(weights) == 48, "Invalid Q/V count")
        for dst, t in zip(arm, targets, strict=True):
            w = weights[t.name]
            check(
                w.dtype == dst.weight.dtype and w.shape == dst.weight.shape,
                "Uniform Q/V format",
            )
            dst.weight.copy_(w)
        check(
            projection_key(backend, None, True) == expected, "Device Q/V hash changed"
        )
    return arm
