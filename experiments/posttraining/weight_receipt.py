"""Reconstruct Ouro weights on CPU from the base file and FP32 adapters.

Use torch only for file IO. NumPy performs both folds and explicitly rounds to
BF16 after each. QKV hashes follow layer number, while the full parameter hash
uses the lexical order of vLLM named_parameters() after packing.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from .common import root, sha, verified_corpus
from .paired_probe import order
from .records import ARMS, read

MAIN = "seq-rl-128"
OTHER = "mixed-rl-128"
LAYERS = 24
WIDTH = 2048
RANK = 8
POINTS = ("start", *(f"{a}-{s:03d}" for a in ARMS for s in (64, 128, 192)))


def fold(base, a, b):
    """Add B @ A in FP32 to raw BF16 words, rounding ties to even."""
    result = np.empty_like(base)
    # Keep the temporary FP32 matrices small without splitting the rank-8 reduction.
    for i in range(0, len(base), 32):
        sl = slice(i, i + 32)
        w = (base[sl].astype("<u4") << 16).view("<f4")
        w += b[sl] @ a
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite folded weight")
        bits = w.view("<u4")
        result[sl] = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return result


def packed_layout(layers):
    """Map each packed name to exactly the source weights it consumes."""
    names = [
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.early_exit_gate.weight",
        "model.early_exit_gate.bias",
    ]
    layout = {name: (name,) for name in names}
    for i in range(layers):
        p = f"model.layers.{i}."
        for name in (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
            "mlp.down_proj",
            "self_attn.o_proj",
        ):
            key = p + name + ".weight"
            layout[key] = (key,)
        layout[p + "mlp.gate_up_proj.weight"] = tuple(
            p + f"mlp.{name}_proj.weight" for name in ("gate", "up")
        )
        layout[p + "self_attn.qkv_proj.weight"] = tuple(
            p + f"self_attn.{name}_proj.weight" for name in "qkv"
        )
    return layout


def checksums(source, warm, adapters, layers=LAYERS):
    layout = packed_layout(layers)
    if set(source) != {key for names in layout.values() for key in names}:
        raise ValueError("Unexpected Ouro parameter layout")
    if any(x.dtype != np.dtype("<u2") or not x.flags.c_contiguous for x in source.values()):
        raise ValueError("Expected contiguous little-endian BF16 weights")
    width = warm[0].shape[-1]
    hashes = {point: sha256() for point in ("start", *adapters)}
    # Retain only the folded projections needed by the full model probe.
    main = {}
    for i in range(layers):
        names = layout[f"model.layers.{i}.self_attn.qkv_proj.weight"]
        for name, j in zip(names, (0, None, 1), strict=True):
            raw = source[name]
            if raw.shape != (width, width):
                raise ValueError(f"Unexpected QKV shape for {name}")
            base = raw if j is None else fold(raw, warm[0][i, j], warm[1][i, j])
            hashes["start"].update(base)
            for point, (a, b) in adapters.items():
                value = base if j is None else fold(base, a[i, j], b[i, j])
                hashes[point].update(value)
                if point == MAIN:
                    main[name] = value
    full = {}
    if MAIN in adapters:
        digest = sha256()
        size = 0
        for key in sorted(layout):
            for name in layout[key]:
                x = main.get(name, source[name])
                digest.update(x)
                size += x.nbytes
        full = dict(
            parameters_sha=digest.hexdigest(), parameter_bytes=size, parameter_tensors=len(layout)
        )
    return {p: h.hexdigest() for p, h in hashes.items()}, full


def adapter(arm, step, model_sha, warm_sha):
    import torch

    folder = root() / "runs" / arm
    file = folder / f"step-{step:03d}.pt"
    cfg = read(folder / "config.json")
    row = read(folder / "steps" / f"{step:03d}.json")
    signature = cfg["arm"], cfg["model"], cfg["warm"]
    snapshot = row["arm"], row["step"], row["checkpoint"]
    if signature != (arm, model_sha, warm_sha) or snapshot != (arm, step, sha(file)):
        raise ValueError(f"Checkpoint source mismatch for {arm}-{step:03d}")
    if arm == "warm":
        completed = read(folder / "complete.json")
        if completed["signature"] != cfg or any(
            completed[k] != row[k] for k in ("checkpoint", "adapter")
        ):
            raise ValueError("Common adapter differs from completed warm run")
    state = torch.load(file, map_location="cpu", weights_only=True)
    if set(state) != {"a", "b"}:
        raise ValueError("Expected exactly two LoRA factors")
    a, b = (state[k].detach().contiguous().numpy() for k in ("a", "b"))
    if (
        a.shape != (LAYERS, 2, RANK, WIDTH)
        or b.shape != (LAYERS, 2, WIDTH, RANK)
        or any(x.dtype != np.dtype("<f4") or not np.isfinite(x).all() for x in (a, b))
    ):
        raise ValueError("Expected finite FP32 Q/V LoRA factors of rank 8")
    h = sha256(a)
    h.update(b)
    if h.hexdigest() != row["adapter"]:
        raise ValueError(f"Changed FP32 adapter for {arm}-{step:03d}")
    return (a, b), dict(checkpoint_sha=row["checkpoint"], adapter_sha=row["adapter"])


def rebuild(complete):
    import torch
    from safetensors import safe_open

    model_sha = verified_corpus()["base_weights"]
    warm, initial = adapter("warm", 96, model_sha, None)
    receipts = {"start": initial}
    adapters = {}
    for point in POINTS[1:]:
        arm, step = point.rsplit("-", 1)
        folder = root() / "runs" / arm
        if not (folder / f"step-{step}.pt").exists():
            if complete or (folder / "steps" / f"{step}.json").exists():
                raise FileNotFoundError(f"Missing checkpoint for {point}")
            continue
        adapters[point], receipts[point] = adapter(
            arm, int(step), model_sha, initial["checkpoint_sha"]
        )
    path = Path(os.environ["BASE_MODEL"]) / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        source = {}
        for name in sf.keys():
            x = sf.get_tensor(name)
            if x.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 in {name}")
            source[name] = x.view(torch.uint16).numpy()
        hashes, full = checksums(source, warm, adapters)
    if full and (full["parameter_tensors"], full["parameter_bytes"]) != (197, 2_869_305_346):
        raise ValueError("Incorrect packed Ouro model size")
    return {
        point: dict(
            point=point,
            base_sha=model_sha,
            warm_sha=initial["checkpoint_sha"],
            **receipts[point],
            qkv_layers=LAYERS,
            qkv_bytes=LAYERS * 3 * WIDTH * WIDTH * 2,
            qkv_sha=h,
            **(full if point == MAIN else {}),
        )
        for point, h in hashes.items()
    }


def verify_probes(rows, complete):
    for row in rows.values():
        row.update(arc_probes=0, parameter_probes=0, paired_probes=0)
    if MAIN in rows and OTHER in rows:
        actions = (
            "fresh",
            "repeat",
            "reload",
            "other_without_draw",
            "back_without_draw",
            "other",
            "back_after_draw",
            "repeat_after_draw",
        )
        for suffix in ("", "-g0", "-g3"):
            path = root() / "diagnostics" / f"arc-history{suffix}.json"
            # The preliminary probe only checked QKV and may be absent in a new run.
            if not suffix and not path.exists():
                continue
            history = read(path)
            if [r["action"] for r in history] != list(actions):
                raise ValueError(f"Incomplete ARC probe {path.name}")
            if suffix or "parameters" in history[0]:
                if history[0].get("parameters") != rows[MAIN]["parameters_sha"]:
                    raise ValueError(f"Full parameter mismatch in {path.name}")
                rows[MAIN]["parameter_probes"] += 1
            for record in history:
                point = OTHER if record["action"].startswith("other") else MAIN
                if record["point"] != point or record["qkv"] != rows[point]["qkv_sha"]:
                    raise ValueError(f"QKV mismatch for {point} in {path.name}")
            for point in (MAIN, OTHER):
                rows[point]["arc_probes"] += 1
    for part in ("early", "end"):
        for direction in ("forward", "reverse"):
            folder = root() / f"paired-{part}-{direction}"
            for j, point in enumerate(order(part, direction), start=1):
                path = folder / (point + ".json")
                if not complete and not path.exists():
                    continue
                meta = read(path)
                if (
                    (meta["part"], meta["direction"], meta["position"], meta["point"])
                    != (part, direction, j, point)
                    or point not in rows
                    or meta["qkv"] != rows[point]["qkv_sha"]
                ):
                    raise ValueError(f"QKV or source mismatch for {point} in {folder.name}")
                rows[point]["paired_probes"] += 1


def run(complete=False):
    rows = rebuild(complete)
    verify_probes(rows, complete)
    result = list(rows.values())
    if complete:
        from .report import emit

        if set(rows) != set(POINTS) or any(r["paired_probes"] != 2 for r in result):
            raise ValueError("Incomplete paired receipts")
        emit("folded-weights", result)
    for row in result:
        print(
            row["point"], row["qkv_sha"], "ARC", row["arc_probes"], "paired", row["paired_probes"]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--complete", action="store_true", help="Require every paired probe and emit the table"
    )
    run(**vars(parser.parse_args()))
