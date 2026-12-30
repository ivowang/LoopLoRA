"""Rebuild the archived Q/V projections directly from safetensors and factors on CPU."""
import argparse
import hashlib
import os
from pathlib import Path

import torch

from .archive import DOCS, TAGS, emit_csv
from .training import RUNS, base, journal, read, require, sha
from .verified import assert_checked


SNAPSHOTS = {
    "ouro": ("model.safetensors", "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"),
    "inkling": ("model-00001-of-00001.safetensors",
                "7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0"),
}


def targets(model):
    require(model in SNAPSHOTS, "Unknown model")
    for i in (range(24) if model == "ouro" else range(6, 18)):
        for name, ink_name in (("q_proj", "wq_du"), ("v_proj", "wv_dv")):
            raw = (f"model.layers.{i}.self_attn.{name}.weight" if model == "ouro" else
                   f"model.llm.layers.{i}.attn.{ink_name}.weight")
            yield f"core.{i}.{name}", raw


def merged(weight, state, arm, count):
    """Use the original FP32 accumulation order and round once to the base dtype."""
    if arm == "inflora":
        require(len(state["updates"]) == count, "Wrong InfLoRA branch count")
        delta = torch.zeros_like(weight, dtype=torch.float32)
        for a, b in state["updates"]:
            torch.addmm(delta, b, a, out=delta)
    else:
        pair, = state["all"]["branches"]
        delta = pair["b"] @ pair["a"]
    require(delta.shape == weight.shape and delta.dtype == torch.float32, "Invalid delta")
    return (weight.float() + delta).to(weight.dtype)


def probe(work, tag, arm, n, source):
    folder = work / "recheck" / tag / arm / str(n)
    rec = read(folder / "summary.json")
    assert_checked(folder, rec)
    spec = rec["spec"]
    require((tag, arm, n) == (spec["tag"], spec["arm"], spec["budget"]), "Different checkpoint")
    step = spec["step"]
    root = base(work, tag, arm, False)
    if arm != "mixed":
        file = root.parent / str(n) / f"models/{step:06}.pt"
    elif tag == "ouro-crg":
        file = root / f"scaling-checkpoints-512k-20261216/factors/mixed/{step:04}.pt"
    else:
        file = journal(work, tag, arm, False) / f"models/{n}.pt"
    require(sha(file) == spec["model"], "Changed adapter file")
    params = torch.load(file, weights_only=True, map_location="cpu")
    names = dict(targets(tag.split("-")[0]))
    require(params.keys() == names.keys(), "Different Q/V coverage")
    h = hashlib.sha256()
    for key, name in names.items():
        w = merged(source.get_tensor(name), params[key], arm, TAGS[tag])
        h.update(key.encode())
        h.update(w.contiguous().view(torch.uint8).numpy().tobytes())
    cpu, original = h.hexdigest(), spec["projection"]
    require((original is None) == (arm == "mixed"), "Wrong source coverage")
    return dict(tag=tag, arm=arm, budget=n, matrices=len(names), adapter=spec["model"],
                original=original, local=rec["merged"], cpu=cpu, cpu_matches_local=cpu == rec["merged"],
                cpu_matches_original=cpu == original if original else None)


def audit(work):
    from safetensors import safe_open
    for model, (name, checksum) in SNAPSHOTS.items():
        file = work / "source" / model / name
        require(sha(file) == checksum, "Base model checksum")
        with safe_open(file, framework="pt", device="cpu") as source:
            for tag, arm in RUNS:
                if tag.startswith(model + "-"):
                    for n in (1000, 256000):
                        yield probe(work, tag, arm, n, source)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    work = Path(os.environ.get("WORK", Path.home() / "looplm-scaling"))
    emit_csv(DOCS / "replication/projections.csv", list(audit(work)), args.check)
