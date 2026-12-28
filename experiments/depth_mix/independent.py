"""CPU control using the original separate HF weights, independent of the fused vLLM code."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path

from experiments.long_training_retention.catalog import require, sha
from . import policy as p


def extend(hashers, name, base, old, new):
    """Specify the selected four BF16 matrices without using policy.fractions or deploy.fold."""
    import torch
    left = old[1].float() @ old[0].float()
    right = new[1].float() @ new[0].float()
    table = {}
    for key, n in (("O", 0), ("N", 4), ("U25", 1), ("U50", 2), ("U75", 3)):
        change = ((4 - n) * left + n * right) * 0.25
        w = (base.float() + change).bfloat16()
        table[key] = memoryview(w.contiguous().view(torch.uint8).numpy())
    for label, h in hashers.items():
        h.update(name.encode("ascii"))
        order = [label] * 4 if label.startswith("U") else list(label)
        require(len(order) == 4, "Expected four matrices")
        for depth, key in enumerate(order):
            h.update(bytes((depth,)))
            h.update(table[key])


def match(table, k, label, observed):
    require(table[f"{k}/{label}"] == observed, "Independent Q/V matrix hash mismatch")


def path():
    return Path(os.environ["DEPTH_MIX_ROOT"]) / "cpu-folds.json"


def source():
    return {"base": p.reference()["decoder"]["base"]["weights"], "reference": p.ORIGINAL,
            "implementation": sha(__file__)}


def load():
    result = json.loads(path().read_bytes())
    require(result["source"] == source(), "Stale independent checks")
    return result


def run():
    import torch
    from safetensors import safe_open
    require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "CPU only")
    root = Path(os.environ["LOOP_ADAM_ROOT"]) / p.ARM
    model = Path(os.environ["LOOPLORA_OURO_SNAPSHOT"]) / "model.safetensors"
    proof = dict(source=source(), hashes={})
    require(sha(model) == proof["source"]["base"], "Wrong original Ouro snapshot")
    arch = {c["k"]: c for c in p.reference()["cells"] if c["position"] == 1}
    previous = None
    with safe_open(model, framework="pt", device="cpu") as f:
        for k in range(1, 11):
            file = root / f"stage-{k}.pt"
            require(sha(file) == arch[k]["model"], "Wrong raw checkpoint")
            current = torch.load(file, map_location="cpu", weights_only=True)
            if k == 1:
                previous = current
            labels = ["NNNN"] if k == 1 else ["".join(s) for s in product("ON", repeat=4)]+["U25","U50","U75"]
            hashers = {s: hashlib.sha256() for s in labels}
            for layer, slot in product(range(24), ("q", "v")):
                base = f.get_tensor(f"model.layers.{layer}.self_attn.{slot}_proj.weight")
                name = f"core.{layer}.{slot}_proj"
                old, = previous[name]["updates"]
                new, = current[name]["updates"]
                extend(hashers, name, base, old, new)
            previous = current
            proof["hashes"].update({f"{k}/{s}": h.hexdigest() for s, h in hashers.items()})
            match(proof["hashes"], k, "NNNN", arch[k]["projection_sha256"])
            if k > 1:
                match(proof["hashes"], k, "OOOO", arch[k-1]["projection_sha256"])
            print("Independent CPU projections", k, len(hashers), flush=True)
    dest = path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(proof, sort_keys=True))
    tmp.replace(dest)


if __name__ == "__main__":
    run()
