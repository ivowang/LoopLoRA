"""Post hoc rank sensitivity of U75 only. Do not change the 19-policy experiment."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.long_training_retention.catalog import digest, require, sha
from . import policy as p, generate as gen, evidence, records, spectrum, independent

LABEL = "U75-r8"


def root():
    return gen.root() / "rank-control"


def state_id(state):
    h = hashlib.sha256()
    for name, block in sorted(state.items()):
        h.update(name.encode())
        (a, b), = block["updates"]
        for x in (a, b):
            require(x.dtype == torch.float32 and x.isfinite().all(), "Invalid adapter")
            h.update(memoryview(x.contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


def fold_state(previous, current):
    require(previous.keys() == current.keys(), "Expected identical layers")
    state, stats = {}, dict(total=0., tail=0., from_current=0., relative_gap=1.)
    for name, old in sorted(previous.items()):
        new = current[name]
        a, b, values = spectrum.project(old, new, .75)
        require(values[7] > values[8], "Non-unique rank-8 truncation")
        pair = (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)))
        state[name] = dict(updates=[pair])
        stats["total"] += float(values @ values)
        stats["tail"] += float(values[8:] @ values[8:])
        stats["relative_gap"] = min(stats["relative_gap"], float((values[7]-values[8])/values[7]))
        # ||U75 - N||_F^2 via the small Gram matrices of 0.25*(O - N).
        left = .25*np.column_stack((old[1], -new[1])).astype(np.float64)
        right = np.vstack((old[0], new[0])).astype(np.float64)
        stats["from_current"] += float(((left.T @ left)*(right @ right.T)).sum())
    return state, stats


def bundle(db, k, key):
    require(k in range(2, 11) and records.check_hash(key), "Invalid supplementary stage")
    spec = gen.bundle(db, k, "U75")
    driver = digest([spec["driver"], sha(__file__), sha(spectrum.__file__), sha(p.HERE/"run_rank.sh")])
    return dict(spec, label=LABEL, driver=driver, rank=8, postprocess="best-rank-8", factor_hash=key)


def cpu_fold(f, state, previous, current):
    expected = hashlib.sha256()
    reference = hashlib.sha256()
    different, count, error = 0, 0, 0.
    for j in range(24):
        for name in ("q", "v"):
            target = f"core.{j}.{name}_proj"
            base = f.get_tensor(f"model.layers.{j}.self_attn.{name}_proj.weight")
            (a, b), = state[target]["updates"]
            approx = b @ a
            l, r = (torch.from_numpy(s[target][1]) @ torch.from_numpy(s[target][0]) for s in (previous,current))
            uniform = .25*l + .75*r
            error += (uniform-approx).square().sum(dtype=torch.float64).item()
            u = (base.float() + uniform).bfloat16()
            proj = (base.float() + approx).bfloat16()
            different += int((u != proj).sum())
            count += proj.numel()
            gen.deploy.hash_projection(expected, target, [proj]*4)
            gen.deploy.hash_projection(reference, target, [u]*4)
    return dict(fold=expected.hexdigest(), untruncated=reference.hexdigest(),
                bf16_different=different, bf16_total=count, error=error)


def prepare():
    from safetensors import safe_open
    _, db = gen.inputs()
    table = independent.load()["hashes"]
    model = Path(os.environ["LOOPLORA_OURO_SNAPSHOT"]) / "model.safetensors"
    require(sha(model) == p.reference()["decoder"]["base"]["weights"], "Wrong base weights")
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    receipts = []
    with safe_open(model, framework="pt", device="cpu") as f:
        for k, previous, current in spectrum.snapshots():
            state, stats = fold_state(previous, current)
            spec = bundle(db, k, state_id(state))
            folded = cpu_fold(f, state, previous, current)
            independent.match(table, k, "U75", folded["untruncated"])
            require(np.isclose(folded["error"], stats["tail"], rtol=1e-5, atol=1e-10) and
                    0 < folded["bf16_different"] < folded["bf16_total"], "Unexpected truncation error")
            dest = out / f"rank8-{k}.pt"
            if dest.is_file():
                require(state_id(torch.load(dest, map_location="cpu", weights_only=True)) == spec["factor_hash"],
                        "A different adapter exists")
            else:
                tmp = dest.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(dest)
            receipts.append(dict(spec=spec, stats=stats, cpu=folded))
            print(k, spec["factor_hash"][:12], folded["fold"][:12], "BF16 fraction",
                  folded["bf16_different"]/folded["bf16_total"], flush=True)
    records.save(out/"prepared.json", json.dumps(receipts, sort_keys=True, allow_nan=False).encode())


class Fixed:
    def __init__(self, worker, record):
        self.worker = worker
        self.record = record

    def apply(self, label):
        spec = self.record["spec"]
        path = root()/f'rank8-{spec["k"]}.pt'
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(label == LABEL and state_id(state) == spec["factor_hash"], "Wrong projected adapter")
        folded = self.worker.load(state, "inflora")
        require(folded == self.record["cpu"]["fold"], "CPU and GPU projected weights differ")
        return folded

    def verify(self, label, expected):
        require(label == LABEL and gen.matrix_hash(self.worker.layouts) == expected and
                all(lay.count == 0 and all(w is lay.module.weight for w in lay.layers)
                    for lay in self.worker.layouts), "Uniform weights changed")


def prepared(db):
    receipts = gen.ref.read(root()/"prepared.json")
    require([r["spec"]["k"] for r in receipts] == list(range(2, 11)), "Incomplete ranks")
    hashes = independent.load()["hashes"]
    for k, r in enumerate(receipts, 2):
        require(r["spec"] == bundle(db, k, r["spec"]["factor_hash"]), "Stale control")
        independent.match(hashes, k, "U75", r["cpu"]["untruncated"])
    return receipts


def generate():
    from experiments.inflora_scaling import evaluate as ev
    require(os.environ["CUDA_VISIBLE_DEVICES"] in ("0","1","2","3") and
            os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and torch.cuda.device_count() == 1,
            "Expected a single allocated GPU")
    dev, db = gen.inputs()
    todo = prepared(db)
    with gen.common.engines(gen.ref.TAG, "vllm", ev) as (backend, worker):
        for k in (2, 5, 8, 4, 7, 3, 10, 6, 9):
            record = todo[k-2]
            spec = record["spec"]
            out = root()/"eval"/f"stage-{k}"
            with gen.claim(out, digest(spec)) as use:
                if use:
                    gen.run_row(backend, worker, Fixed(worker, record), db, dev, spec, out)


def export():
    from transformers import AutoTokenizer
    dev, db = gen.inputs()
    tok = AutoTokenizer.from_pretrained(os.environ["LOOPLORA_OURO_SNAPSHOT"], trust_remote_code=True,
                                        local_files_only=True)
    rows = []
    for k, r in enumerate(prepared(db), 2):
        row = evidence.collect(k, LABEL, dev, db, tok, spec=r["spec"], out=root()/"eval"/f"stage-{k}")
        require(row["projection_sha256"] == r["cpu"]["fold"], "Mismatch against CPU reconstruction")
        rows.append(dict(row, stats=r["stats"], cpu=r["cpu"]))
    archive = dict(main=p.ORIGINAL, rows=rows, spectrum=sha(p.HERE/"records"/"singular.csv"))
    data = json.dumps(archive, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
    records.save(p.HERE/"records"/"rank8.json.gz", gzip.compress(data, mtime=0))
    print("Verified", len(rows)*2560, "additional answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","generate","evidence"))
    mode = parser.parse_args().mode
    {"prepare":prepare,"generate":generate,"evidence":export}[mode]()
