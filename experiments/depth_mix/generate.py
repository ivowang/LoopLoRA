"""Decode every dev prompt with a single, task-independent four-call schedule."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_adam import evaluate as ref
from experiments.loop_correction import deploy, evaluate as common
from . import policy as p


def root():
    return Path(os.environ["DEPTH_MIX_ROOT"])


def folder(k, label):
    return root() / "eval" / f"stage-{k}" / label


def driver():
    return digest({f.name: sha(f) for f in (Path(__file__), Path(p.__file__), p.HERE / "run.sh")})


def idle(engine):
    cfg = engine.vllm_config
    require(not cfg.cache_config.enable_prefix_caching and cfg.model_config.enforce_eager and
            not engine.has_unfinished_requests(), "Cannot switch weights with cached or pending requests")


def matrix_hash(layouts):
    h = hashlib.sha256()
    for lay in layouts:
        require(len(lay.layers) == 4 and lay.slots == (0, 2) and len(lay.widths) == 3, "Unexpected QKV")
        pieces = [w.split(lay.widths) for w in lay.layers]
        key = lay.base.split(lay.widths)[1]
        require(all(torch.equal(row[1], key) for row in pieces), "K changed")
        for slot, name in zip(lay.slots, lay.name, strict=True):
            deploy.hash_projection(h, name, [row[slot] for row in pieces])
    return h.hexdigest()


def delta(state, name, device):
    (a, b), = state[name]["updates"]
    return b.to(device) @ a.to(device)


class Adjacent:
    """Keep two BF16 fused QKV tables, one per validated endpoint, outside KV state."""
    @torch.inference_mode()
    def __init__(self, worker, states, hashes):
        self.layouts, self.states, self.hashes = worker.layouts, states, hashes
        require(worker.depth == 4 and len(states) == 2 and self.layouts, "Expected two four-call snapshots")
        self.tables = []
        for state, key in zip(states, hashes, strict=True):
            # "inflora" is deploy.fold's raw A/B list format for both legacy hosts.
            require(worker.load(state, "inflora") == key, "Wrong archived Q/V fold")
            require(all(all(w is lay.layers[0] for w in lay.layers) for lay in self.layouts),
                    "Expected the same LoRA at every call of one endpoint")
            self.tables.append([lay.layers[0] for lay in self.layouts])

    def blend(self, lay, f):
        # Do not interpolate A and B separately or interpolate already rounded BF16 weights.
        target = torch.nn.Parameter(lay.base.detach().clone(), requires_grad=False)
        for slot, name in zip(lay.slots, lay.name, strict=True):
            base = lay.base.split(lay.widths)[slot]
            a, b = (delta(state, name, base.device) for state in self.states)
            target.split(lay.widths)[slot].copy_(base.float() + ((1-f) * a + f * b))
        return target

    @torch.inference_mode()
    def apply(self, label):
        fractions = p.fractions(label)
        for j, lay in enumerate(self.layouts):
            require(lay.count == 0, "Incomplete calls before a weight change")
            lay.module.weight = lay.base
            if label in p.CONTROLS:
                lay.layers = [self.blend(lay, fractions[0])] * 4
            else:
                lay.layers = [self.tables[f][j] for f in fractions]
        key = matrix_hash(self.layouts)
        if label in (p.CURRENT, p.OLD):
            require(key == self.hashes[fractions[0]], "Endpoint hash mismatch")
        return key

    @torch.inference_mode()
    def verify(self, label, expected):
        for j, lay in enumerate(self.layouts):
            require(lay.count == 0 and lay.module.weight is lay.layers[-1], "Expected completed D4 calls")
            for w, f in zip(lay.layers, p.fractions(label), strict=True):
                source = lay.layers[0] if label in p.CONTROLS else self.tables[f][j]
                require(w is source, "Weights no longer follow the prescribed call order")
        require(matrix_hash(self.layouts) == expected, "Q/V changed during generation")


@contextmanager
def claim(out, key):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        path = out / "complete.json"
        if path.exists():
            doc = ref.read(path)
            require(doc["key"] == key and len(doc["receipt"]) == 10, "Mismatched completed job")
            yield False
        else:
            yield True


def finish(out, key, receipt):
    require(len(receipt) == 10, "Incomplete task panel")
    tmp = out / "complete.tmp"
    tmp.write_text(json.dumps(dict(key=key, receipt=receipt), sort_keys=True, allow_nan=False))
    tmp.replace(out / "complete.json")


def weights(k, key):
    path = Path(os.environ["LOOP_ADAM_ROOT"]) / p.ARM / f"stage-{k}.pt"
    require(sha(path) == key, "Snapshot replaced during run")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(len(state) == 48, "Expected all 24 Q/V pairs")
    for record in state.values():
        (a, b), = record["updates"]
        require(a.shape == (8, 2048) and b.shape == (2048, 8) and a.dtype == b.dtype == torch.float32
                and torch.isfinite(a).all() and torch.isfinite(b).all(), "Invalid LoRA factors")
    return state


def inputs():
    from experiments.inflora_scaling import evaluate as ev, protocol
    rec = p.reference()
    plan = protocol.plan(ref.TAG, ref.N)
    names = list(ev.settings(ref.TAG)[2])
    dev = ev.inputs(ref.TAG, "dev")
    decoder = ref.decoder_id(ref.decoder(ev))
    require(rec["arm"] == p.ARM and rec["driver"] == sha(ref.__file__) and
            rec["schedule"] == plan.key and rec["tasks"] == names and len(names) == len(dev) == 10 and
            digest(rec["decoder"]) == decoder, "Changed run, course or decoder")
    db = {(c["k"], c["position"]): c for c in rec["cells"]}
    require(len(db) == len(rec["cells"]) == 100, "Incomplete or duplicated archived matrix")
    for k in range(1, 11):
        info = ref.stage(Path(os.environ["LOOP_ADAM_ROOT"]) / p.ARM, plan, k)
        for i, rows in enumerate(dev, 1):
            c = db[k, i]
            require(len(rows) == len(c["pass"]) == 256 and c["task"] == names[i-1] and
                    c["model"] == info["weights"] and c["decoder"] == decoder and
                    c["projection_sha256"] == db[k, 1]["projection_sha256"] and
                    c["cap"] == ev.EVAL_TOKENS[c["task"]] and c["prompts"] == db[1, i]["prompts"] and
                    c["ids"] == digest([row["id"] for row in rows]), "Inconsistent source cell")
    return dev, db


def bundle(db, k, label):
    require((k, label) in p.jobs(), "Unscheduled stage and placement")
    anchors = [db[j, 1] for j in p.stages(k)]
    return dict(k=k, label=label, alpha=list(p.fractions(label)), anchors=list(p.stages(k)),
                model=[a["model"] for a in anchors], endpoints=[a["projection_sha256"] for a in anchors],
                decoder=anchors[0]["decoder"], reference=p.ORIGINAL, driver=driver())


def source(spec, c, rows):
    src = ref.source(p.ARM, spec["k"], digest(spec), c["task"], c["position"], c["cap"], rows,
                     spec["decoder"])
    return dict(src, kind="depth-mix", bundle=spec)


def audit(out, spec, c, rows, tok, folded):
    meta, items = common.verify_file(out, source(spec, c, rows), rows)
    require(meta["projection_sha256"] == folded and meta["driver"] == spec["driver"] and
            meta["prompts"] == c["prompts"] and meta["elapsed"] > 0, "Weight, prompt or driver mismatch")
    common.check_vllm(meta, items, rows, tok)
    scores = grade(c["task"], rows, items, meta["score"])
    require([s["cluster"] for s in scores] == list(range(256)) and
            all(s["value"] in (0, 100) for s in scores), "Duplicate prompts or partial credits")
    return meta, items, scores


def run_row(backend, worker, pair, db, dev, spec, out):
    k, label = spec["k"], spec["label"]
    engine = backend.engine.llm_engine
    idle(engine)
    folded = pair.apply(label)
    receipt = []
    fresh = False
    for i, rows in enumerate(dev, 1):
        c = db[k, i]
        task = c["task"]
        if not (out / f"{task}.json").exists():
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            items, extra = common.generate_vllm(backend, worker, rows, c["cap"])
            fresh = True
            extra.update(elapsed=time.monotonic()-start, projection_sha256=folded, driver=spec["driver"],
                         hardware=torch.cuda.get_device_name(), gpu=str(torch.cuda.get_device_properties(0).uuid),
                         torch=str(torch.__version__), peak=torch.cuda.max_memory_allocated())
            common.store_file(out, source(spec, c, rows), rows, items, extra)
        meta, _, scores = audit(out, spec, c, rows, backend.tokenizer, folded)
        receipt.append(sha(out / f"{task}.json"))
        record = dict(k=k, label=label, task=task, correct=sum(int(s["value"] == 100) for s in scores),
                      elapsed=round(meta["elapsed"], 2), projection=folded[:12])
        if label in (p.CURRENT, p.OLD):
            orig = db[k if label == p.CURRENT else k-1, i]
            record.update(exact=meta["rows_sha256"] == orig["rows_sha256"],
                          flips=sum((s["value"] == 100) != b for s, b in zip(scores, orig["pass"], strict=True)))
        print(json.dumps(record), flush=True)
    idle(engine)
    if fresh:
        pair.verify(label, folded)
    finish(out, digest(spec), receipt)


def run(check_only=False):
    from experiments.inflora_scaling import evaluate as ev
    dev, db = inputs()
    panel = p.jobs()
    if check_only:
        for k in range(1, 11):
            weights(k, db[k, 1]["model"])
        print("Verified 10 rank-8 LoRA checkpoints and 100 reference cells", db[1, 1]["decoder"])
        print(len(panel), "jobs", len(panel)*2560, "generations", driver())
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3") and
            os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and torch.cuda.device_count() == 1,
            "Use one GPU from 0-3")
    with common.engines(ref.TAG, "vllm", ev) as (backend, worker):
        last, pair = None, None
        for k, label in panel:
            spec = bundle(db, k, label)
            out = folder(k, label)
            with claim(out, digest(spec)) as acquired:
                if not acquired:
                    continue
                idle(backend.engine.llm_engine)
                if k != last:
                    pair = None
                    states = tuple(weights(j, key) for j, key in zip(spec["anchors"], spec["model"], strict=True))
                    pair = Adjacent(worker, states, spec["endpoints"])
                    last = k
                run_row(backend, worker, pair, db, dev, spec, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-only", action="store_true")
    run(**vars(cli.parse_args()))
