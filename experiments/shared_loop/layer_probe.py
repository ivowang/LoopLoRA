"""Tie-sensitive rank alarms are retained. Trace both paths independently at every Q and V."""
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F

from experiments.working_memory.integrity import tensor_hash
from experiments.working_memory.protocol import native_backend
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from looplora.training import Encoded, pack_examples
from . import probe
from .evaluate import restore
from .protocol import RANK, ROOT, digest, order, read, sources
from .sd_intervention import teacher_hidden
from .train import Learner

MODES = ("zero", "nonzero", "stress", "trained")
STRESS = 8


class Witness(ExitStack):
    """Reconstruct the lagged update using explicit products, independent of previous passed by the caller."""
    def __init__(self, layers, depth, size):
        super().__init__()
        self.names = sorted(layers)
        self.depth, self.size = depth, size
        self.rows, self.checks, self.seen = [], [], []
        self.total = 0
        self.history, self.values = {}, {}
        self.before, self.expected, self.observing = {}, {}, False
        self.physical, self.raw, self.captured = {}, {}, []
        for name, layer in layers.items():
            self.enter_context(patch.object(layer, "forward", partial(self._call, layer, name, layer.forward)))

    def begin(self, rows, indices, device):
        if len(rows) != len(indices) or not rows:
            raise ValueError("Missing prompt endpoints.")
        self._finish()
        self.rows.extend(rows)
        self.index = torch.tensor(indices, device=device)
        self.values = {n: [] for n in self.names}
        self.raw = {n: [] for n in self.names}

    def _call(self, layer, name, fn, x, previous):
        result, z = fn(x, previous)
        old = self.history.get(name)
        if (old is None) != (previous is None):
            raise ValueError("Previous input at the wrong pass.")
        expected = x @ layer.a.to(x.dtype).T
        update = expected @ layer.b0.to(x.dtype).T
        if old is not None:
            self.checks.append((old == previous).all())
            update = update + old @ layer.b1.to(x.dtype).T
        self.checks.extend([(expected == z).all(), (update == result).all()])
        if self.observing:
            if name in self.expected:
                raise ValueError("Missing Q/V output check.")
            physical = self.physical.pop(name)
            if physical.shape != x.shape:
                raise ValueError("Projection input layout changed.")
            self.checks.append((physical == x).all())
            self.raw[name].append(physical.reshape(-1, x.size(-1)).index_select(0, self.index))
            self.expected[name] = update
        self.total += z.numel() // z.size(-1)
        self.values[name].append(z.reshape(-1, z.size(-1)).index_select(0, self.index))
        self.history[name] = expected
        return result, z

    def _before(self, name, module, args, result):
        if name in self.before:
            raise ValueError("Concurrent Q/V call.")
        self.before[name] = result.clone()
        if args is not None:
            self.physical[name] = args[0]

    def _after(self, name, module, args, result):
        expected = self.before.pop(name) + self.expected.pop(name).to(result.dtype)
        self.checks.append((result == expected).all())

    def watch_native(self, targets):
        self.observing = True
        for t in targets:
            module = getattr(t.parent, t.attribute)
            self.enter_context(module.register_forward_hook(partial(self._before, t.name), prepend=True))
            self.enter_context(module.register_forward_hook(partial(self._after, t.name)))

    def _write(self, names, fn, xq, xv, q, v):
        for name, tensor in zip(names, (q, v), strict=True):
            self._before(name, None, None, tensor)
        result = fn(xq, xv, q, v)
        for name, tensor in zip(names, (q, v), strict=True):
            self._after(name, None, None, tensor)
        return result

    def _inkling(self, names, fn, x_q, x_k, x_v):
        self.physical[names[0]], self.physical[names[1]] = x_q, x_v
        return fn(x_q, x_k, x_v)

    def _ouro(self, names, module, args):
        self.physical[names[0]] = self.physical[names[1]] = args[0]

    def watch_served(self, pairs, model, family):
        self.observing = True
        for pair in pairs:
            names = tuple(pair.layers)
            block = model.model.layers[int(names[0].split(".")[1])]
            if family == "ouro":
                qkv = block.self_attn.qkv_proj
                self.enter_context(qkv.register_forward_pre_hook(partial(self._ouro, names)))
            else:
                attn = block.attn
                self.enter_context(patch.object(attn, "_project", partial(self._inkling, names, attn._project)))
            self.enter_context(patch.object(pair, "_add", partial(self._write, names, pair._add)))

    def _finish(self):
        if self.before or self.expected or self.physical:
            raise ValueError("Missing actual Q/V write-back.")
        if self.values:
            if any(len(v) != self.depth for v in self.values.values()):
                raise ValueError("Skipped Q/V calls.")
            self.seen.append(torch.stack([torch.stack(self.values[n], 1) for n in self.names], 1))
            if self.observing:
                self.captured.append(torch.stack([torch.stack(self.raw[n], 1) for n in self.names], 1).cpu())
        self.values, self.history = {}, {}

    def result(self):
        self._finish()
        if (sorted(self.rows) != list(range(self.size)) or not self.checks or not torch.stack(self.checks).all()):
            raise ValueError("Missing endpoint, or lag cache and explicit affine products differ.")
        return torch.cat(self.seen).cpu()[torch.tensor(self.rows).argsort()], self.total


def variants(state):
    entries = dict(probe.states(state, controls=True))
    source = entries["nonzero"]
    layers = {k: {n: t if n == "a" else STRESS*t for n, t in v.items()}
              for k, v in source["shared"]["layers"].items()}
    entries["stress"] = source | {"shared":source["shared"] | {"layers":layers}}
    return {key: entries[key] for key in MODES}


def pack(logits, witness, size, item):
    z, count = witness.result()
    if not torch.isfinite(logits).all() or not torch.isfinite(z).all() or logits.shape[0] != size:
        raise ValueError("Missing scores or non-finite readout.")
    factors = {name: {k: [tensor_hash(t), tensor_hash(t.bfloat16())] for k,t in layer.items()}
               for name, layer in item["shared"]["layers"].items()}
    raw = torch.cat(witness.captured)[torch.tensor(witness.rows).argsort()]
    return {"z": z, "x":raw, "logits": logits.float().cpu(), "checks": count, "factors":digest(factors)}


def paired_prompts(cfg, bench, tokenizer, decoded):
    ids = probe.prompts(cfg, bench, tokenizer)
    if digest(ids) != decoded["prompts"]:
        raise ValueError("Development panel mismatch.")
    # All interventions see the same suffix. Only the first prediction is used to compare directions.
    return list(zip(ids, decoded["records"]["trained"]["tokens"], strict=True))


@torch.no_grad()
def native(cfg, bench, state, meta, decoded):
    evidence = {}
    with native_backend(cfg, training=False) as (backend, _):
        learner = Learner(backend, cfg, "lag")
        pairs = paired_prompts(cfg, bench, backend.tokenizer, decoded)
        backend.model.eval()
        for key, item in variants(state).items():
            learner.restore(item)
            logits = []
            with Witness(learner.hooks.layers, cfg.train_depth, len(pairs)) as witness:
                witness.watch_native(backend.targets())
                for i, (p, tokens) in enumerate(pairs):
                    batch = pack_examples([Encoded(p+tokens[:-1], tokens[:-1])],
                                          backend.tokenizer.pad_token_id, cfg.device)
                    witness.begin([i], [len(p)-1], cfg.device)
                    with learner.hooks.bind(batch.attention):
                        hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                        logits.append(backend.project(hidden[0, -probe.LENGTH:])[0:1].clone())
            evidence[key] = pack(torch.cat(logits), witness, len(pairs), item)
        learner.hooks.remove()
    return evidence


def identify(lookup, witness, module, args, kwargs):
    ids, positions = kwargs["input_ids"], kwargs["positions"]
    seq, pos = torch.stack((ids, positions)).tolist()
    starts = [i for i, k in enumerate(pos) if k == 0]
    rows, indices = [], []
    for i, j in zip(starts, starts[1:] + [len(pos)], strict=True):
        rows.append(lookup[tuple(seq[i:j])])
        indices.append(j - probe.LENGTH)
    witness.begin(rows, indices, ids.device)


@torch.inference_mode()
def served(cfg, bench, state, meta, decoded):
    engine = engine_for(cfg, len(order(cfg, bench)))
    runner, worker = attach(engine, cfg, "lag", RANK)
    model = runner.get_model()
    pairs = paired_prompts(cfg, bench, engine.tokenizer, decoded)
    lookup = {tuple(p+tail[:-1]): i for i, (p, tail) in enumerate(pairs)}
    if len(lookup) != len(pairs):
        raise ValueError("Repeated input.")
    evidence = {}
    for key, item in variants(state).items():
        restore(engine, runner, worker, cfg, item, meta, None)
        with Witness(worker.layers, cfg.train_depth, len(pairs)) as witness:
            witness.watch_served(worker.pairs, model, cfg.model)
            hook = partial(identify, lookup, witness)
            with model.register_forward_pre_hook(hook, with_kwargs=True):
                hidden = teacher_hidden(engine, model, pairs)
            logits = model.compute_logits(hidden[::probe.LENGTH].contiguous())
        worker.check()
        evidence[key] = pack(logits, witness, len(pairs), item)
    return evidence


def _cosine(x, y):
    return float(F.cosine_similarity(x.flatten(), y.flatten(), dim=0))


def _change(x):
    return x - x.mean(-1, keepdim=True)


def compare(a, b):
    if set(a) != set(MODES) or set(a) != set(b):
        raise ValueError("Incomplete controlled replay.")
    out = {}
    for name in MODES:
        m, n = a[name], b[name]
        x, y = m["z"].float(), n["z"].float()
        h, v = m["logits"], n["logits"]
        if (x.ndim != 4 or x.shape != y.shape or h.shape != v.shape or m["checks"] != n["checks"]
                or not m["factors"] or m["factors"] != n["factors"]
                or min(m["checks"], n["checks"]) < x.shape[0]*x.shape[1]*x.shape[2]
                or any(not torch.isfinite(u).all() for u in (x, y, h, v))):
            raise ValueError("Mismatched native and packed layouts.")
        if (m["x"].shape != n["x"].shape or m["x"].shape[:-1] != x.shape[:-1]
                or not torch.isfinite(m["x"]).all() or not torch.isfinite(n["x"]).all()):
            raise ValueError("Different or invalid physical inputs.")
        raw = F.cosine_similarity(m["x"].float().permute(1, 2, 0, 3).flatten(2),
                                  n["x"].float().permute(1, 2, 0, 3).flatten(2), dim=-1)
        per = F.cosine_similarity(x.permute(1, 2, 0, 3).flatten(2), y.permute(1, 2, 0, 3).flatten(2), dim=-1)
        row = dict(z=_cosine(x, y), layers=per.tolist(), worst=float(per.min()),
                   input_layers=raw.tolist(), input_min=float(raw.min()),
                   checks=m["checks"], positions=len(h), vocabulary=h.shape[-1], factors=m["factors"],
                   base_rms=float(_change(h-v).square().mean().sqrt()))
        if name != "zero":
            u = _change(h-a["zero"]["logits"])
            w = _change(v-b["zero"]["logits"])
            row.update(response=_cosine(u, w), rms_native=float(u.square().mean().sqrt()),
                       rms_served=float(w.square().mean().sqrt()))
            def ranks(items):
                return {k: items[m]["logits"].argsort(dim=-1, descending=True, stable=True)[:, :10].tolist()
                        for k, m in (("zero", "zero"), ("nonzero", name))}
            row["rank_cosine"] = probe.direction_cosine(ranks(a), ranks(b))
        out[name] = row
    return out


def qualify(report):
    return (set(report) == set(MODES) and all(x["z"] >= .95 and x["worst"] >= .7 for x in report.values())
            and report["stress"]["rank_cosine"] >= .5 and report["stress"]["response"] >= .8
            and report["nonzero"]["response"] > 0. and report["trained"]["response"] > 0.)


def rank_only(record):
    return (not record["passed"] and record["first_token_rank_cosine"] is not None
            and record["first_token_rank_cosine"] < .5 and set(record["summary"]) == {"trained", "zero", "nonzero"}
            and all(x["outside_top10"] == 0 and x["top1"] >= .85*x["n"] and x["max_gap"] <= 1.
                    for x in record["summary"].values()))


def folder(model, bench):
    return ROOT / "preflight" / model / bench / "lag"


def binding(model, bench):
    base = folder(model, bench)
    return dict(raw=digest(read(base / "probe.json")), decode=digest(read(base / "decode.json")), scale=STRESS,
                code=sources("experiments/shared_loop/layer_probe.py", "experiments/shared_loop/sd_intervention.py"))


def collect(model, bench, side):
    cfg, path, state, meta, identity = probe.inputs(model, bench, "lag", True)
    decoded = read(path / "decode.json")
    if decoded["binding"] != identity or read(path / "probe.json")["binding"] != identity:
        raise ValueError("Stale input to the additional diagnostics.")
    records = {"served": served, "native": native}[side](cfg, bench, state, meta, decoded)
    file = path / f"witness-{side}.pt"
    torch.save(records, file)
    run.write_json(file.with_suffix(".json"), dict(binding=binding(model, bench), sha256=run.dataset_hash(file)))


def recompute(model, bench):
    base = folder(model, bench)
    record = binding(model, bench)
    hashes, evidence = {}, []
    for side in ("native", "served"):
        file = base / f"witness-{side}.pt"
        proof = read(file.with_suffix(".json"))
        if proof["binding"] != record or proof["sha256"] != run.dataset_hash(file):
            raise ValueError("Layer probe inputs have changed.")
        hashes[side] = proof["sha256"]
        evidence.append(torch.load(file, weights_only=True, map_location="cpu", mmap=True))
    stats = compare(*evidence)
    return dict(binding=record, hashes=hashes, metrics=stats, passed=qualify(stats))


def verify(model, bench):
    path = folder(model, bench) / "layer-probe.json"
    record = read(path)
    if (not record["passed"] or not qualify(record["metrics"]) or record["binding"] != binding(model, bench)
            or set(record["hashes"]) != {"native", "served"}):
        raise ValueError("Missing or invalid independent layer probe.")
    for side, sha in record["hashes"].items():
        if run.dataset_hash(path.parent / f"witness-{side}.pt") != sha:
            raise ValueError("Layer probe tensor hash mismatch.")
    return digest(record)


def perform(model, bench):
    record = recompute(model, bench)
    run.write_json(folder(model, bench) / "layer-probe.json", record)
    run.event("layer_probe", model=model, bench=bench, passed=record["passed"],
              metrics={k:{f:v for f,v in row.items() if not f.endswith("layers")} for k,row in record["metrics"].items()})
    if not record["passed"]:
        raise ValueError("Resolve the additional diagnostic independently before training.")
