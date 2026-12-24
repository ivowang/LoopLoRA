"""Localize every large-gap or out-of-top-ten position without altering the original alarm."""
from functools import partial

import torch
import torch.nn.functional as F

from experiments.working_memory.integrity import training_weights
from experiments.working_memory.protocol import native_backend
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from looplora.training import Encoded, pack_examples
from . import probe
from .evaluate import restore
from .layer_probe import Witness, pack
from .protocol import RANK, ROOT, digest, order, read, sources, treatment
from .sd_intervention import teacher_hidden
from .train import Learner


def locations(record):
    alerts = []
    for key, records in record["records"].items():
        for i, row in enumerate(records):
            if len(row["tokens"]) != probe.LENGTH:
                raise ValueError("Incomplete score vector.")
            for j, (t, rank, gap) in enumerate(zip(row["tokens"], row["top"], row["gaps"], strict=True)):
                if gap > 1. or t not in rank:
                    alerts.append((key, i, j))
    return alerts


def replay(prompt, tokens, j):
    if len(tokens) != probe.LENGTH or not 0 <= j < probe.LENGTH:
        raise ValueError("Bad input position.")
    return prompt + tokens[:j]


def ranking(vector, token):
    if vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError("Non-finite or missing logits.")
    top = vector.argsort(descending=True, stable=True)
    return dict(top=top[:10].tolist(), rank=int((top == token).nonzero().item())+1,
                gap=float(vector.max()-vector[token]))


def conditions(item):
    for key, zero in (("actual", ()), ("current_only", ("b1",)), ("host_only", ("b0", "b1"))):
        layers = {k: {n: torch.zeros_like(t) if n in zero else t for n, t in v.items()}
                  for k, v in item["shared"]["layers"].items()}
        yield key, item | {"shared":item["shared"] | {"layers":layers}}


def select(pairs, alerts, decoded, label):
    indexes, endpoints = [], []
    for key, i, j in alerts:
        if key == label:
            tokens = decoded["records"][key]["tokens"][i]
            indexes.append((i, j))
            endpoints.append((replay(pairs[i], tokens, j), [tokens[j]]))
    return indexes, endpoints


def cache_start(witness, module, args, kwargs):
    witness.begin([len(witness.rows)], [0], kwargs["positions"].device)


def extract(lookup, witness, module, args, kwargs):
    ids, positions = torch.stack((kwargs["input_ids"], kwargs["positions"])).tolist()
    starts = [i for i, t in enumerate(positions) if t == 0]
    rows, take = [], []
    for a, b in zip(starts, starts[1:]+[len(ids)], strict=True):
        rows.append(lookup[tuple(ids[a:b])])
        take.append(b-1)
    witness.begin(rows, take, kwargs["positions"].device)


@torch.inference_mode()
def served(cfg, bench, arm, state, meta, decoded, alerts):
    engine = engine_for(cfg, len(order(cfg, bench)))
    t = treatment(arm)
    runner, worker = attach(engine, cfg, t.kind, RANK)
    model = runner.get_model()
    prompts = probe.prompts(cfg, bench, engine.tokenizer)
    if digest(prompts) != decoded["prompts"]:
        raise ValueError("Stale prompt set.")
    evidence = {}
    for key, item in probe.states(state, controls=arm=="lag"):
        locations, pairs = select(prompts, alerts, decoded, key)
        if not pairs:
            continue
        lookup = {tuple(p): i for i, (p, _) in enumerate(pairs)}
        if len(lookup) != len(pairs):
            raise ValueError("Repeated forced prefix.")
        evidence[key] = dict(positions=locations)
        restore(engine, runner, worker, cfg, item, meta, t.host)
        with Witness(worker.layers, cfg.train_depth, 0) as w:
            w.watch_served(worker.pairs, model, cfg.model)
            with model.register_forward_pre_hook(partial(cache_start, w), with_kwargs=True):
                sampling = engine.sampling_params(temperature=0., max_tokens=probe.LENGTH, ignore_eos=True,
                                                  detokenize=False, logprobs=10)
                out = engine.engine.generate([{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False)
            calls = worker.check()
            w.size = calls["forwards"]
            _, checks = w.result()
        rows = [list(x.outputs[0].token_ids) for x in out]
        if ([o.prompt_token_ids for o in out] != prompts or rows != decoded["records"][key]["tokens"]
                or calls != decoded["records"][key]["calls"]
                or checks != calls["tokens"] * calls["projections"] * cfg.train_depth):
            raise ValueError("The cached replay changed the initial greedy record or skipped calls.")
        cached = []
        for i, j in locations:
            probs = out[i].outputs[0].logprobs[j]
            order10 = sorted(probs, key=lambda k: (-probs[k].logprob, k))[:10]
            if order10 != decoded["records"][key]["ranks"][i][j]:
                raise ValueError("Cached response ranks differ from the first probe.")
            cached.append(dict(top=order10, logprobs=[float(probs[k].logprob) for k in order10]))
        evidence[key]["cached"] = dict(checks=checks, calls=calls, tokens=digest(rows), selected=cached)
        for mode, variant in conditions(item):
            restore(engine, runner, worker, cfg, variant, meta, t.host)
            with Witness(worker.layers, cfg.train_depth, len(pairs)) as w:
                w.watch_served(worker.pairs, model, cfg.model)
                with model.register_forward_pre_hook(partial(extract, lookup, w), with_kwargs=True):
                    hidden = teacher_hidden(engine, model, pairs)
                logits = model.compute_logits(hidden)
            worker.check()
            evidence[key][mode] = pack(logits, w, len(pairs), variant)
    return evidence


@torch.no_grad()
def native(cfg, bench, arm, state, meta, decoded, alerts):
    evidence = {}
    with native_backend(cfg, training=False) as (backend, _):
        learner = Learner(backend, cfg, arm)
        prompts = probe.prompts(cfg, bench, backend.tokenizer)
        if digest(prompts) != decoded["prompts"]:
            raise ValueError("Stale HF prompts.")
        backend.model.eval()
        for key, item in probe.states(state, controls=arm=="lag"):
            positions, pairs = select(prompts, alerts, decoded, key)
            if not pairs:
                continue
            evidence[key] = dict(positions=positions)
            for mode, variant in conditions(item):
                learner.restore(variant)
                if training_weights(learner.bank) != meta["folded_qv"]:
                    raise ValueError("Different host during the gap test.")
                if learner.bank:
                    learner.bank.set_folded(True)
                logits = []
                replayed = []
                with Witness(learner.hooks.layers, cfg.train_depth, len(pairs)) as w:
                    w.watch_native(backend.targets())
                    for k, (p, _) in enumerate(pairs):
                        batch = pack_examples([Encoded(p, [])], backend.tokenizer.pad_token_id, cfg.device)
                        w.begin([k], [len(p)-1], cfg.device)
                        with learner.hooks.bind(batch.attention):
                            hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                            logits.append(backend.project(hidden[0, -1:]))
                evidence[key][mode] = pack(torch.cat(logits), w, len(pairs), variant)
                if mode == "actual":
                    for i, j in positions:
                        tokens = decoded["records"][key]["tokens"][i]
                        p = prompts[i]
                        example = Encoded(p+tokens[:-1], tokens[:-1])
                        batch = pack_examples([example], backend.tokenizer.pad_token_id, cfg.device)
                        with learner.hooks.bind(batch.attention):
                            hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                            full = backend.project(hidden[0, -probe.LENGTH:])[j]
                            replayed.append(ranking(full.float(), tokens[j]))
                    evidence[key]["raw"] = replayed
        learner.hooks.remove()
    return evidence


def base(model, bench, arm):
    return ROOT / "preflight" / model / bench / arm


def bind(folder):
    return dict(raw=digest(read(folder/"probe.json")), decode=digest(read(folder/"decode.json")),
                sources=sources("experiments/shared_loop/gap_probe.py", "experiments/shared_loop/layer_probe.py",
                                "experiments/shared_loop/sd_intervention.py"))


def collect(model, bench, arm, side):
    cfg, path, state, meta, identity = probe.inputs(model, bench, arm, True)
    decoded, report = read(path / "decode.json"), read(path / "probe.json")
    if (decoded["binding"] != identity or report["binding"] != identity
            or digest(decoded) != report["decode_sha256"]
            or any([r["tokens"] for r in rows] != decoded["records"][key]["tokens"]
                   for key, rows in report["records"].items())):
        raise ValueError("Stale raw evidence.")
    alerts = locations(report)
    if not alerts:
        raise ValueError("Not a gap case.")
    record = {"served": served, "native": native}[side](cfg, bench, arm, state, meta, decoded, alerts)
    file = path / f"gap-{side}.pt"
    torch.save(record, file)
    run.write_json(file.with_suffix(".json"), dict(binding=bind(path), sha256=run.dataset_hash(file)))


def similarity(x, y):
    return F.cosine_similarity(x.float(), y.float(), dim=-1).tolist()


def recompute(model, bench, arm):
    root = base(model, bench, arm)
    report = read(root / "probe.json")
    decoded = read(root / "decode.json")
    binding = bind(root)
    evidence, hashes = {}, {}
    for side in ("native", "served"):
        path = root / f"gap-{side}.pt"
        info = read(path.with_suffix(".json"))
        if info["binding"] != binding or info["sha256"] != run.dataset_hash(path):
            raise ValueError("Gap receipts changed.")
        hashes[side] = info["sha256"]
        evidence[side] = torch.load(path, weights_only=True, map_location="cpu")
    rows = []
    for key, i, j in locations(report):
        a, b = (evidence[s][key] for s in ("native", "served"))
        k = a["positions"].index((i,j))
        baseline = report["records"][key][i]
        token = baseline["tokens"][j]
        raw = a["raw"][k]
        if (a["positions"] != b["positions"] or b["cached"]["tokens"] != digest(decoded["records"][key]["tokens"])
                or raw["top"] != baseline["top"][j] or abs(raw["gap"] - baseline["gaps"][j]) > 1e-5):
            raise ValueError("Raw maximum-gap mismatch.")
        result = dict(mode=key, row=i, position=j, token=token, raw=raw, cached=b["cached"]["selected"][k],
                      cached_checks=b["cached"]["checks"], cached_calls=b["cached"]["calls"])
        for mode in ("actual", "current_only", "host_only"):
            h, v = a[mode], b[mode]
            if h["checks"] != v["checks"] or not h["checks"] or h["factors"] != v["factors"]:
                raise ValueError("Different adapter, sequence or Q/V exposure.")
            u, w = h["logits"][k], v["logits"][k]
            cols = result["cached"]["top"]
            result[mode] = dict(native=ranking(u, token), served=ranking(w, token), checks=h["checks"],
                                native_logprobs=u.log_softmax(0)[cols].tolist(),
                                served_logprobs=w.log_softmax(0)[cols].tolist(),
                                input_cos=similarity(h["x"][k], v["x"][k]),
                                z_cos=similarity(h["z"][k], v["z"][k]),
                                rms=float((u-w).square().mean().sqrt()))
        rows.append(result)
    if not rows:
        raise ValueError("No outlier to audit.")
    return dict(binding=binding, hashes=hashes, rows=rows)
