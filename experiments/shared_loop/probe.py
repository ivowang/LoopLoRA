"""Compare the actual vLLM greedy choices to HF on identical prefixes, including disagreements."""
from pathlib import Path
import statistics

import torch

from experiments.working_memory.integrity import training_weights
from experiments.working_memory.protocol import native_backend
from experiments.working_memory.train import checkpoint
from looplora import run
from looplora.shared_loop.vllm import attach, engine_for
from looplora.training import Encoded, pack_examples, prompt_ids
from . import panel
from .evaluate import evaluation_sources, restore
from .protocol import RANK, digest, order, read, recipe, reference, signature, sources, treatment
from .train import Learner

LENGTH = 8


def states(state, *, controls):
    if controls:
        rng = torch.Generator().manual_seed(517)
        for label in ("zero", "nonzero"):
            variants = {}
            for k, layer in state["shared"]["layers"].items():
                factors = {}
                for name, tensor in layer.items():
                    # Use a fixed, independent set. Keep A the same across the intervention.
                    std = {"a": tensor.shape[-1]**-.5, "b0": .003, "b1": .025}[name]
                    sample = torch.randn(tensor.shape, generator=rng)*std
                    factors[name] = sample if name == "a" or label == "nonzero" else torch.zeros_like(tensor)
                variants[k] = factors
            rng.manual_seed(517)
            yield label, {"shared": state["shared"] | {"layers": variants}, "bank": state["bank"]}
    yield "trained", state


def prefix_readout(logits, tokens):
    if len(tokens) != LENGTH or logits.shape[0] != LENGTH or not torch.isfinite(logits).all():
        raise ValueError("Incomplete probe or non-finite logits.")
    logits = logits.float()
    top = logits.argsort(dim=-1, descending=True, stable=True)[:, :10]
    picked = logits[range(LENGTH), tokens]
    return {"tokens": tokens, "top": top.tolist(), "gaps": (logits.amax(-1)-picked).tolist()}


def checks(records):
    probes = [(t, rank, gap) for r in records
              for t, rank, gap in zip(r["tokens"], r["top"], r["gaps"], strict=True)]
    top1 = sum(t == rank[0] for t, rank, _ in probes)
    top10 = sum(t in rank for t, rank, _ in probes)
    return dict(n=len(probes), top1=top1, top10=top10, outside_top10=len(probes)-top10,
                max_gap=max(r[-1] for r in probes), mean_gap=statistics.mean(r[-1] for r in probes))


def prompts(cfg, bench, tokenizer):
    chosen = []
    for task in reference(cfg.model, bench, cfg.method)[0]["order"]:
        candidates = panel.rows(cfg, bench, task)
        prefix = [prompt_ids(tokenizer, row["prompt"], cfg.max_length-192) for row in candidates]
        p = sorted(prefix, key=len)
        if len(p) < 8:
            raise ValueError("Insufficient tuning prompts.")
        chosen.extend(p[round(i*(len(p)-1)/7)] for i in range(8))
    return chosen


def inputs(model, bench, arm, dev):
    cfg = recipe(model, bench, arm, dev=dev)
    path = Path(cfg.run_dir)
    seal = signature(cfg, bench, arm)
    stage = len(order(cfg, bench))
    state, meta = checkpoint(path, stage, seal)
    identity = dict(checkpoint=meta["sha256"], training=seal, inference=evaluation_sources(),
                    probe=sources("experiments/shared_loop/probe.py", "experiments/shared_loop/panel.py"),
                    panel=run.dataset_hash(panel.PANEL / f"{bench}.json"))
    return cfg, path, state, meta, identity


def reload_check(engine, runner, worker, cfg, state, meta, ids, host):
    """A → B → A with real checkpoints. Also record duplicate and singleton requests."""
    a, first = checkpoint(Path(cfg.run_dir), 1, meta["signature"])
    examples = [ids[0], ids[7], ids[-1], ids[0]]

    def generate(batch):
        results = engine._completions(batch, LENGTH)
        worker.check()
        return [(list(r.token_ids), r.finish_reason) for r in results]

    full = generate(examples)
    restore(engine, runner, worker, cfg, a, first, host)
    other = generate(examples)
    restore(engine, runner, worker, cfg, state, meta, host)
    replay = generate(examples)
    single = generate(examples[:1])
    if full != replay or full[0] != full[-1]:
        raise RuntimeError("Failed A/B/A probe or duplicate consistency.")
    return dict(original=full, alternate=other, replay=replay, single=single,
                single_match=single[0] == full[0], first_sha256=first["sha256"])


@torch.inference_mode()
def decode(model, bench, arm, dev):
    cfg, path, state, meta, identity = inputs(model, bench, arm, dev)
    t = treatment(arm)
    engine = engine_for(cfg, len(order(cfg, bench)))
    runner, worker = attach(engine, cfg, t.kind, RANK)
    ids = prompts(cfg, bench, engine.tokenizer)
    records = {}
    for label, variant in states(state, controls=dev and arm == "lag"):
        restore(engine, runner, worker, cfg, variant, meta, t.host)
        sampling = engine.sampling_params(temperature=0., max_tokens=LENGTH, ignore_eos=True,
                                          detokenize=False, logprobs=10)
        out = engine.engine.generate([{"prompt_token_ids": p} for p in ids], sampling, use_tqdm=False)
        if [o.prompt_token_ids for o in out] != ids:
            raise ValueError("Reordered development prompts.")
        tokens = [list(o.outputs[0].token_ids) for o in out]
        ranks = [[sorted(row, key=lambda k: (-row[k].logprob, k))[:10]
                  for row in o.outputs[0].logprobs] for o in out]
        if any(len(x) != LENGTH for x in tokens):
            raise ValueError("Short fixed-depth generation.")
        records[label] = dict(tokens=tokens, ranks=ranks, calls=worker.check())
    reload = reload_check(engine, runner, worker, cfg, state, meta, ids, t.host) if dev else None
    run.write_json(path / "decode.json", dict(binding=identity, prompts=digest(ids), records=records, reload=reload))


def _direction(ranks):
    out = {}
    for mode, sign in (("zero", -1), ("nonzero", 1)):
        for i, row in enumerate(ranks[mode]):
            for j, token in enumerate(row, 1):
                out[i, token] = out.get((i, token), 0.) + sign/j
    return out


def direction_cosine(a, b):
    u, v = _direction(a), _direction(b)
    norm = (sum(x*x for x in u.values()) * sum(x*x for x in v.values()))**.5
    return sum(x*v.get(k, 0.) for k, x in u.items()) / max(norm, 1e-12)


@torch.no_grad()
def native(model, bench, arm, dev):
    cfg, path, state, meta, identity = inputs(model, bench, arm, dev)
    decoded = read(path / "decode.json")
    if decoded["binding"] != identity:
        raise ValueError("Different controls between engines.")
    summaries, cases, ranks = {}, {}, {}
    with native_backend(cfg, training=False) as (backend, _):
        learner = Learner(backend, cfg, arm)
        ids = prompts(cfg, bench, backend.tokenizer)
        if digest(ids) != decoded["prompts"]:
            raise ValueError("Different HF and vLLM prompts.")
        for name, variant in states(state, controls=dev and arm == "lag"):
            learner.restore(variant)
            if training_weights(learner.bank) != meta["folded_qv"]:
                raise ValueError("Native host changed at probe.")
            if learner.bank:
                learner.bank.set_folded(True)
            backend.model.eval()
            records = []
            pairs = list(zip(ids, decoded["records"][name]["tokens"], strict=True))
            for p, tokens in pairs:
                batch = pack_examples([Encoded(p+tokens[:-1], tokens[:-1])], backend.tokenizer.pad_token_id, cfg.device)
                with learner.hooks.bind(batch.attention):
                    hidden = backend.hidden(batch.ids, batch.attention, cfg.train_depth)
                    records.append(prefix_readout(backend.project(hidden[0, -LENGTH:]), tokens))
            ranks[name] = [r["top"][0] for r in records]
            summaries[name] = checks(records)
            cases[name] = records
        learner.hooks.remove()
    cosine = None
    if "zero" in ranks:
        other = {name: [r[0] for r in item["ranks"]] for name, item in decoded["records"].items()}
        cosine = direction_cosine(ranks, other)
    acceptable = ((cosine is None or cosine >= .5) and
                  all(s["outside_top10"] == 0 and s["top1"] >= .85*s["n"] and s["max_gap"] <= 1.
                      for s in summaries.values()))
    result = dict(binding=identity, summary=summaries, records=cases, first_token_rank_cosine=cosine,
                  decode_sha256=digest(decoded), passed=acceptable)
    run.write_json(path / "probe.json", result)
    run.event("probe", stats=summaries, cosine=cosine, passed=acceptable)
    if not acceptable:
        raise ValueError("Cross-engine difference requires review. See probe.json.")
