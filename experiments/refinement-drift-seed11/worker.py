"""Causal teacher forcing of multiple readouts on the archived CL trajectories."""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
from importlib import import_module
import json
import os
from pathlib import Path
from time import monotonic
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import torch

from looplora import prompt_runtime, prompt_train, run, training
from looplora.adapters import Basis
from looplora.inkling import InklingBackend
from looplora.vllm_backend import length_sorted_batches, projection_state

from . import measure
from .protocol import (BENCHMARKS, DEPTH, HERE, PROMPTS, ROOT, archive, batches,
                       checked, checkpoint, config, digest, jobs, read)

BUDGET = {"ouro": 8192, "inkling": 6144}
CHUNK = {"ouro": 192, "inkling": 64}
CACHE = ROOT.parent / "trace-native-ce-seed11/performance/inkling-single"


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), sort_keys=True, allow_nan=False), flush=True)


class Panel:
    """Batch in descending length. Use identical text, order and group sizes across all arms."""

    def __init__(self, prompts, answers, eos, budget):
        self.eos = eos
        self.lengths = [len(a) - int(e) for a, e in zip(answers, eos, strict=True)]
        source = [training.Encoded(p + a, a) for p, a in zip(prompts, answers, strict=True)]
        offsets = np.cumsum([0] + [len(a) for a in answers])
        self.batches = []
        self.size = int(offsets[-1])
        for group in batches([len(s.ids) + 32 for s in source], budget, 64):
            # The last instruction state predicts the first answer token, including for soft prompts.
            states, dest = [], []
            for j, i in enumerate(group):
                first = len(prompts[i]) - 1
                states.extend((j, first + t) for t in range(len(answers[i])))
                dest.extend(range(offsets[i], offsets[i + 1]))
            batch_idx, token_idx = torch.tensor(states).T.contiguous()
            self.batches.append((group, [source[i] for i in group], batch_idx, token_idx, torch.tensor(dest)))


def inkling_readouts(backend, batch, prefix):
    """Share the first two passes, re-running all native post-loop layers on pass two."""
    text = backend.model.model
    end = backend.core_end
    if (backend.core_start, end, len(text.layers), backend.native_depth) != (6, 18, 24, 3):
        raise ValueError("Unexpected recurrent core.")
    second = []
    tail_args = []

    def capture(layer, args, output):
        if backend.step == 2:
            if layer.is_block_boundary:
                raise ValueError("Expected the core to end within a residual block.")
            second.append((output, args[1]))

    def remember(layer, args, kwargs):
        if kwargs.get("cache") is not None or len(args) != 2:
            raise ValueError("Expected a cache-free native post-loop readout.")
        tail_args.append((layer, kwargs))

    handles = [text.layers[end - 1].register_forward_hook(capture)]
    handles += [layer.register_forward_pre_hook(remember, with_kwargs=True) for layer in text.layers[end:]]
    try:
        final, = native(backend, batch, (3,), prefix)
    finally:
        for handle in handles:
            handle.remove()
    if len(second) != 1 or len(tail_args) != 6:
        raise ValueError("Missing native Inkling layer calls.")
    hidden, blocks = second[0]
    for layer, kwargs in tail_args:
        updated = layer(hidden, blocks, **kwargs)
        if layer.is_block_boundary:
            blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
        hidden = updated
    read = text.norm(text.final_input(blocks, hidden)[0]).to(final)
    return read, final


def native(backend, batch, depths, prefix):
    if prefix is None:
        return backend.hidden_at_depths(batch.ids, batch.attention, depths)
    return prompt_runtime.prefix_readouts(backend, batch, prefix, depths)


@torch.inference_mode()
def forward(backend, plan, depths, prefixes, *, verify=False):
    head = backend.model.lm_head
    device = head.weight.device
    result = head.weight.new_empty((plan.size, len(depths), head.in_features))
    for n, (group, items, rows, positions, dest) in enumerate(plan.batches):
        batch = training.pack_examples(items, backend.tokenizer.pad_token_id, device)
        prefix = None if prefixes is None else prefixes[group]
        if isinstance(backend, InklingBackend) and depths == (2, 3):
            states = inkling_readouts(backend, batch, prefix)
        else:
            states = native(backend, batch, depths, prefix)
        if verify and n == 0:
            with ExitStack() as reference:
                if isinstance(backend, InklingBackend):
                    for layer in backend.model.model.layers:
                        bias = layer.self_attn.relative_position_bias
                        reference.enter_context(patch.object(bias, "forward", type(bias).forward.__get__(bias)))
                for depth, actual in zip(depths, states, strict=True):
                    ref, = native(backend, batch, (depth,), prefix)
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        rows = rows.to(device)
        positions = positions.to(device) + (0 if prefix is None else prefix.shape[1])
        result[dest.to(device)] = torch.stack([h[rows, positions] for h in states], dim=1)
        del states
    return result


@torch.inference_mode()
def compare(backend, plan, old, new, old_bank, new_bank, chunk):
    """Use each endpoint's own head, including HiDe's changing TAP and Inkling softcap."""
    values = []
    if old.shape != new.shape or old.size(0) != plan.size:
        raise ValueError("Mismatched answer positions.")
    for a, b in zip(old.split(chunk), new.split(chunk), strict=True):
        logits_a = prompt_train.project(backend, old_bank, a)
        logits_b = prompt_train.project(backend, new_bank, b)
        div = measure.divergences(logits_a, logits_b)
        values.append(torch.stack(list(div.values())))
        del logits_a, logits_b
    arrays = dict(zip(div, torch.cat(values, -1).cpu().numpy(), strict=True))
    checks = measure.validate(arrays)
    return checks, measure.by_question(arrays, plan.lengths, plan.eos)


class Checkpoints:
    """The reference vLLM fold starts from pristine base weights at every stage."""

    def __init__(self, backend):
        self.backend = backend
        self.targets = {t.name: getattr(t.parent, t.attribute).weight for t in backend.targets()}
        self.base = {name: p.detach().clone() for name, p in self.targets.items()}

    @torch.inference_mode()
    def reset(self):
        for key, weight in self.targets.items():
            weight.copy_(self.base[key])

    @torch.inference_mode()
    def restore(self, record, stage, expected):
        path, source_sha = checkpoint(record, stage)
        if source_sha != expected:
            raise ValueError("Archive changed since input verification.")
        checked(path, source_sha)
        cfg = config(record)
        if "training" in record["config"]:
            self.reset()
            config_path = path.parent / "config.json"
            if read(config_path) != record["config"]:
                raise ValueError("Changed prompt configuration.")
            pc = prompt_runtime.load_prompt_config(config_path)
            started = read(path.parent / "started.json")
            identity = {k: started[k] for k in ("config", "model_revision", "manifest_sha256", "source_sha256")}
            state = prompt_train.read_checkpoint(path, stage, identity)
            head = self.backend.model.lm_head
            bank = prompt_train.bank_for(pc, head.in_features, head.out_features, state=state["bank"],
                                         device=head.weight.device).eval()
            prompt_train.verify_bank_stage(pc, bank, stage)
            return bank
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["done"] != stage or set(state["bank"]) != self.targets.keys():
            raise ValueError(f"Incorrect projection manifest at {path}")
        method = training.METHODS[cfg.method]
        basis = Basis(method.basis, cfg.train_depth, cfg.half_life, cfg.continuation)
        for key, weight in self.targets.items():
            merged, extra = projection_state(self.base[key], state["bank"][key], method, basis, cfg.train_depth)
            if any(x is not None for x in extra):
                raise ValueError("Unexpected per-depth correction.")
            weight.copy_(merged)
        return None


@torch.inference_mode()
def prompt_inputs(bank, candidate, cfg, cell):
    """Reproduce route selection in the original vLLM request groups, before length sorting answers."""
    if bank is None:
        return None, None
    features = candidate["features"]
    device = next(bank.buffers()).device
    routes = None if "route_counts" not in cell else torch.empty(len(features), dtype=torch.long, device=device)
    out = None
    for indices in length_sorted_batches(candidate["token_ids"], cfg.eval_batch):
        query = features[indices].to(device)
        if routes is not None:
            routes[indices] = bank.route(query)
        prefix = bank(query)
        if out is None:
            out = prefix.new_empty(len(features), *prefix.shape[1:])
        out[indices] = prefix
    if routes is not None:
        if torch.bincount(routes, minlength=bank.stage_count).tolist() != cell["route_counts"]:
            raise ValueError("HiDe-Prompt routes differ from the generation archive.")
        routes = routes.cpu().numpy()
    return out, routes


def split_shift(shift):
    """The validated Triton shift has a 65,535-row y-grid limit. Tile independent examples."""
    def tiled(source, width, *, backward):
        size = 65535 // (source.shape[1] * source.shape[2])
        if size >= len(source):
            return shift(source, width, backward=backward)
        return torch.cat([shift(part, width, backward=backward) for part in source.split(size)])
    return tiled


@contextmanager
def runtime(model):
    torch.manual_seed(11)
    torch.set_float32_matmul_precision("highest")
    cfg = config(archive(model, "trace", "lora")[1])
    if model == "ouro":
        yield run.load_backend(model, "cuda", torch.bfloat16, cache_dir=cfg.cache_dir), {}
        return
    packed = import_module("experiments.trace-native-ce-seed11.packed_training")
    work = CACHE / "relative-01"
    receipt = read(work / "receipt.json")
    proof = run.dataset_hash(work / "receipt.json")
    packed.relative_runtime.verify_control(receipt, proof)
    backend, evidence = packed.storage.load_packed(
        packed.BASE.MODEL_SNAPSHOT, CACHE, "cuda", torch.bfloat16, checkpointing=True)
    record = {"preflight_sha256": proof, "weights": evidence}
    bias = packed.relative_runtime.bias
    with (packed.relative_runtime.activate(backend, receipt, record),
          patch.object(bias, "shift", split_shift(bias.shift))):
        yield backend, record
    packed.relative_runtime.verify_binding(record, proof)


def cell_base(directory, identity):
    return directory / f"i{identity['i']:02}-k{identity['k']:02}"


def save_cell(directory, identity, results, switched, metadata):
    base = cell_base(directory, identity)
    arrays, stats = {}, {}
    for subset, metrics in results.items():
        valid = np.isfinite(metrics["R"])
        if any(not np.array_equal(np.isfinite(val), valid) for val in metrics.values()):
            raise ValueError("Mismatched finite subsets.")
        stats[subset] = {"count": int(valid.sum())}
        if valid.any():
            stats[subset].update({key: float(v[valid].mean()) for key, v in metrics.items()})
        arrays.update({f"{subset}_{key}": v for key, v in metrics.items()})
    if switched is not None:
        arrays["switched"] = switched
        stats["route_changes"] = int(switched.sum())
    with NamedTemporaryFile(dir=directory, delete=False) as out:
        np.savez_compressed(out, **arrays)
    path = base.with_suffix(".npz")
    Path(out.name).replace(path)
    entry = {**metadata, "identity": identity, "stats": stats, "rows_sha256": run.dataset_hash(path)}
    run.write_json(base.with_suffix(".json"), entry)
    return entry


def load_cell(directory, identity):
    base = cell_base(directory, identity)
    path = base.with_suffix(".json")
    if not path.exists():
        return None
    item = read(path)
    if item["identity"] != identity:
        raise ValueError(f"Incompatible historical record at {path}.")
    checked(base.with_suffix(".npz"), item["rows_sha256"])
    return item


@dataclass
class Study:
    model: str
    bench: str
    path: Path
    meta: dict
    targets: dict
    candidates: dict

    @classmethod
    def load(cls, model, bench, root):
        path = root / f"{model}-{bench}"
        meta = read(path / "inputs.json")
        targets = read(path / "targets.json")
        data, record = archive(model, bench, "hide-prompt")
        query_file = Path(config(record).run_dir).parent / "frozen-queries.pt"
        query_cache = checked(query_file, meta["query_cache_sha256"])
        candidates = torch.load(query_cache, map_location="cpu", weights_only=True)["tasks"]
        if (meta["model"], meta["bench"], meta["order"]) != (model, bench, data["order"]):
            raise ValueError("Incorrect input identity.")
        for task in meta["order"]:
            if digest(targets[task]) != meta["tasks"][task]["targets_sha256"]:
                raise ValueError("Reference answer changed.")
        return cls(model, bench, path, meta, targets, candidates)

    def plan(self, task, subset=None):
        c, t = self.candidates[task], self.targets[task]
        def restrict(items):
            return items if subset is None else [items[n] for n in subset]
        return Panel(restrict(c["token_ids"]), restrict(t["answers"]), restrict(t["eos"]), BUDGET[self.model])

    def record(self, arm):
        _, record = archive(self.model, self.bench, arm)
        if digest(record) != self.meta["runs"][arm]["archive_sha256"]:
            raise ValueError("Archived results changed since validation.")
        return record

    def restore(self, state, arm, stage):
        return state.restore(self.record(arm), stage, self.meta["runs"][arm]["checkpoints"][stage - 1])


def code_signature():
    return {name: run.dataset_hash(HERE / name) for name in ("worker.py", "measure.py", "protocol.py")} | {
        "looplora": run.source_hash()}


def identity(study, arm):
    return dict(model=study.model, bench=study.bench, arm=arm, code=code_signature(),
                inputs=digest(study.meta), depths=list(range(2, DEPTH[study.model] + 1)),
                padded_tokens=BUDGET[study.model], chunk=CHUNK[study.model], torch=str(torch.__version__))


@torch.inference_mode()
def preflight(state, study):
    """Exercise the longest real microbatch, route selection, TAP, restore and repeated states."""
    model = study.model
    depth = DEPTH[model]
    depths = tuple(range(2, depth + 1))
    result = {}
    task = "MeetingBank" if study.bench == "trace" else "binary_matrix"
    c = study.candidates[task]
    order = study.meta["order"]
    lengths = [len(p) + len(a) + 32 for p, a in zip(c["token_ids"], study.targets[task]["answers"], strict=True)]
    group = next(batches(lengths, BUDGET[model], 64))
    plan = study.plan(task, group)
    for arm in [a for m, b, a in jobs() if (m, b) == (model, study.bench)]:
        stage = len(order)
        record = study.record(arm)
        bank = study.restore(state, arm, stage)
        cfg = config(record)
        inputs, _ = prompt_inputs(bank, c, cfg, record["matrix"][str(stage)][task])
        if inputs is not None:
            inputs = inputs[group]
        if arm in (*PROMPTS, "ours-rank8"):
            torch.cuda.synchronize()
            start = monotonic()
            old = forward(state.backend, plan, depths, inputs, verify=True)
            torch.cuda.synchronize()
            verified = monotonic()
            new = forward(state.backend, plan, depths, inputs)
            torch.cuda.synchronize()
            repeated = monotonic()
            torch.testing.assert_close(old, new, atol=0, rtol=0)
            checks, rows = compare(state.backend, plan, old, new, bank, bank, CHUNK[model])
            for metric in ("J", "M", "R", f"L{depth}"):
                if abs(rows["all"][metric]).max() > 1e-12:
                    raise ValueError("Self-comparison must be zero.")
            result[arm] = dict(checks=checks, positions=plan.size, padded=max(lengths) * len(group),
                               verify_time=verified - start, forward_time=repeated - verified,
                               measure_time=monotonic() - repeated, exact_native=True, exact_repeat=True)
        else:
            result[arm] = {"restored": stage}
        log("checked", model=model, bench=study.bench, arm=arm, **result[arm])
    return dict(model=model, bench=study.bench, results=result, peak=torch.cuda.max_memory_allocated(),
                code=code_signature(), inputs=digest(study.meta))


@dataclass
class Anchor:
    plan: Panel
    hidden: torch.Tensor
    bank: object
    routes: object
    fingerprint: str


def fingerprint(hidden):
    from hashlib import sha256

    return sha256(hidden.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def trajectory(state, study, arm, directory):
    model, bench = study.model, study.bench
    cfg = config(study.record(arm))
    record = study.record(arm)
    meta = identity(study, arm)
    depths = tuple(meta["depths"])
    order = study.meta["order"]
    job = digest(meta)
    anchors, cells = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for stage in range(1, len(order) + 1):
        bank = study.restore(state, arm, stage)
        # Include the acquisition checkpoint, but never use a not-yet-seen task as an anchor.
        for i, task in enumerate(order[:min(stage, len(order) - 1)], 1):
            start = monotonic()
            key = {"job": job, "task": task, "i": i, "k": stage}
            if i < stage:
                previous = load_cell(directory, key)
                if previous is not None:
                    if previous["anchor_sha256"] != anchors[i].fingerprint:
                        raise ValueError("Resumed anchor states differ.")
                    cells[f"{i}-{stage}"] = digest(previous)
                    continue
            plan = study.plan(task) if i == stage else anchors[i].plan
            prefixes, routes = prompt_inputs(bank, study.candidates[task], cfg, record["matrix"][str(stage)][task])
            states = forward(state.backend, plan, depths, prefixes)
            torch.cuda.synchronize()
            finished = monotonic()
            if i == stage:
                anchors[i] = Anchor(plan, states, bank, routes, fingerprint(states))
                log("anchor", model=model, bench=bench, arm=arm, task=task, i=i, positions=plan.size,
                    seconds=finished - start, anchor_sha256=anchors[i].fingerprint)
            else:
                old = anchors[i]
                checks, scores = compare(state.backend, plan, old.hidden, states, old.bank, bank, CHUNK[model])
                switched = None if routes is None else routes != old.routes
                details = dict(checks=checks, positions=plan.size, seconds=monotonic() - start,
                               forward_seconds=finished - start, anchor_sha256=old.fingerprint)
                current = save_cell(directory, key, scores, switched, details)
                cells[f"{i}-{stage}"] = digest(current)
                log("pair", model=model, bench=bench, arm=arm, i=i, task=task, k=stage, **details,
                    **current["stats"]["all"])
            del states, prefixes
        log("stage", model=model, bench=bench, arm=arm, k=stage, pairs=len(cells),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    if len(cells) != len(order) * (len(order) - 1) // 2:
        raise ValueError("Incomplete triangular comparison.")
    run.write_json(directory / "complete.json", {"metadata": meta, "cells": cells})
    log("finished", model=model, bench=bench, arm=arm, pairs=len(cells))


def pending(model, benchmarks, root):
    priority = ("ours-rank8", "inflora", "final-fisher", "fisher24", "without-fisher",
                "lora", "o-lora", "sd-lora", "hide-prompt", "coda-prompt", "ours-rank32")
    for bench in benchmarks:
        for arm in priority:
            if (model, bench, arm) not in jobs():
                continue
            directory = root / f"{model}-{bench}" / arm
            directory.mkdir(exist_ok=True)
            with (directory / "worker.lock").open("a") as file:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not (directory / "complete.json").is_file():
                    yield bench, arm, directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "run"])
    parser.add_argument("model", choices=DEPTH)
    parser.add_argument("--bench", choices=BENCHMARKS)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    model = args.model
    benchmarks = [args.bench] if args.bench else BENCHMARKS
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one leased device per worker.")
    log("loading", model=model, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), code=code_signature())
    studies = {b: Study.load(model, b, args.root) for b in benchmarks}
    if args.action == "preflight":
        with runtime(model) as (backend, evidence):
            state = Checkpoints(backend)
            tested = {b: preflight(state, studies[b]) for b in benchmarks}
        for b in benchmarks:
            run.write_json(studies[b].path / "preflight.json", {**tested[b], "runtime": evidence})
        log("preflight_passed", model=model, benchmarks=benchmarks)
        return
    for study in studies.values():
        proof = read(study.path / "preflight.json")
        if proof["code"] != code_signature() or proof["inputs"] != digest(study.meta):
            raise ValueError("Recheck current readouts before launching the study.")
    with ExitStack() as stack:
        state = None
        for bench, arm, directory in pending(model, benchmarks, args.root):
            if state is None:
                backend, evidence = stack.enter_context(runtime(model))
                state = Checkpoints(backend)
            log("start", model=model, bench=bench, arm=arm)
            trajectory(state, studies[bench], arm, directory)
            run.write_json(directory / "runtime.json", evidence)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
