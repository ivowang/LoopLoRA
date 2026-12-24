"""Four SD-LoRA interventions at every archived switch, on the tuning panel only."""
from collections import defaultdict
from dataclasses import dataclass, replace
import fcntl
from importlib import import_module
from importlib.metadata import version
import math
from pathlib import Path
from statistics import fmean
import sys
from time import monotonic

import numpy as np
import torch

from experiments.working_memory.integrity import worker_weights
from looplora import run, training
from looplora.crg_scoring import CRG_TASKS, _parse_matrix, score_crg_example
from looplora.inkling import INKLING_WEIGHT_SHA256
from looplora.inkling_vllm import INKLING_VLLM_VERSION
from looplora.scoring import TRACE_EXACT_MATCH_TASKS, score_task
from looplora.shared_loop.vllm import engine_for
from looplora.vllm_backend import VLLM_VERSION
from . import panel, protocol
from .protocol import digest, read

CELLS = ("restored_off", "current_off", "restored_on", "current_on")
DRAWS = 2000
CONTRASTS = {
    "end_minus_entry": (-1, 0, 0, 1),
    "restore_on": (0, 0, 1, -1),
    "restore_off": (1, -1, 0, 0),
    "enable_current": (0, -1, 0, 1),
    "enable_restored": (-1, 0, 1, 0),
    "restore_x_enable": (-1, 1, 1, -1),
}


def amplitudes(bank):
    """A saved copy of each shared scalar occurs at every physical projection."""
    if not bank:
        raise ValueError("Empty SD-LoRA bank.")
    values = None
    for payload in bank.values():
        factors = [b["c"] for b in payload["all"]["branches"]]
        if not factors or any(c.shape != (1,) or c.dtype != torch.float32 for c in factors):
            raise ValueError("Expected FP32 scalar amplitudes.")
        current = [c.item() for c in factors]
        if not all(map(math.isfinite, current)) or (values is not None and current != values):
            raise ValueError("Non-finite or inconsistent SD-LoRA amplitudes.")
        values = current
    return values


def interventions(entry, end, stage):
    """Keep all finalized directions. A zero last coefficient disables the new one."""
    if (stage < 2 or entry.keys() != end.keys() or len(amplitudes(entry)) != stage - 1
            or len(amplitudes(end)) != stage):
        raise ValueError("Expected adjacent SD-LoRA checkpoints on the same Q/V manifest.")
    cells = {name: {} for name in CELLS}
    for key, payload in end.items():
        old = entry[key]["all"]["branches"]
        current = payload["all"]["branches"]
        for a, b in zip(old, current[:-1], strict=True):
            if any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in ("a", "b")):
                raise ValueError("A frozen SD-LoRA direction changed.")
        for name, bank in cells.items():
            source = old if name.startswith("restored") else current[:-1]
            scalars = [b["c"].clone() for b in source]
            last = current[-1]["c"]
            scalars.append(last.clone() if name.endswith("_on") else torch.zeros_like(last))
            parts = [b | {"c": c} for b, c in zip(current, scalars, strict=True)]
            bank[key] = payload | {"all": payload["all"] | {"branches": parts}}
    return cells


def _batches(inputs, cfg):
    """Keep a whole prefill below both scheduling limits, including on Inkling."""
    size = min(cfg.eval_batch, cfg.vllm_max_num_seqs)
    rows, tokens = [], 0
    for i, seq in enumerate(inputs):
        if len(seq) > cfg.vllm_max_num_batched_tokens:
            raise ValueError("Single prompt exceeds the teacher prefill budget.")
        if rows and (len(rows) == size or tokens + len(seq) > cfg.vllm_max_num_batched_tokens):
            yield rows
            rows, tokens = [], 0
        rows.append(i)
        tokens += len(seq)
    if rows:
        yield rows


@torch.inference_mode()
def teacher_hidden(engine, model, pairs):
    """One forward per packed batch. No decoding of the gold suffix or second model."""
    if not pairs or any(not p or not a for p, a in pairs):
        raise ValueError("Empty prompt or reference.")
    inputs = [p + a[:-1] for p, a in pairs]
    states = [None] * len(pairs)
    pending = defaultdict(list)

    def capture(_module, args, kwargs, hidden):
        ids, positions = kwargs["input_ids"], kwargs["positions"]
        if ids is None or ids.ndim != 1 or ids.shape != positions.shape or len(hidden) != len(ids):
            raise ValueError("Expected flat token IDs and native final states in eager mode.")
        ids, pos = torch.stack((ids, positions)).tolist()
        starts = [i for i, t in enumerate(pos) if t == 0]
        if not starts or starts[0] != 0:
            raise ValueError("Unexpected continuation of a teacher prefill.")
        take = []
        order = []
        for i, j in zip(starts, starts[1:] + [len(ids)], strict=True):
            matches = pending.get(tuple(ids[i:j]))
            if not matches or pos[i:j] != list(range(j - i)):
                raise ValueError("Teacher prompt changed, was chunked or was reordered incorrectly.")
            row = matches.pop()
            order.append(row)
            take.extend(range(j - len(pairs[row][1]), j))
        # Copy only answer predictors, before vLLM reuses its runner buffers.
        out = hidden.index_select(0, torch.tensor(take, device=hidden.device))
        for row, part in zip(order, out.split([len(pairs[k][1]) for k in order]), strict=True):
            states[row] = part

    with model.register_forward_hook(capture, with_kwargs=True):
        for group in _batches(inputs, engine.config):
            for row in group:
                pending[tuple(inputs[row])].append(row)
            engine.generate_tokens([inputs[i] for i in group], 1)
            if any(states[i] is None for i in group):
                raise ValueError("Missing teacher states.")
    return torch.cat(states)


@torch.inference_mode()
def target_metrics(model, pairs, hidden, entry=None, chunk=64):
    """Full-vocabulary KL(entry || cell) and gold NLL, in nats per answer token."""
    lengths = [len(answer) for _, answer in pairs]
    if not lengths or min(lengths) < 1 or hidden.ndim != 2 or sum(lengths) != len(hidden) or (
            entry is not None and hidden.shape != entry.shape):
        raise ValueError("Unpaired answer states.")
    targets = torch.tensor([t for _, answer in pairs for t in answer], device=hidden.device)
    chunks = []
    for i in range(0, len(hidden), chunk):
        block = slice(i, i + chunk)
        q = model.compute_logits(hidden[block]).log_softmax(-1, dtype=torch.float64)
        nll = -q.gather(1, targets[block, None]).flatten()
        if entry is None:
            kl = torch.zeros_like(nll)
        else:
            p = model.compute_logits(entry[block]).log_softmax(-1, dtype=torch.float64)
            kl = (p.exp() * (p - q)).sum(-1)
            del p
        chunks.append(torch.stack((nll, kl), dim=1))
        del q
    values = torch.cat(chunks).cpu()
    if not torch.isfinite(values).all() or values.min() < -1e-10:
        raise ValueError("Invalid target NLL or predictive KL.")
    return [dict(nll=float(x[:, 0].mean()), kl=float(x[:, 1].mean()),
                 nll_first=float(x[0, 0]), kl_first=float(x[0, 1])) for x in values.split(lengths)]


def grade(task, row, text, reason):
    """All generation metrics use points out of 100. Invalid matrices earn zero cells."""
    if reason not in ("stop", "length") or not isinstance(text, str):
        raise ValueError("Missing or unfinished completion.")
    result = dict(at_limit=100 * (reason == "length"))
    if task in CRG_TASKS:
        valid, correct = score_crg_example(task, text, row)
        result.update(score=100 * correct, format_valid=100 * valid, valid_wrong=100 * (valid and not correct))
        if task == "binary_matrix":
            size = len(row["metadata"]["matrix"])
            target = _parse_matrix(row["target"].strip(), size)
            if target is None or not score_crg_example(task, row["target"], row)[1]:
                raise ValueError("Invalid binary_matrix target.")
            pred = _parse_matrix(text.strip(" \t\n\r"), size) if valid else None
            matches = sum(x == y for a, b in zip(pred, target, strict=True)
                          for x, y in zip(a, b, strict=True)) if valid else 0
            result.update(cell_score=100 * matches / size**2)
    else:
        result["score"] = 100 * score_task(task, [text], [row])
        result["trimmed_score"] = result["score"]
        if task.casefold() in TRACE_EXACT_MATCH_TASKS:
            trimmed = row | {"target": row["target"].strip()}
            result["trimmed_score"] = 100 * score_task(task, [text.strip()], [trimmed])
    return result


def paired(cells):
    """Per-question signed effects, including the difference of restoration effects."""
    if cells.keys() != set(CELLS) or any(m.keys() != cells[CELLS[0]].keys() for m in cells.values()):
        raise ValueError("Unpaired intervention metrics.")
    result = {}
    for name, weights in CONTRASTS.items():
        delta = {k: sum(w * cells[c][k] for c, w in zip(CELLS, weights, strict=True))
                 for k in cells[CELLS[0]]}
        if name != "restore_x_enable":
            delta.update(score_loss=max(0., -delta["score"]), score_gain=max(0., delta["score"]))
        result[name] = delta
    return result


def _mean(rows):
    """Report metrics available for all members of the mean."""
    common = set.intersection(*(set(x) for x in rows))
    return {key: fmean(x[key] for x in rows) for key in common}


def aggregate(tasks):
    """Equal task weights, equal prompt weights within a task."""
    if not tasks or not all(tasks.values()):
        raise ValueError("Empty intervention panel.")
    effects = [[paired(item) for item in group] for group in tasks.values()]

    def macro(names, groups):
        return {name: _mean([_mean([x[name] for x in rows]) for rows in groups]) for name in names}

    # prepare() enforces one example per distinct token prefix. Keep the same
    # task-local draws across stages, endpoints, interventions and interactions.
    draws = np.zeros((DRAWS, len(CONTRASTS)))
    for task, group in zip(tasks, effects, strict=True):
        rng = np.random.default_rng(int(digest([11, task])[:16], 16))
        scores = np.array([[x[name]["score"] for name in CONTRASTS] for x in group])
        n = len(group)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        draws += (weights @ scores) / n
    limits = np.quantile(draws / len(tasks), [.025, .975], axis=0).T.tolist()
    return dict(count=sum(map(len, tasks.values())), cells=macro(CELLS, tasks.values()),
                paired=macro(CONTRASTS, effects), paired_score_ci95=dict(zip(CONTRASTS, limits, strict=True)))


@dataclass
class Panel:
    rows: list
    pairs: list
    receipts: list


def prepare(engine, tasks):
    """Freeze the historical generation prefixes and clipped gold answers (no EOS)."""
    tokenizer, cfg = engine.tokenizer, engine.config
    if cfg.max_new_tokens:
        raise ValueError("Expected the archived per-task generation budgets.")
    panels, seen = {}, set()
    for task, rows in tasks.items():
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicate development rows.")
        limit = run.EVAL_TOKENS[task]
        pairs, receipts = [], []
        for row in rows:
            raw = training.prompt_ids(tokenizer, row["prompt"], sys.maxsize)
            p = training.keep_context(raw, cfg.max_length - limit)
            gold = list(tokenizer.encode(row["target"], add_special_tokens=False))
            a = gold[:limit]
            prefix = digest(p)
            if not a or prefix in seen:
                raise ValueError("Empty reference or duplicate development prefix.")
            seen.add(prefix)
            pairs.append((p, a))
            receipts.append(dict(id=row["id"], prefix_sha256=prefix, target_sha256=digest(a),
                                 prompt_tokens=len(p), target_tokens=len(a),
                                 prompt_truncated=len(raw) > len(p), target_truncated=len(gold) > limit))
        panels[task] = Panel(rows, pairs, receipts)
    return panels


def _generate(engine, task, group):
    """Use the native request grouping and greedy stops, retaining exact generated IDs."""
    outputs = engine._completions([p for p, _ in group.pairs], run.EVAL_TOKENS[task])
    results = []
    for output in outputs:
        ids = list(output.token_ids)
        text = engine.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results.append(dict(prediction=text, token_ids=ids, finish_reason=output.finish_reason))
    return results


@torch.inference_mode()
def switch(engine, runner, panels, entry, end):
    """Recompute all requests, including an independent unedited entry replay."""
    start = monotonic()
    stage = len(panels)
    new = next(reversed(panels))
    states = interventions(entry, end, stage)
    records = {task: [r | dict(generation={}, cells={}) for r in p.receipts] for task, p in panels.items()}
    references, folded = {}, {}
    engine.restore(entry)
    folded["entry"] = digest(worker_weights(runner, engine.config.model))
    initial = {task: _generate(engine, task, group) for task, group in panels.items()}
    model = runner.get_model()
    for name, state in states.items():
        engine.restore(state)
        folded[name] = digest(worker_weights(runner, engine.config.model))
        if name == "restored_off" and folded[name] != folded["entry"]:
            raise ValueError("Restored SD-LoRA Q/V weights differ from the stage entry.")
        for task, group in panels.items():
            generated = _generate(engine, task, group)
            if name == "restored_off" and generated != initial[task]:
                raise ValueError(f"Restored generation differs from the stage entry for {task}.")
            hidden = teacher_hidden(engine, model, group.pairs)
            forced = target_metrics(model, group.pairs, hidden, references.get(task))
            if name == "restored_off":
                references[task] = hidden
            for row, record, output, metrics in zip(group.rows, records[task], generated, forced, strict=True):
                record["generation"][name] = output
                record["cells"][name] = metrics | grade(task, row, output["prediction"], output["finish_reason"])
    for group in records.values():
        for record in group:
            record["paired"] = paired(record["cells"])
    tasks = {t: [r["cells"] for r in rows] for t, rows in records.items()}
    per_task = {task: aggregate({task: group}) for task, group in tasks.items()}
    n = sum(map(len, records.values()))
    summary = dict(task=new, stage=stage, entry_checked=n, generations=4 * n, tasks=per_task,
                   old=aggregate({k: v for k, v in tasks.items() if k != new}), new=per_task[new],
                   amplitudes={k: amplitudes(v) for k, v in states.items()}, folded_qv_sha256=folded,
                   seconds=monotonic() - start)
    return dict(summary=summary, rows=records)


def journal(folder, rows, binding, compute=None):
    """Commit whole switches atomically. Verify every prior record before reuse."""
    signature = digest(binding)
    marker = folder / "complete.json"
    sealed = marker.is_file()
    tasks = list(rows)
    summaries, hashes = {}, {}
    for stage in range(2, len(tasks) + 1):
        path = folder / f"stage-{stage}.json"
        if not path.is_file():
            if compute is None or sealed:
                raise ValueError(f"Missing signed intervention record at {path}.")
            data = compute(stage)
            run.write_json(path, data | dict(signature=signature, payload_sha256=digest(data)))
        saved = read(path)
        data = dict(summary=saved["summary"], rows=saved["rows"])
        summary = data["summary"]
        if (saved["signature"] != signature or saved["payload_sha256"] != digest(data)
                or summary["stage"] != stage or summary["task"] != tasks[stage - 1]
                or set(data["rows"]) != set(tasks[:stage])
                or summary["entry_checked"] != sum(len(rows[t]) for t in tasks[:stage])
                or any([r["id"] for r in group] != [r["id"] for r in rows[t]]
                       for t, group in data["rows"].items())):
            raise ValueError(f"Different intervention signature, predictions or stage at {path}.")
        summaries[str(stage)] = summary
        hashes[str(stage)] = run.dataset_hash(path)
    result = dict(binding=binding, signature=signature, stages=summaries, stage_sha256=hashes,
                  generations=sum(v["generations"] for v in summaries.values()),
                  entry_checked=sum(v["entry_checked"] for v in summaries.values()),
                  switch_seconds=sum(v["seconds"] for v in summaries.values()))
    if sealed:
        if digest(read(marker)) != digest(result):
            raise ValueError("Completion marker does not match the archived switching results.")
    elif compute is None:
        raise ValueError("Missing intervention completion marker.")
    else:
        run.write_json(marker, result)
    return result


def _base_hash(model):
    if model == "inkling":
        return INKLING_WEIGHT_SHA256
    return read(protocol.HERE.parent / "trace-order1-seed11/artifacts.json")["model"]["weights"]["model.safetensors"]


def _identity(cfg, bench, rows):
    spec = protocol.spec(cfg, bench, "native-sd-lora")
    approved = read(panel.PANEL / f"{bench}-{cfg.model}.json")
    if approved["manifest"] != spec["manifest_sha256"]:
        raise ValueError("Different manifest in the development prefix audit.")
    prefixes = {t: [approved["samples"][t][str(r["id"])][0] for r in group] for t, group in rows.items()}
    sources = protocol.sources(
        "experiments/shared_loop/sd_intervention.py", "experiments/shared_loop/panel.py",
        "experiments/shared_loop/protocol.py", "experiments/working_memory/integrity.py",
        "experiments/working_memory/protocol.py", "looplora/shared_loop/vllm.py",
        "experiments/loop-interventions-seed11/inputs.py", "experiments/refinement-drift-seed11/protocol.py")
    return dict(model=cfg.model, benchmark=bench, part="tune", rows_sha256=digest(rows),
                spec=spec, sources=sources, prefixes_sha256=digest(prefixes),
                looplora_sha256=run.source_hash(), base_sha256=_base_hash(cfg.model),
                decoding="historical-greedy-eager", limits={k: run.EVAL_TOKENS[k] for k in rows},
                teacher="full vocabulary KL(entry || cell), gold NLL, clipped answer without EOS, nats/token",
                aggregation="mean per example then per task, generation metrics on 0-100 scale",
                bootstrap=dict(draws=DRAWS, unit="distinct prompt within task", paired=True, seed=11),
                cell_score="per binary_matrix question, invalid format earns zero",
                cells=CELLS, contrasts=CONTRASTS)


def _inputs(model, bench):
    cfg = protocol.recipe(model, bench, "native-sd-lora")
    folder = protocol.ROOT / "sd-diagnostic" / model / bench
    cfg = replace(cfg, eval_split="dev", run_dir=str(folder))
    cfg.validate()
    protocol.check_data(cfg, bench, ["dev"])
    rows = {t: panel.rows(cfg, bench, t, part="tune") for t in protocol.order(cfg, bench)}
    return cfg, folder, rows, _identity(cfg, bench, rows)


def _runtime(engine, cfg):
    core = engine.engine.llm_engine
    settings = core.vllm_config
    parallel = settings.parallel_config
    expected = VLLM_VERSION if cfg.model == "ouro" else INKLING_VLLM_VERSION
    if (engine.config != cfg or engine.depth != cfg.train_depth or version("vllm") != expected
            or not settings.model_config.enforce_eager or settings.cache_config.enable_prefix_caching
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1):
        raise ValueError("Expected native-depth, single-GPU eager inference with prefix caching off.")
    if run.dataset_hash(Path(engine.weights)) != _base_hash(cfg.model):
        raise ValueError("Wrong base checkpoint.")
    runner = core.model_executor.driver_worker.worker.model_runner
    return runner, {k: version(k) for k in ("torch", "transformers", "vllm", "numpy")}


def verify_case(model, bench):
    """CPU-only verification against the current recipe, archive and tuning records."""
    _, folder, rows, inputs = _inputs(model, bench)
    binding = read(folder / "complete.json")["binding"]
    if digest(inputs) != digest(binding["inputs"]):
        raise ValueError("Stale SD-LoRA intervention result.")
    return journal(folder, rows, binding)


def run_case(model, bench):
    """Called by the shared-loop scheduler once per model and task stream."""
    cfg, folder, rows, inputs = _inputs(model, bench)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "complete.json").is_file():
            return verify_case(model, bench)
        archive = import_module("experiments.loop-interventions-seed11.inputs")
        engine = engine_for(cfg, len(rows))
        runner, versions = _runtime(engine, cfg)
        panels = prepare(engine, rows)
        if digest({t: [r["prefix_sha256"] for r in p.receipts] for t, p in panels.items()}) != inputs["prefixes_sha256"]:
            raise ValueError("Runtime prefix tokens differ from the development audit.")
        binding = dict(inputs=inputs, versions=versions,
                       tokens_sha256=digest({t: p.receipts for t, p in panels.items()}))

        def compute(stage):
            selected = {t: panels[t] for t in list(rows)[:stage]}
            entry, end = (archive.bank(model, bench, "sd-lora", i) for i in (stage - 1, stage))
            data = switch(engine, runner, selected, entry, end)
            info = data["summary"]
            run.event("sd_intervention", model=model, bench=bench, stage=stage, task=info["task"],
                      generations=info["generations"], seconds=info["seconds"])
            return data

        return journal(folder, rows, binding, compute)
