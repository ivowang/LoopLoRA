"""Replay one first-to-last batch per trajectory with native readouts and direct CPU probabilities."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from looplora import prompt_runtime, run, training
from . import worker
from .protocol import BENCHMARKS, DEPTH, HERE, ROOT, batches, config, digest, read


def reference(old, new):
    """No log-domain reduction or subtraction of aggregate KLs. Work on small FP64 probability tables."""
    def probabilities(x):
        x = np.asarray(x, dtype=np.float64)
        p = np.exp(x - x.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        if not np.all(p > 0):
            raise ValueError("Reference probabilities out of range.")
        return p

    def kl(a, b):
        return (a * (np.log(a) - np.log(b))).sum(-1)

    def posterior_kl(q, r):
        m, n = q.sum(1), r.sum(1)
        return (m * kl((q / m[:, None]).transpose(0, 2, 1), (r / n[:, None]).transpose(0, 2, 1))).sum(-1)

    a, b = probabilities(old), probabilities(new)
    count, depths, _ = a.shape
    q, r = a / depths, b / depths
    m, n = q.sum(1), r.sum(1)
    values = {f"L{d + 2}": kl(x, y) for d, (x, y) in enumerate(zip(a.swapaxes(0, 1), b.swapaxes(0, 1), strict=True))}
    values.update(J=kl(q.reshape(count, -1), r.reshape(count, -1)), M=kl(m, n), R=posterior_kl(q, r),
                  I_old=kl(a, m[:, None]).mean(1), I_new=kl(b, n[:, None]).mean(1))
    if depths == 3:
        def regroup(p):
            return np.stack((p[:, 0] + p[:, 2], p[:, 1]), axis=1)
        values.update(R24=posterior_kl(a[:, ::2] / 2, b[:, ::2] / 2), R3=posterior_kl(regroup(q), regroup(r)))
    return values


def error(stored, index, direct, eos):
    maximum = 0.
    for key, data in direct.items():
        main = data[:-1] if eos else data
        for subset, sample in (("all", main), ("first", main[:1]), ("rest", main[1:]), ("eos", data[len(main):])):
            archived = stored[f"{subset}_{key}"][index]
            if not len(sample) and np.isnan(archived):
                continue
            if not len(sample) or not np.isfinite(archived):
                raise ValueError(f"Missingness differs at {index} for {subset} {key}.")
            diff = float(abs(sample.mean() - archived))
            if not diff <= 1e-10:
                raise ValueError(f"Endpoint mismatch at {index} for {subset} {key} by {diff:.3g} nats.")
            maximum = max(maximum, diff)
    return maximum


def logits(backend, bank, hidden, offset, chunk, total):
    """Keep the original head GEMM shape even when replaying just one record."""
    rows = []
    while len(hidden):
        start = offset % chunk
        width = min(chunk, total - offset + start)
        take = min(width - start, len(hidden))
        if take <= 0:
            raise ValueError("Invalid position slice.")
        x = hidden.new_zeros(width, *hidden.shape[1:])
        x[start:start + take] = hidden[:take]
        scores = backend.project(x)
        if hasattr(bank, "head_parameters"):
            # HiDe residual is added after Inkling's native logit transform.
            a, b = bank.head_parameters()
            scores = scores.float() + (x.float() @ a.T) @ b.T
        rows.append(scores[start:start + take].double().cpu().numpy())
        offset += take
        hidden = hidden[take:]
    return np.concatenate(rows)


def endpoint(study, state, arm, task, stage, group, selected, plan):
    bank = study.restore(state, arm, stage)
    backend = state.backend
    record = study.record(arm)
    inputs, routes = worker.prompt_inputs(bank, study.candidates[task], config(record),
                                         record["matrix"][str(stage)][task])
    prefix = None if inputs is None else inputs[group]
    depths = tuple(range(2, DEPTH[study.model] + 1))
    fast = worker.forward(backend, plan, depths, prefix)
    # Independently pack the text. Select positions by the causal training mask.
    prompts = study.candidates[task]["token_ids"]
    answers = study.targets[task]["answers"]
    batch = training.pack_examples([training.Encoded(prompts[j] + answers[j], answers[j]) for j in group],
                                   backend.tokenizer.pad_token_id, fast.device)
    targets = []
    with ExitStack() as ctx:
        if study.model == "inkling":
            for layer in backend.model.model.layers:
                bias = layer.self_attn.relative_position_bias
                ctx.enter_context(patch.object(bias, "forward", type(bias).forward.__get__(bias)))
        for d in depths:
            if prefix is None:
                x = backend.hidden(batch.ids, batch.attention, d)
            else:
                x, = prompt_runtime.prefix_readouts(backend, batch, prefix, (d,))
            h, _ = prompt_runtime.causal_targets(x, batch.labels, 0 if prefix is None else prefix.size(1))
            targets.append(h)
    native = torch.stack(targets, dim=1).to(fast)
    torch.testing.assert_close(native, fast, atol=0., rtol=0.)
    offsets = np.cumsum([0] + list(map(len, answers))).tolist()
    pieces = native.split([len(answers[j]) for j in group])
    tables = {j: logits(backend, bank, pieces[group.index(j)], offsets[j], worker.CHUNK[study.model], offsets[-1])
              for j in selected}
    return tables, routes


@torch.inference_mode()
def replay(study, state):
    task = study.meta["order"][0]
    stage = len(study.meta["order"])
    answers = study.targets[task]["answers"]
    prompts = study.candidates[task]["token_ids"]
    lengths = [len(x) + len(y) + 32 for x, y in zip(prompts, answers, strict=True)]
    group = next(batches(lengths, worker.BUDGET[study.model], 64))
    selected = [group[0], group[len(group) // 2], group[-1]]
    if len(set(selected)) != 3:
        raise ValueError("Expected three different probe records.")
    plan = study.plan(task, group)
    results = {}
    for arm in study.meta["runs"]:
        directory = study.path / arm
        complete = read(directory / "complete.json")
        meta = worker.identity(study, arm)
        key = dict(job=digest(meta), i=1, k=stage, task=task)
        cell = worker.load_cell(directory, key)
        if meta != complete["metadata"] or digest(cell) != complete["cells"][f"1-{stage}"]:
            raise ValueError("Replay inputs do not match the reported trajectory.")
        old, left = endpoint(study, state, arm, task, 1, group, selected, plan)
        new, right = endpoint(study, state, arm, task, stage, group, selected, plan)
        with np.load(worker.cell_base(directory, key).with_suffix(".npz"), allow_pickle=False) as source:
            stored = {f: source[f] for f in source.files}
        if arm == "hide-prompt" and not np.array_equal(left != right, stored["switched"]):
            raise ValueError("Changed routing decisions.")
        errors = [error(stored, i, reference(old[i], new[i]), study.targets[task]["eos"][i]) for i in selected]
        results[arm] = dict(cell_sha256=digest(cell), exact_native=True, max_error=max(errors))
        worker.log("replayed", bench=study.bench, model=study.model, arm=arm, **results[arm])
    return dict(task=task, depths=list(range(2, DEPTH[study.model] + 1)), positions_per_checkpoint=plan.size,
                batch=len(group), zero_based_rows=selected, reference_positions=sum(len(answers[i]) for i in selected),
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DEPTH)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError("Need one leased GPU.")
    with worker.runtime(args.model) as (backend, evidence):
        state = worker.Checkpoints(backend)
        results = {b: replay(worker.Study.load(args.model, b, ROOT), state) for b in BENCHMARKS}
    result = dict(model=args.model, implementation=run.dataset_hash(Path(__file__)), checks=results)
    (HERE / "logs").mkdir(exist_ok=True)
    run.write_json(HERE / "logs" / f"endpoint-check-{args.model}.json", result)
