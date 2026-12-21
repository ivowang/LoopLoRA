"""Compare frozen vLLM probes against saved Torch log probabilities and cached decode."""

from argparse import ArgumentParser
from importlib.metadata import version
from math import fsum, inf, isfinite

import torch

from . import probes, continuations
from .common import artifact, cal, inp, op, run, sources
from .decode import Decoder

CONDITIONS = ("zero", "diff", "all", "paired")
REFERENCE = {"ouro": (0.5, inf), "inkling": (0.8, 0.2)}
REPLAY = {"ouro": (0.5, inf), "inkling": (0.35, 0.1)}
RELOAD = {"ouro": (0.05, inf), "inkling": (0.35, 0.1)}
MIN_CHANGE = 0.005
STEPS = 6


def compare(label, expected, measured, limit=(inf, inf)):
    """Check ragged row lengths before computing token-weighted absolute errors."""
    errors = [abs(x - y) for a, b in zip(expected, measured, strict=True) for x, y in zip(a, b, strict=True)]
    if not errors or not all(map(isfinite, errors)):
        raise ValueError(f"Missing or non-finite log probabilities in {label}.")
    result = dict(tokens=len(errors), max=max(errors), mean=fsum(errors) / len(errors))
    if result["max"] > limit[0] or result["mean"] > limit[1]:
        raise ValueError(f"Log probability mismatch for {label} {result}.")
    return result


def tails(decoder, sequences, n):
    rows = decoder.logprobs(sequences)
    result = []
    for seq, k, row in zip(sequences, n, rows, strict=True):
        if len(row) != len(seq) - 1:
            raise ValueError("Incomplete teacher-forced scores.")
        result.append(row[-k:])
    return result


def chunk_order(lengths, budget, max_sequences):
    """Cross the prefill budget inside the last copy of the longest prompt."""
    short, long = (
        min(range(len(lengths)), key=lengths.__getitem__),
        max(range(len(lengths)), key=lengths.__getitem__),
    )
    size = lengths[long]
    order = [short] if budget % size == 0 else []
    remaining = budget - sum(lengths[j] for j in order)
    order.extend([long] * (remaining // size + 1))
    if not remaining % size or len(order) > max_sequences:
        raise ValueError("Ragged parity batch cannot straddle the prefill limit.")
    return order


def check(decoder, data, bank):
    cfg = decoder.config
    model = cfg.model
    sequences, n, alpha, ref = (data[key] for key in ("sequences", "n", "alpha", "reference"))
    lengths = list(map(len, sequences))
    if (
        set(ref) != set(CONDITIONS)
        or len(set(lengths)) < 2
        or not isfinite(alpha)
        or not alpha
        or len(n) != len(sequences)
        or any(
            type(k) is not int or not 0 < k < length < cfg.max_length
            for k, length in zip(n, lengths, strict=True)
        )
        or any(type(t) is not int or t < 0 for seq in sequences for t in seq)
        or any(list(map(len, rows)) != n for rows in ref.values())
    ):
        raise ValueError("Invalid ragged sequences, target counts, reference conditions or probe scale.")

    actual, reference, reloads, response = {}, {}, {}, {}
    # Same token layout for both reload checks. Leave paired active below.
    for name in (*CONDITIONS, "zero", "paired"):
        if name == "zero":
            decoder.set_probe(None, 0.0)
        else:
            decoder.set_probe(bank[name], alpha)
        rows = tails(decoder, sequences, n)
        if name in actual:
            reloads[name] = compare("reload " + name, actual[name], rows, RELOAD[model])
            reloads[name]["reference"] = compare(
                "reloaded reference " + name, ref[name], rows, REFERENCE[model]
            )
            continue
        actual[name] = rows
        reference[name] = compare("reference " + name, ref[name], rows, REFERENCE[model])
        if name != "zero":
            response[name] = compare("response " + name, actual["zero"], rows)
            if response[name]["max"] < MIN_CHANGE:
                raise ValueError(f"No measurable response for {name}.")

    metrics = dict(reference=reference, reload=reloads, response=response)

    # Batch geometry also changes the unmodified Inkling engine. Retain
    # singleton failures alongside both unmodified and paired baselines.
    # Use equal-shape companion swaps to isolate cross-request leakage.
    def stress_check(label, reference, rows, limits):
        entry = compare(label, reference, rows)
        entry["passed"] = entry["max"] <= limits[0] and entry["mean"] <= limits[1]
        return entry

    for arm in ("zero", "paired"):
        if arm == "zero":
            decoder.set_probe(None, 0.0)
        else:
            decoder.set_probe(bank[arm], alpha)
        singletons = [tails(decoder, [seq], [k])[0] for seq, k in zip(sequences, n, strict=True)]
        tag = "singleton" if arm == "paired" else "singleton_zero"
        metrics[tag] = stress_check(tag, actual[arm], singletons, REPLAY[model])
        metrics[tag]["reference"] = stress_check(tag + " reference", ref[arm], singletons, REFERENCE[model])
    for key in ("passed", "reference"):

        def passes(tag):
            return metrics[tag]["passed"] if key == "passed" else metrics[tag]["reference"]["passed"]

        if not passes("singleton") and (model != "inkling" or passes("singleton_zero")):
            raise ValueError("An unmatched singleton discrepancy was introduced by the probe.")
    isolated = [None] * len(sequences)
    for parity in range(2):
        batch = [s if i % 2 == parity else list(reversed(s)) for i, s in enumerate(sequences)]
        changed = tails(decoder, batch, n)
        isolated[parity::2] = changed[parity::2]
    metrics["isolation"] = compare("isolation", actual["paired"], isolated, (1e-5, 1e-5))
    orders = {"reordered": list(reversed(range(len(sequences))))}
    scheduler = decoder.backend.engine.llm_engine.vllm_config.scheduler_config
    metrics["chunked_prefill"] = dict(
        enabled=scheduler.enable_chunked_prefill, budget=scheduler.max_num_batched_tokens
    )
    if scheduler.enable_chunked_prefill:
        orders["chunked"] = chunk_order(lengths, scheduler.max_num_batched_tokens, scheduler.max_num_seqs)
    else:
        raise ValueError("Expected chunked prefill on both backbones.")
    for label, order in orders.items():
        batch = [sequences[j] for j in order]
        rows = tails(decoder, batch, [n[j] for j in order])
        result = compare(label, [actual["paired"][j] for j in order], rows, REPLAY[model])
        metrics[label] = dict(**result, requests=len(batch), input_tokens=sum(map(len, batch)))

    # Prompt scoring requires room for one further vLLM token. Avoid
    # truncating any parity prefix to make the greedy continuation fit.
    prompts = [ids[:-k] for ids, k in zip(sequences, n, strict=True) if len(ids) - k + STEPS < cfg.max_length]
    if not prompts:
        raise ValueError("Insufficient room for cached decode.")
    sampled = decoder.sample_logprobs(prompts, STEPS)
    full, scores = [], []
    for prompt, (seq, logp) in zip(prompts, sampled, strict=True):
        if seq[:-STEPS] != prompt or len(logp) != STEPS:
            raise ValueError("Missing or reordered cached parity samples.")
        full.append(seq)
        scores.append(logp)
    teacher = tails(decoder, full, [STEPS] * len(full))
    # The first generated token comes from prefill. Check the remaining
    # cached steps separately so their mean cannot be diluted by prefill.
    for key, span in (("prefill", slice(1)), ("cached", slice(1, None))):
        metrics[key] = compare(key, [r[span] for r in teacher], [r[span] for r in scores], REPLAY[model])
    return metrics


@torch.inference_mode()
def worker_probe(worker, probe, alpha, depth):
    """An independent explicit product on three fixed tokens per native projection."""
    if probe.keys() != worker.probes.keys():
        raise ValueError("Different worker probe targets.")
    for key, branch in worker.probes.items():
        a, b, r, first = probe[key]
        device = branch.a.device
        a, b, r = [w.to(device, copy=True) for w in (a, b, r)]
        gains = torch.tensor([alpha if first else 0.0, alpha], device=device, dtype=torch.float32)

        def verify():
            if (
                branch.index
                or branch.last is not None
                or branch.depth != depth
                or branch.first != first
                or not branch.enabled
                or any(
                    not torch.equal(x, y)
                    for x, y in zip(
                        (a, b, r, gains), (branch.a, branch.b, branch.r, branch.gain), strict=True
                    )
                )
            ):
                raise ValueError(f"Wrong worker factor or uncleared cache at {key}.")

        verify()
        previous = None
        grid = torch.arange(3 * a.shape[1], device=device).reshape(3, -1)
        out = torch.zeros(3, b.shape[0], device=device, dtype=torch.float32)
        for step in range(depth):
            x = (((grid + step * 7) % 31 - 15).float() / 16).bfloat16()
            z = x.float() @ a.T
            e = z if step == 0 else z - previous @ r.T
            expected = out if not step and not first else out + gains[1 if step else 0] * (e @ b.T)
            actual = branch(step, x, out.clone())
            if not torch.equal(expected, actual):
                raise ValueError(f"Incorrect worker product at {key}, pass {step + 1}.")
            previous = z
        verify()
    return dict(targets=len(probe), visits=len(probe) * depth, exact=True)


@torch.inference_mode()
def worker_fold(worker, weights, bank, model):
    """Recreate the archived shared BF16 fold directly from released weights."""
    from safetensors import safe_open

    if bank.keys() != worker.probes.keys():
        raise ValueError("Different anchor projections.")
    with safe_open(weights, framework="pt", device="cpu") as source:
        for key, state in bank.items():
            _, i, target = key.split(".")
            layer = worker.model.layers[int(i)]
            query = target == "q_proj"
            if model == "inkling":
                attn = layer.attn
                actual = attn.qkvr.weight.split(attn.split_sizes)[0 if query else 5]
                name = "wq_du" if query else "wv_dv"
                path = f"model.llm.layers.{i}.attn.{name}.weight"
            else:
                attn = layer.self_attn
                actual = attn.qkv_proj.weight.split([attn.q_size, attn.kv_size, attn.kv_size])[
                    0 if query else 2
                ]
                path = f"model.layers.{i}.self_attn.{target}.weight"
            original = source.get_tensor(path).to(actual)
            branches = state["all"]["branches"]
            a = torch.cat([x["a"] for x in branches]).to(actual.device)
            b = torch.cat([x["b"] for x in branches], 1).to(actual.device)
            if not torch.equal(actual, (original.float() + b @ a).to(actual)):
                raise ValueError(f"Incorrect shared anchor fold at {key}.")
    return dict(targets=len(bank), exact=True)


def inspect_worker(decoder, fn, *args):
    def apply(worker):
        return fn(worker, *args)

    (result,) = decoder.backend.engine.apply_model(apply)
    return result


def cached_switch(decoder, bank, data, model):
    """Replay real cached decode, including graphs, across changes of active branch."""
    prompts = [s[:-n] for s, n in zip(data["sequences"], data["n"], strict=True) if len(s) - n + STEPS < 2048]
    captures, metrics = {}, {}
    for arm in ("zero", "paired", "all", "zero", "paired", "all"):
        if arm == "zero":
            decoder.set_probe(None, 0.0)
        else:
            decoder.set_probe(bank[arm], data["alpha"])
        samples = decoder.sample_logprobs(prompts, STEPS)
        if len(samples) != len(prompts) or any(
            seq[:-STEPS] != p or len(values) != STEPS
            for p, (seq, values) in zip(prompts, samples, strict=True)
        ):
            raise ValueError("Incomplete continuation reload.")
        if arm in captures:
            if [s for s, _ in samples] != [s for s, _ in captures[arm]]:
                raise ValueError("Non-reproducible greedy replay on cached decode.")
            metrics[arm]["reload"] = compare(
                arm + " cached reload",
                [v[1:] for s, v in captures[arm]],
                [v[1:] for s, v in samples],
                RELOAD[model],
            )
            continue
        captures[arm] = samples
        metrics[arm] = {}
        if arm != "zero":
            change = 0.0
            splits = 0
            for (seq, lp), (base, ref) in zip(samples, captures["zero"], strict=True):
                for k in range(1, STEPS):
                    if seq[: -STEPS + k] != base[: -STEPS + k]:
                        break
                    if seq[-STEPS + k] != base[-STEPS + k]:
                        splits += 1
                        break
                    change = max(change, abs(lp[k] - ref[k]))
            if not splits and change < MIN_CHANGE:
                raise ValueError("No cached branch response to " + arm)
            metrics[arm].update(change=change, divergent_decisions=splits)
    return metrics


def preflight(decoder, pair):
    path = artifact(pair.model, pair.bench, pair.i, True)
    bank, meta = probes.load(pair, True)
    parity = path / "continuations.json"
    digest = inp.sha(parity)
    data = inp.read(parity)
    inp.require_digest(path / "parity.json", data["stress"])
    stress = inp.read(path / "parity.json")
    if (
        data["source"] != sources("evaluate", "continuations")
        or data["alpha"] != stress["alpha"]
        or [seq[:-4] for seq in data["sequences"]]
        != [seq[:-n] for seq, n in zip(stress["sequences"], stress["n"], strict=True)]
    ):
        raise ValueError("The continuation oracle must include every original prefix.")
    if data["probes"] != meta["sha256"]:
        raise ValueError("Torch and vLLM probes do not match.")

    def anchor(state):
        decoder.anchor(state)
        return inspect_worker(decoder, worker_fold, decoder.backend.weights, state, pair.model)

    folds = {"old": anchor(pair.old)}
    direct = {}
    for name in CONDITIONS[1:]:
        decoder.set_probe(bank[name], data["alpha"])
        direct[name] = inspect_worker(decoder, worker_probe, bank[name], data["alpha"], pair.depth)
    # Retain the original arbitrary tail audit, including mismatches. It scores
    # prompt tokens as well as answers. Exact checks use all mixed prefill rows.
    stress_result, live = {}, {}
    for name in CONDITIONS:
        if name == "zero":
            decoder.set_probe(None, 0.0)
        else:
            decoder.set_probe(bank[name], data["alpha"])
            inspect_worker(decoder, continuations.start, bank[name], data["alpha"])
        try:
            actual = tails(decoder, stress["sequences"], stress["n"])
        finally:
            if name != "zero":
                live[name] = inspect_worker(decoder, continuations.stop, sum(map(len, stress["sequences"])))
        reference = stress["reference"][name]
        stats = compare("arbitrary_tail", reference, actual)
        high, avg = REFERENCE[pair.model]
        stats["within_reference_limits"] = stats["max"] <= high and stats["mean"] <= avg
        stress_result[name] = stats
    run.write_json(path / "tail-audit.json", dict(metrics=stress_result, live=live, oracle=data["stress"]))
    metrics = check(decoder, data, bank)
    metrics["arbitrary_tail"] = stress_result
    metrics["live"] = live

    seq, n = data["sequences"], data["n"]
    paired = tails(decoder, seq, n)
    folds["end"] = anchor(pair.end)
    end = tails(decoder, seq, n)
    folds["restored"] = anchor(pair.old)
    zero = tails(decoder, seq, n)
    decoder.set_probe(bank["paired"], data["alpha"])
    metrics["cached_switch"] = cached_switch(decoder, bank, data, pair.model)
    decoder.set_probe(bank["paired"], data["alpha"])
    metrics["worker"] = direct
    metrics["anchor_reload"] = dict(
        folds=folds,
        change=compare("adjacent", zero, end),
        zero=compare("restored reference", data["reference"]["zero"], zero, REFERENCE[pair.model]),
        paired=compare("anchor reload", paired, tails(decoder, seq, n), RELOAD[pair.model]),
    )
    inp.require_digest(parity, digest)
    report = dict(
        model=pair.model,
        bench=pair.bench,
        i=pair.i,
        depth=pair.depth,
        anchor=meta["identity"]["old"],
        probes=meta["sha256"],
        parity=digest,
        source=sources(
            "history", "probes", "cache", "cache_ouro", "decode", "preflight", "continuations", "evaluate"
        )
        | {"looplora": run.source_hash()},
        vllm=version("vllm"),
        torch=str(torch.__version__),
        alpha=data["alpha"],
        samples=len(data["n"]),
        targets=sum(data["n"]),
        metrics=metrics,
    )
    run.write_json(path / "preflight.json", report)
    print(
        pair.model,
        f"{pair.bench}-{pair.i}",
        "passed",
        "reference max",
        max(v["max"] for v in metrics["reference"].values()),
        "reload max",
        max(v["max"] for v in metrics["reload"].values()),
        "cached max",
        metrics["cached"]["max"],
        flush=True,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=inp.MODELS)
    parser.add_argument("pairs", nargs="+")
    args = parser.parse_args()
    decoder = None
    for bench, i in cal.stages(args.model, args.pairs):
        if decoder is None:
            decoder = Decoder(args.model, bench)
            torch.set_num_threads(1)
        config = inp.config(args.model, bench)
        fields = (
            *run.EVALUATOR_SETTINGS,
            "max_length",
            "train_depth",
            "model",
            "dtype",
            "cache_dir",
            "method",
            "rank",
            "half_life",
            "continuation",
            "eval_batch",
            "max_new_tokens",
        )
        if any(getattr(config, key) != getattr(decoder.config, key) for key in fields):
            raise ValueError("Incompatible vLLM configuration across selected benchmarks.")
        preflight(decoder, op.Pair(args.model, bench, i, i + 1))


if __name__ == "__main__":
    main()
