"""Check deployed Q/V tensors and repeat the same terminal test set with unchanged vLLM weights."""

import argparse
from functools import partial
from hashlib import sha256
from statistics import mean
from unittest.mock import patch

import torch

from looplora import deferred, run
from looplora.reproduce import require_digest, write_if_unset
from . import worker
from .audit import ARCHIVE, check_checkpoint
from .protocol import BENCHMARKS, MODELS, read

PASSES = ("fresh", "unchanged")


def diff(old, new):
    if [x["id"] for x in new] != [x["id"] for x in old]:
        raise ValueError("Inconsistent test IDs in repeated inference.")
    pairs = list(zip(old, new, strict=True))
    values = dict(count=len(old), text=sum(a["prediction"] != b["prediction"] for a, b in pairs),
                  finish=sum(a["finish_reason"] != b["finish_reason"] for a, b in pairs))
    if "correct" in old[0]:
        values.update(correct_to_wrong=sum(a["correct"] and not b["correct"] for a, b in pairs),
                      wrong_to_correct=sum(not a["correct"] and b["correct"] for a, b in pairs))
    return values


@torch.inference_mode()
def deployed(model, *, backbone, weights, bank):
    """Compare actual vLLM projection slices with one explicit W0 + BA fold on the same GPU."""
    from safetensors import safe_open

    fingerprint = sha256()
    with safe_open(weights, framework="pt", device="cpu") as source:
        for key, item in sorted(bank.items()):
            _, layer, target = key.split(".")
            block = model.model.layers[int(layer)]
            query = target == "q_proj"
            if backbone == "ouro":
                attn = block.self_attn
                matrix = attn.qkv_proj.weight
                current = matrix[:attn.q_size] if query else matrix[-attn.kv_size:]
                name = f"model.layers.{layer}.self_attn.{target}.weight"
            else:
                attn = block.attn
                current = attn.qkvr.weight.split(attn.split_sizes, dim=0)[0 if query else 5]
                name = f"model.llm.layers.{layer}.attn.{'wq_du' if query else 'wv_dv'}.weight"
            base = source.get_tensor(name).to(current)
            pair, = item["all"]["branches"]
            delta = pair["b"].to(current.device) @ pair["a"].to(current.device)
            intended = (base.float() + delta).to(current.dtype)
            if not torch.equal(current, intended):
                raise ValueError(f"vLLM does not hold the requested plain LoRA weights at {key}.")
            fingerprint.update(key.encode())
            fingerprint.update(current.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return fingerprint.hexdigest()


def replay(model, bench, *, switch=False):
    cfg, meta, _, _ = worker.prepare(model, bench)
    ref = worker.REUSE.ArchivedRun(cfg)
    root = ref.root / ("switch" if switch else "repeat")
    root.mkdir(exist_ok=False)
    end, depth = len(ref.order), cfg.train_depth
    progress = read(ref.root / "training.json")
    if progress["meta"] != meta:
        raise ValueError("Incompatible training configuration.")
    snapshots = {str(i): check_checkpoint(ref, progress, i) for i in (end - 1, end)}
    engine = deferred._vllm_backend(cfg, depth, end)

    def load(i):
        path = require_digest(ref.checkpoint(i), snapshots[str(i)]["checkpoint_sha256"])
        bank = torch.load(path, map_location="cpu", weights_only=True)["bank"]
        engine.restore(bank)
        return bank

    def check(bank):
        fingerprint, = engine.engine.apply_model(partial(deployed, weights=engine.weights,
                                                         backbone=model, bank=bank))
        return fingerprint

    final = load(end)
    fingerprints = {"initial": check(final)}
    for name in PASSES:
        run.evaluate_scores(cfg, ref.manifest, ref.plans[end], engine.predict_details,
                            journal=root / f"{name}.json", prediction_dir=root / name)
        fingerprints[name] = check(final)
    previous = check(load(end - 1))
    if switch:
        run.evaluate_scores(cfg, ref.manifest, ref.plans[end - 1], engine.predict_details,
                            journal=root / "prior.json", prediction_dir=root / "prior")
    fingerprints["restored"] = check(load(end))
    if switch:
        run.evaluate_scores(cfg, ref.manifest, ref.plans[end], engine.predict_details,
                            journal=root / "restored.json", prediction_dir=root / "restored")
        fingerprints["after_switch"] = check(final)
    if len(set(fingerprints.values())) != 1 or previous == fingerprints["initial"]:
        raise ValueError("Deployed projection mismatch across the adapter switch.")
    run.write_json(root / "weights.json", dict(final=fingerprints, previous=previous, checkpoints=snapshots,
                                              evaluator=ref.evaluator, evaluation=ref.protocol))


def compare(model, bench, *, switch=False):
    cfg, _, _, _ = worker.prepare(model, bench)
    ref = worker.REUSE.ArchivedRun(cfg)
    root = ref.root / ("switch" if switch else "repeat")
    end, depth = len(ref.order), cfg.train_depth
    verified = read(root / "weights.json")
    checks = verified["checkpoints"]
    if (verified["evaluator"] != ref.evaluator or verified["evaluation"] != ref.protocol
            or len(set(verified["final"].values())) != 1
            or any(ref.checkpoint_hash(int(i)) != s["checkpoint_sha256"] for i, s in checks.items())):
        raise ValueError("Invalid deployed weights or test protocol.")
    reference = read(ref.root / "results.json")
    scores = {"original": reference["final"]}
    sources = {"original": ref.predictions(end, depth)}
    comparisons = {"original_to_fresh": ("original", "fresh"), "fresh_to_unchanged": PASSES}
    if switch:
        earlier = ref.root / "repeat"
        prev = read(earlier / "summary.json")
        if (prev["weights"]["final"]["initial"] != verified["final"]["initial"]
                or prev["weights"]["checkpoints"] != checks or prev["weights"]["evaluator"] != ref.evaluator):
            raise ValueError("Different weights or engine configuration across processes.")
        scores.update(first_fresh=prev["scores"]["fresh"], prior_original=reference["matrix"][str(end - 1)])
        sources.update(first_fresh=earlier / "fresh", prior_original=ref.predictions(end - 1, depth))
        comparisons.update(fresh_to_restored=("fresh", "restored"), between_fresh_processes=("first_fresh", "fresh"),
                           prior_original_to_prior=("prior_original", "prior"))
    for name in PASSES + (("restored", "prior") if switch else ()):
        row = read(root / f"{name}.json")[str(depth)]
        with patch.object(ref, "predictions", return_value=root / name):
            ref.validate_scores(row, end - 1 if name == "prior" else end, depth, root / f"{name}.json", complete=True)
        scores[name] = row
        sources[name] = root / name
    changes = {label: {} for label in comparisons}
    for task in ref.order:
        records = {}
        examples = run.evaluation_records(cfg, ref.manifest, task, depth)
        for name, row in scores.items():
            path = sources[name] / f"{task}.json"
            ARCHIVE.audit_predictions(path, task, examples, row[task])
            records[name] = read(path)
        for label, (a, b) in comparisons.items():
            changes[label][task] = diff(records[a], records[b])
    totals = {k: {f: sum(r[f] for r in tasks.values()) for f in next(iter(tasks.values()))}
              for k, tasks in changes.items()}
    averages = {k: mean(p["score"] for p in row.values()) for k, row in scores.items()}
    result = dict(model=model, bench=bench, weights=verified, averages=averages,
                  scores=scores, changes=changes, totals=totals)
    write_if_unset(root / "summary.json", result)
    run.event("repeat", model=model, bench=bench, averages=averages, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("bench", choices=BENCHMARKS)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare(args.model, args.bench, switch=args.switch)
    else:
        replay(args.model, args.bench, switch=args.switch)
