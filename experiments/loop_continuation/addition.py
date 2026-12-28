"""Full-vocabulary additive control on held-out, confirmed first-deviation positions."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import evidence, factorial, generate, positions
from .evidence import check


@torch.no_grad()
def evaluate(logits, y, w):
    """Order is nn, on, no, oo. Recompute the top and the best non-target AFTER adding."""
    check(logits.ndim == 3 and logits.shape[0] == 4 and logits.shape[2] >= 2 and
          y.shape == w.shape == (logits.shape[1],), "Unexpected logits")
    check(torch.isfinite(logits).all() and (y != w).all() and (y >= 0).all() and (w >= 0).all(),
          "Invalid score or comparison")
    z = logits.double()
    add = z[1] + z[2] - z[3]
    z = torch.cat((z, add.unsqueeze(0)), dim=0)
    v, t = z.topk(2, dim=2)
    first = t[:, :, 0]
    unique = v[:, :, 0] > v[:, :, 1]
    check((unique[0] & (first[0] == w) & unique[3] & (first[3] == y)).all(),
          "Factual error or exit projection mismatch")
    index = torch.arange(y.numel(), device=y.device)
    ref = z[:, index, y]
    gap = ref - torch.where(first == y, v[:, :, 1], v[:, :, 0])
    fixed = ref - z[:, index, w]
    check((gap <= fixed).all() and torch.equal(gap[0], fixed[0]), "Invalid rival margin")
    labels = torch.where(~unique[4], 3, torch.where(first[4] == y, 0, torch.where(first[4] == w, 1, 2)))
    values = torch.cat((gap, fixed)).T.tolist()
    fields = [f"{kind}_{key}" for kind in ("gap", "fixed") for key in ("nn", "on", "no", "oo", "add")]
    return [dict(top=("correct", "same", "other", "tie")[n], **dict(zip(fields, row, strict=True)))
            for n, row in zip(labels.tolist(), values, strict=True)]


@torch.no_grad()
def collect(router, i, d, examples, emitted):
    from looplora.training import pack_examples
    cases = factorial.cases(d, i)
    check(np.array_equal([len(x.target_ids) for x in examples], d["length"]), "Mismatched targets")
    device = torch.device("cuda", 0)
    backend = router.backend
    results = {}
    old_batches = old_rows = batches = rows = 0
    start = time.monotonic()
    for group in positions.batches(examples):
        active = [(k, q) for k, q in cases if q in group]
        if not active:
            continue
        batch = pack_examples([examples[q] for q in group], backend.tokenizer.pad_token_id, device)
        lengths = d["length"][group]
        offsets = dict(zip(group, np.cumsum(lengths)-lengths, strict=True))
        valid = batch.labels[:, 1:] != -100
        targets = batch.labels[:, 1:][valid]
        check(len(targets) == lengths.sum(), "Packed target lengths differ")
        _, old, old_input = router.chain(batch, i, i)
        # Keep exactly the original projection shape, including other examples in this microbatch.
        old_logits = backend.project(old[:, :-1][valid])
        old_batches += 1
        old_rows += len(group)
        for k in sorted({k for k, q in active}):
            keys = [key for key in active if key[0] == k]
            idx = torch.tensor([int(offsets[q]+cases[k, q]["pos"]) for _, q in keys], device=device)
            w = torch.tensor([int(emitted[k-i, q]) for _, q in keys], device=device)
            y = targets.index_select(0, idx)
            check(y.tolist() == [examples[q].target_ids[cases[k, q]["pos"]] for _, q in keys],
                  "Packed reference words differ")

            def project(h):
                return backend.project(h[:, :-1][valid]).index_select(0, idx)

            _, new, new_input = router.chain(batch, k, k)
            logits = torch.stack((project(new), project(router.finish(old_input, k)),
                                  project(router.finish(new_input, i)), old_logits.index_select(0, idx)))
            metrics = evaluate(logits, y, w)
            for key, values in zip(keys, metrics, strict=True):
                controls = [values["gap_" + name] for name in ("nn", "on", "no", "oo")]
                check(key not in results and np.array_equal(controls, cases[key]["checks"]),
                      "Failed to reproduce the four physical configurations")
                results[key] = dict(i=i, k=k, q=int(key[1]), pos=int(cases[key]["pos"]), **values)
            del logits, new, new_input
            batches += 1
            rows += len(group)
        del old, old_input, old_logits
    check(results.keys() == cases.keys(), "Missing comparisons")
    timing = dict(i=i, pairs=len(results), full=old_batches+batches, last=2*batches,
                  full_rows=old_rows+rows, last_rows=2*rows, elapsed=time.monotonic()-start)
    print(i, len(results), timing["full"], timing["last"], round(timing["elapsed"], 3), flush=True)
    return [results[key] for key in sorted(results)], timing


def run(arm):
    from experiments.ouro_crg_full_sft.common import lock
    from experiments.ouro_crg_full_sft.model import encoded
    from experiments.loop_correction.prefix import load_backend
    from . import probe, routing
    start = time.monotonic()
    dest = generate.root() / "addition" / arm
    doc = evidence.read(evidence.RECORDS / f"{arm}-probe.json")
    check(doc["driver"] == probe.driver(), "Unmatched factual program")
    panels, _ = evidence.load(arm, "dev", False)
    pools, db = generate.panel_source(arm)
    sources = {r["identity"]["i"]: r["sha"] for r in doc["records"] if r["identity"]["split"] == "dev"}
    rows, steps = [], []
    with lock(dest / "worker.lock"), load_backend(generate.TAG) as backend:
        check(not (dest / "complete.json").exists(), "Completed additive control already exists")
        router = routing.Routing(backend, routing.states(arm, db), db)
        torch.cuda.reset_peak_memory_stats()
        backend.model.eval()
        with router.installed():
            for i, d in panels.items():
                raw = pools["dev"][i-1]
                evidence.check_prompts(d, raw)
                path = generate.root() / "probe" / arm / f"dev-{i}.npz"
                check(evidence.sha(path) == sources[i], "Changed factual errors")
                with np.load(path, allow_pickle=False) as data:
                    emitted = data["emitted"]
                obs, step = collect(router, i, d, encoded(backend.tokenizer, raw), emitted)
                rows.extend(obs)
                steps.append(step)
        evidence.write(dest / "complete.json", dict(arm=arm, source=doc["files"]["dev"],
                       driver=probe.driver(), program=evidence.sha(Path(__file__)),
                       factorial=evidence.sha(Path(factorial.__file__)), steps=steps, rows=rows,
                       elapsed=time.monotonic()-start, peak=torch.cuda.max_memory_allocated(),
                       torch=str(torch.__version__)))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("arm", choices=generate.ARMS)
    run(arg.parse_args().arm)
