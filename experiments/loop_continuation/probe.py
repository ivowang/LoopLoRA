"""Run factual and hybrid teacher-forced chains and attach independently verified greedy events."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.long_training_retention.catalog import require, sha
from experiments.loop_correction.prefix import load_backend
from looplora.training import pack_examples
from . import generate, positions, routing


def score(backend, states, valid, y, c):
    z = backend.project(states[:, :-1][valid])
    fixed = positions.column(z, y)-positions.column(z, c)
    val, idx = z.topk(2, dim=1)
    best = torch.where(idx[:, 0] == y, val[:, 1], val[:, 0])
    return fixed, positions.column(z, y)-best.float()


@torch.no_grad()
def read_batch(router, batch, i, end, check):
    """Keep the factual prefix in memory only until the end of a microbatch."""
    backend = router.backend
    valid = batch.labels[:, 1:] != -100
    y = batch.labels[:, 1:][valid]
    project = lambda h: backend.project(h[:, :-1][valid])
    s3, s4, original = router.chain(batch, i, i)
    old = positions.readout(project(s3), project(s4), y)
    fields = dict(old)
    fields["oo"] = fields.pop("m")
    fields["target"] = y
    extra = ("third", "fourth", "second3", "second4", "tie_second3", "tie_second4")
    later = {name: [] for name in ("nn", "on", "no", "now_gap", "now_third", "on_gap",
                                   "no_gap", "current_c", "now_tie3", "now_tie4")}
    later.update({"new_" + name: [] for name in extra})
    for k in range(i+1, end+1):
        h3, h4, newer = router.chain(batch, k, k)
        now = positions.readout(project(h3), project(h4), y, old["c"])
        h_on = router.finish(original, k)
        h_no = router.finish(newer, i)
        if check:
            for prefix, last, prev, actual in ((i,k,s3,h_on), (k,i,h3,h_no)):
                d3, d4, _ = router.chain(batch, prefix, last)
                if not torch.equal(prev, d3) or not torch.equal(actual, d4):
                    raise ValueError(f"Hybrid does not reproduce full chain {prefix} / {last}")
        on, on_gap = score(backend, h_on, valid, y, old["c"])
        no, no_gap = score(backend, h_no, valid, y, old["c"])
        cols = dict(nn=now["m"], on=on, no=no, now_gap=now["gap"], now_third=now["third_gap"],
                    # Include every maximizer. topk's tie order can depend on the kernel.
                    on_gap=on_gap, no_gap=no_gap, current_c=now["m"] == now["gap"],
                    now_tie3=now["tie3"], now_tie4=now["tie4"])
        cols.update({"new_" + name: now[name] for name in extra})
        for key, value in cols.items():
            later[key].append(value)
    fields.update({key: torch.stack(val) for key, val in later.items()})
    data = {k: (v.int() if v.dtype == torch.long else v).cpu().numpy() for k, v in fields.items()}
    require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite logits")
    return data


def driver():
    return {Path(mod.__file__).name: sha(mod.__file__) for mod in (positions, routing, generate)} | {
        "probe.py": sha(__file__)}


def trajectory(examples, rows, tok, arm, i, split, db):
    data = positions.metadata(rows, examples, tok, db[i, i]["cap"])
    labels, wrong, tokens, receipt = [], [], [], []
    for k in range(i, 11):
        flags, outputs, meta = generate.verify_labels(arm, k, i, split, rows, db[k, i], tok)
        mismatch = [positions.divergence(x.target_ids, pred["token_ids"])
                    for x, pred in zip(examples, outputs, strict=True)]
        labels.append(flags)
        wrong.append([e[0] for e in mismatch])
        tokens.append([e[1] for e in mismatch])
        receipt.append(meta["sha256"])
    data.update(passed=np.asarray(labels, dtype=np.int8), first=np.asarray(wrong, dtype=np.int32),
                emitted=np.asarray(tokens, dtype=np.int32))
    return data, receipt


def offsets(data, indices):
    ends = np.cumsum(data["length"], dtype=np.int64)
    return np.concatenate([np.arange(ends[j]-data["length"][j], ends[j]) for j in indices])


@torch.no_grad()
def direct_native(backend, state, batch):
    with routing.deploy.install_native(backend, state, "inflora", 4):
        return backend.hidden_at_depths(batch.ids, batch.attention, (3, 4))


@torch.no_grad()
def verify_factual(router, weights, examples, device):
    """Compare both readouts on all stages to the existing native evaluation installer."""
    backend = router.backend
    batch = pack_examples(examples, backend.tokenizer.pad_token_id, device)
    for k, state in weights.items():
        a, b = direct_native(backend, state, batch)
        with router.installed():
            h3, h4, _ = router.chain(batch, k, k)
        require(torch.equal(a, h3) and torch.equal(b, h4), "Unmatched factual trajectory")


def save_npz(path, arrays):
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(path) as tmp, tmp.open("wb") as write:
        np.savez_compressed(write, **arrays)


def panel(router, examples, rows, db, arm, split, i, out, device):
    from experiments.ouro_crg_full_sft.common import write
    tok = router.backend.tokenizer
    meta, sources = trajectory(examples, rows, tok, arm, i, split, db)
    identity = dict(arm=arm, split=split, i=i, sources=sources, weights=router.hashes,
                    driver=driver(), n=len(rows), task=db[i, i]["task"])
    # JSON serializes the keys of the checkpoint map as strings.
    identity = json.loads(json.dumps(identity))
    target = out / f"{split}-{i}.npz"
    receipt = target.with_suffix(".json")
    if receipt.exists():
        prev = json.loads(receipt.read_bytes())
        require(prev["identity"] == identity and sha(target) == prev["sha"], "Stale intervention file")
        return prev
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    seen = np.zeros(len(meta["q"]), bool)
    for idx, ids in enumerate(positions.batches(examples)):
        batch = pack_examples([examples[j] for j in ids], tok.pad_token_id, device)
        values = read_batch(router, batch, i, 10, idx == 0)
        subset = offsets(meta, ids)
        require(not seen[subset].any(), "Repeated token")
        seen[subset] = True
        for key, v in values.items():
            if idx == 0:
                meta[key] = np.empty((*v.shape[:-1], len(seen)), dtype=v.dtype)
            meta[key][..., subset] = v
    require(seen.all() and np.array_equal(meta["target"], np.concatenate([x.target_ids for x in examples])),
            "Misaligned answer tokens")
    repair, stable = positions.eligible(meta["q"], meta)
    pick = positions.sample_positions(meta["q"], repair, [x.decode() for x in meta["group"]])
    meta.update(repair=repair, stable=stable, pick=pick)
    require(np.all(meta["oo"][repair] > 0) and np.all(meta["c"] != meta["target"]), "Invalid competitors")
    elapsed = time.monotonic()-t
    save_npz(target, meta)
    result = dict(identity=identity, seconds=elapsed, peak=torch.cuda.max_memory_allocated(),
                  calls_checked=2*(10-i), batches=idx+1, positions=len(seen), picked=int(pick.sum()),
                  repairs=int(repair.sum()), sha=sha(target))
    write(receipt, result)
    print(arm, split, i, len(seen), f"{elapsed:.1f}s", flush=True)
    return result


def run(arm, check_only=False):
    from experiments.ouro_crg_full_sft.common import lock, write
    from experiments.ouro_crg_full_sft.model import encoded
    start = time.monotonic()
    pools, db = generate.panel_source(arm)
    device = torch.device("cuda", 0)
    out = generate.root() / "probe" / arm
    with lock(out / "worker.lock"), load_backend(generate.TAG) as backend:
        weights = routing.states(arm, db)
        router = routing.Routing(backend, weights, db)
        backend.model.eval()
        cases = encoded(backend.tokenizer, pools["train"][2][:8])
        verify_factual(router, weights, cases, device)
        print("Verified 10 factual projections and both readouts", flush=True)
        with router.installed():
            if check_only:
                b = pack_examples(cases, backend.tokenizer.pad_token_id, device)
                read_batch(router, b, 1, 10, True)
                print("18 manual switches exactly reproduce direct interventions")
                return
            records = []
            for split in ("train", "dev"):
                for i in range(1, 10):
                    rows = pools[split][i-1]
                    examples = encoded(backend.tokenizer, rows)
                    records.append(panel(router, examples, rows, db, arm, split, i, out, device))
        summary = dict(arm=arm, factual=10, records=records, elapsed=time.monotonic()-start, driver=driver(),
                       gpu=str(torch.cuda.get_device_properties(0).uuid), torch=str(torch.__version__))
        write(out / "complete.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=generate.ARMS)
    cli.add_argument("--check-only", action="store_true")
    run(**vars(cli.parse_args()))
