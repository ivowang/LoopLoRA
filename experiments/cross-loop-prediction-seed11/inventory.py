"""Check all offline moments, permutations, sampling receipts and probe factors on CPU."""

from argparse import ArgumentParser
import csv
from math import isfinite
from statistics import mean

import torch
from looplora.backends import model_snapshot

from . import probes, history
from .common import HERE, artifact, cal, examples, inp, op
from .mechanism import PRIMARY, EXTRA, derangements

REPORT = HERE / "report"


def table(dest, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty export.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            if set(r) != set(rows[0]):
                raise ValueError("Missing column in " + str(dest))
            w.writerow(r)


def check_branch(layer, name, keys, expected):
    rule = name.removeprefix("arch_")
    if list(layer) != keys:
        raise ValueError("Unexpected probe targets.")
    norm = 0.0
    for a, b, r, first in layer.values():
        if a.shape[0] != 8 or b.shape[1] != 8 or r.shape != (8, 8) or first != (rule == "all"):
            raise ValueError("Incorrect rank or first-write gate.")
        if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in (a, b, r)):
            raise ValueError("Non-finite or non-FP32 probe.")
        if rule in ("current", "state", "all") and torch.count_nonzero(r):
            raise ValueError("Unexpected lag dependence.")
        if rule == "diff" and not torch.equal(r, torch.eye(8)):
            raise ValueError("Incorrect direct difference.")
        norm += op.energy(a.double(), b.double())
    if not 0 < norm or not isfinite(norm):
        raise ValueError("Degenerate effective matrix.")
    if rule == "current":  # (I-RL)A has been folded into the stored factor.
        return 0.0
    error = abs(norm / expected - 1.0)
    if error > 2e-6:
        raise ValueError("Wrong per-switch injection scale.")
    return error


def sample(pair, tokenizer, calibration):
    split = "calibration" if calibration else "train"
    stage = pair.i if calibration else pair.k
    rows, x = examples(pair.model, pair.bench, stage, split, tokenizer)
    budget = ((3072 if pair.model == "ouro" else 2048), 32) if calibration else cal.BUDGET[pair.model]
    batches = cal.partition([len(y.ids) for y in x], *budget)
    return [
        (rows[j]["id"], len(x[j].ids) - len(x[j].target_ids), len(x[j].target_ids))
        for batch in batches
        for j in batch
    ]


def switch(pair, tokenizer):
    m, b, i = pair.model, pair.bench, pair.i
    path = artifact(m, b, i)
    h = history.receipt(m, b, i)
    for kind in ("exact", "summary"):
        inp.require_digest(path / (kind + ".pt"), h[kind])
    bank, p = probes.load(pair)
    if (
        set(bank) != set((*PRIMARY, *EXTRA, *probes.ARCHIVE))
        or set(p["history"]) != {str(j) for j in range(1, i + 1)}
        or h["samples"] != 128
        or p["samples"] != 128
    ):
        raise ValueError("Incomplete switch.")
    hist = sample(pair, tokenizer, True)
    grad = sample(pair, tokenizer, False)
    if (
        inp.ids_hash([x[0] for x in hist]) != h["ids_sha256"]
        or inp.ids_hash([x[0] for x in grad]) != p["ids"]
        or sum(u + v for k, u, v in hist) != h["tokens"]
        or sum(v for k, u, v in grad) != p["tokens"]
    ):
        raise ValueError("Sample or token count mismatch.")
    _, audit = derangements(hist, pair.depth - 1, f"{b}-{i}")
    if audit != h["permutation"]:
        raise ValueError("Different randomizations.")
    energy = sum(op.energy(*pair.delta[k]) for k in pair.keys)
    max_error = max(check_branch(layer, name, pair.keys, energy) for name, layer in bank.items())
    for arm in PRIMARY:
        if not all(torch.equal(bank["state"][k][0], bank[arm][k][0]) for k in pair.keys if arm != "current"):
            raise ValueError("Wrong initial input factor.")
    diag = p["diagnostics"]["initial"]
    return dict(
        model=m,
        bench=b,
        i=i,
        recent=pair.order[i - 1],
        new=pair.order[i],
        layers=len(pair.keys) // 2,
        calibration_examples=h["samples"],
        calibration_tokens=h["tokens"],
        train_examples=p["samples"],
        supervised_tokens=p["tokens"],
        variance=mean(h["variance"]),
        unshuffled_fraction=sum(x["fixed"] for x in audit) / sum(x["n"] for x in audit),
        same_sequence=mean(x["same_sequence"] for x in audit),
        same_offset=mean(x["same_offset"] for x in audit),
        branch_energy=energy,
        scale_error_max=max_error,
        condition_max=max(diag["cond"]["mm"]),
        condition_exact_max=max(diag["cond"]["full"]),
        norm_paired=mean(diag["norm"]["paired"]),
        norm_exact=mean(diag["norm"]["exact"]),
        norm_shuffle=mean(diag["norm"]["shuffle"]),
        history_s=h["seconds"],
        probes_s=p["seconds"],
        peak_gib=max(p["peak"], h["peak"]) / 2**30,
        old_sha256=p["identity"]["old"],
        updated_sha256=p["identity"]["updated"],
        calibration_ids_sha256=h["ids_sha256"],
        gradient_ids_sha256=p["ids"],
        history_sha256=inp.sha(path / "history.json"),
        factors_sha256=p["sha256"],
        probes_sha256=inp.sha(path / "probes.json"),
    )


def main():
    from transformers import AutoTokenizer

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=inp.MODELS)
    model = cli.parse_args().model
    torch.set_num_threads(3)
    folder = model_snapshot(model, inp.config(model, "trace").cache_dir)
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=True)
    cells = []
    for bench, i in cal.stages(model, []):
        rec = switch(op.Pair(model, bench, i, i + 1), tok)
        print(model, bench, i, rec["calibration_tokens"], rec["supervised_tokens"], flush=True)
        cells.append(rec)
    table(REPORT / ("inventory-" + model + ".csv"), cells)


if __name__ == "__main__":
    main()
