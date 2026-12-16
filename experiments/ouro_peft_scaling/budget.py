"""Independently derive token counts and the effective CE coefficient of each task."""

from collections import Counter
import csv
import gzip
import json
import math

from experiments.ouro_crg_full_sft.common import CONTEXT, atomic, digest, sha, snapshot
from .protocol import (
    CAPS, CL, EPOCH, MIX, N, TASKS, calibration, inputs, jobs, plan, require,
    run, validate,
)


def tokenize():
    from tokenizers import Tokenizer
    path = snapshot()/"tokenizer.json"
    tok = Tokenizer.from_file(str(path))

    def size(text):
        # BOS for prompts, EOS for answers.
        return len(tok.encode(text, add_special_tokens=False).ids)+1

    train, dev = inputs("train"), inputs("dev")
    data = {}
    for t in TASKS:
        lengths = [[size(r["prompt"]), size(r["target"])] for r in train[t]]
        limit = max(size(r["prompt"])+CAPS[t] for r in dev[t])
        require(max(max(map(sum, lengths)), limit) <= CONTEXT, f"Truncated input {t}")
        data[t] = dict(ids=digest([r["id"] for r in train[t]]), lengths=lengths, dev_limit=limit)
    return dict(tokenizer_sha256=sha(path), tasks=data)


def load_lengths(root):
    data = json.loads(gzip.decompress((root/"lengths.json.gz").read_bytes()))
    lengths = {}
    for t, rows in inputs("train").items():
        item = data["tasks"][t]
        require(item["ids"] == digest([r["id"] for r in rows]) and len(item["lengths"]) == EPOCH
                and all(0 < p and 0 < y and p+y <= CONTEXT for p, y in item["lengths"])
                and item["dev_limit"] <= CONTEXT, "Invalid lengths")
        lengths[t] = item["lengths"]
    require(sum(y for seq in lengths.values() for _, y in seq) == 288549, "Full pass token count")
    return lengths


def counts(batch, lengths):
    rows = [lengths[t][i] for t, i in batch]
    sizes = list(map(sum, rows))
    return dict(examples=len(batch), tokens=sum(y for p, y in rows),
                unpadded=sum(sizes), padded=len(batch)*max(sizes))


def csv_file(path, rows):
    with atomic(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compute(lengths):
    check = {row["examples"]: row for row in validate()}
    volumes, shares = [], []
    for arm, budget, step in jobs():
        sums, coeff, labels = Counter(), Counter(), Counter()
        per = budget//N
        cal_samples = cal_tokens = 0
        for batch in plan(arm)[:step]:
            stats = counts(batch, lengths)
            require(stats["padded"] <= 8192, "Excessive batch")
            sums.update(stats)
            for t, i in batch:
                labels[t] += lengths[t][i][1]
                coeff[t] += lengths[t][i][1] / stats["tokens"]
        require(math.isclose(sum(coeff.values()), step) and sums["examples"] == budget, "Invalid shares")
        for t in TASKS:
            idx = calibration(arm, t) if arm != MIX else ()
            cal_samples += len(idx)
            cal_tokens += sum(lengths[t][i][1] for i in idx)
            shares.append(dict(arm=arm, examples=budget, task=t, task_examples=per,
                               target_tokens=labels[t], mean_ce_share_pct=round(100*coeff[t]/step, 9)))
        if arm != MIX:
            require(all(math.isclose(c/step, 1/N) for c in coeff.values()), "Unexpected CL shares")
        else:
            require(len(labels) == N and set(coeff) == set(TASKS), "Missing task")
        volumes.append(dict(arm=arm, examples=budget, per_task=per, epochs=per/EPOCH, updates=step,
                            target_tokens=sums["tokens"], prompt_tokens=sums["unpadded"]-sums["tokens"],
                            padded_tokens=sums["padded"], calibration_rows=cal_samples,
                            calibration_target_tokens=cal_tokens, order_sha256=check[budget]["ordered_rows"]))
    for a, b in zip(volumes[::2], volumes[1::2], strict=True):
        require(b["arm"] == CL[a["examples"]] and all(a[k] == b[k] for k in
                ("examples", "target_tokens", "prompt_tokens", "order_sha256", "updates")),
                "Unmatched token budget")
    return volumes, shares


if __name__ == "__main__":
    root = run()
    content = json.dumps(tokenize(), separators=(",", ":"), sort_keys=True).encode()
    path = root/"lengths.json.gz"
    if path.exists():
        require(gzip.decompress(path.read_bytes()) == content, "Tokenization changed")
    else:
        with atomic(path) as tmp:
            tmp.write_bytes(gzip.compress(content, mtime=0))
    volumes, shares = compute(load_lengths(root))
    for row in volumes:
        print(*(row[k] for k in ("arm", "examples", "updates", "target_tokens", "padded_tokens")))
