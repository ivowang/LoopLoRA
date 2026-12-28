"""Determine positions at exit from a single trajectory; never select on future behavior."""
import hashlib
import random
import unicodedata

import numpy as np


def prompt_group(text):
    norm = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(norm.encode()).hexdigest()


def divergence(target, generated):
    """First deviation on the reference including EOS. Absence of a token is -1."""
    for t, (y, w) in enumerate(zip(target, generated)):
        if y != w:
            return t, w
    n = min(len(target), len(generated))
    return n, generated[n] if n < len(generated) else -1


def column(logits, ids):
    return logits.gather(1, ids[:, None]).squeeze(1).float()


def readout(z3, z4, y, c=None):
    """Compute signed margins using the top NON-target even if y is already wrong."""
    import torch
    val3, idx3 = z3.topk(3, dim=1)
    val4, idx4 = z4.topk(3, dim=1)
    third = idx3[:, 0]
    rival = torch.where(idx4[:, 0] == y, idx4[:, 1], idx4[:, 0])
    target = column(z4, y)
    if c is None:
        c = torch.where(third == y, rival, third)
    return dict(
        c=c, rival=rival, m=target-column(z4, c), gap=target-column(z4, rival),
        third=third, fourth=idx4[:, 0], second3=idx3[:, 1], second4=idx4[:, 1],
        tie_second3=val3[:, 1] == val3[:, 2], tie_second4=val4[:, 1] == val4[:, 2],
        tie3=val3[:, 0] == val3[:, 1], tie4=val4[:, 0] == val4[:, 1],
        tie_rival=(val4[:, 1] == val4[:, 2]) & (idx4[:, 0] == y),
        third_gap=column(z3, y)-column(z3, torch.where(third == y, idx3[:, 1], third)),
    )


def eligible(q, old):
    """Only a strict correct fourth-round prefix can introduce a correction event."""
    if len(q) == 0 or q[0] != 0 or not np.isin(np.diff(q), (0, 1)).all():
        raise ValueError("Expected contiguous, nonempty questions")
    hit = old["gap"] > 0
    off = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    err = np.r_[0, np.cumsum(~hit)]
    prefix = (err[1:] == err[off][q])
    repair = prefix & (old["third_gap"] < 0) & ~old["tie3"]
    stable = prefix & (old["third_gap"] > 0)
    return repair, stable


def sample_positions(q, mask, groups):
    """Uniform independent draw per question, constant across evaluation stages and arms."""
    if len(groups) != q[-1] + 1:
        raise ValueError("Wrong number of draw keys")
    dst = np.zeros(len(q), bool)
    idx = np.flatnonzero(mask)
    if len(idx):
        by = np.split(idx, np.flatnonzero(np.diff(q[idx])) + 1)
        for ids in by:
            rng = random.Random("loop-continuation/101/" + groups[q[ids[0]]])
            dst[ids[rng.randrange(len(ids))]] = True
    return dst


def metadata(rows, examples, tok, cap):
    from looplora.training import prompt_ids
    lens = [len(x.target_ids) for x in examples]
    groups = [prompt_group(row["prompt"]) for row in rows]
    for x, row in zip(examples, rows, strict=True):
        if x.ids[:-len(x.target_ids)] != prompt_ids(tok, row["prompt"], 2048-cap):
            raise ValueError("Teacher forcing must use the generation prompt")
        if x.target_ids[-1] != tok.eos_token_id or tok.eos_token_id in x.target_ids[:-1]:
            raise ValueError("Unexpected EOS layout")
    return dict(q=np.repeat(np.arange(len(rows), dtype=np.int32), lens),
                pos=np.concatenate([np.arange(n, dtype=np.int32) for n in lens]),
                length=np.array(lens, dtype=np.int32), group=np.array(groups, dtype="S64"))


def batches(examples, max_tokens=6144, max_rows=64):
    """Stable length buckets. The same shapes go through all four interventions."""
    batch = []
    for q in sorted(range(len(examples)), key=lambda j: len(examples[j].ids)):
        width = len(examples[q].ids)
        if batch and ((len(batch)+1)*width > max_tokens or len(batch) >= max_rows):
            yield batch
            batch = []
        batch.append(q)
    if batch:
        yield batch
