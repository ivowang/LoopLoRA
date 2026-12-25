"""Read-only, offline oracle. Measure signed margins at precisely the calibrated positions.

No evaluation state is consumed by the trainer. Only group-level statistics leave this process.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json
from statistics import fmean

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from looplora.training import _autocast, microbatches, target_logits
from .check import load
from .deploy import checkpoint, manifest
from .learn import replay_steps
from .prefix import load_backend, load_prefix, root


@torch.no_grad()
def read_positions(logits, gold, lengths, eos, original=None):
    """On exit, fix answer positions and competitors. On revisit, also recompute max non-gold."""
    require(len(gold) == sum(lengths) == len(logits), "Mismatched answer lengths")
    scores, ids = logits.topk(2, dim=-1)
    other = (ids[:, 0] == gold).long()
    best = scores.gather(1, other[:, None]).flatten()
    rival = ids.gather(1, other[:, None]).flatten()
    positive = logits.gather(1, gold[:, None]).flatten().float()
    actual = positive - best.float()
    if original is None:
        which = actual > 0
        fixed = actual
        changed = torch.zeros_like(which)
    else:
        require(len(original) == len(lengths), "Answer count changed")
        keep = [False] * len(gold)
        old = [0] * len(gold)
        start = 0
        labels = gold.tolist()
        for size, answer in zip(lengths, original, strict=True):
            for obs in answer:
                j = start + obs[0]
                require(0 <= obs[0] < size and labels[j] == obs[1], "Selection lost its target")
                keep[j], old[j] = True, obs[2]
            start += size
        which = torch.tensor(keep, device=logits.device)
        rival = torch.tensor(old, device=logits.device)
        fixed = positive - logits.gather(1, rival[:, None]).flatten().float()
        changed = actual < fixed
    fields = [v.tolist() for v in (which, gold, rival, fixed, actual, changed)]
    answers = []
    start = 0
    for size in lengths:
        answers.append([(j-start, fields[1][j], fields[2][j], fields[1][j] == eos,
                         fields[3][j], fields[4][j], fields[5][j])
                        for j in range(start, start+size) if fields[0][j]])
        start += size
    return answers


def summarize(selected, observed):
    require([[z[:4] for z in a] for a in selected] == [[z[:4] for z in a] for a in observed],
            "Different answer positions")
    tokens = [x for a in observed for x in a]
    out = dict(answers=len(selected), covered=sum(bool(x) for x in observed),
               selected=len(tokens), eos=sum(x[3] for x in tokens),
               changed_competitor=sum(x[6] for x in tokens), lost=sum(x[5] <= 0 for x in tokens),
               lost_eos=sum(x[3] and x[5] <= 0 for x in tokens))
    if not tokens:
        return dict(out, reference=None, fixed_delta=None, actual_delta=None, answers_down=0)

    def means(rows, column):
        return [fmean(x[column] for x in a) for a in rows if a]

    origin, fixed, actual = means(selected, 5), means(observed, 4), means(observed, 5)
    return dict(out, reference=fmean(origin), fixed_delta=fmean(fixed)-fmean(origin),
                actual_delta=fmean(actual)-fmean(origin),
                answers_down=sum(b < a for a, b in zip(origin, actual, strict=True)))


@torch.no_grad()
def restore(t, state):
    keys = list(t.e.layers)
    manifest(state, "ours", keys, t.e.depth)
    for i, key in enumerate(keys):
        payload, = state["factors"][key]["all"]["branches"]
        branch, = t.e.layers[key].parts["all"].branches
        branch.a.copy_(payload["a"])
        branch.b.copy_(payload["b"])
        t.cs[i].copy_(state["c"][i])


@torch.no_grad()
def measure(t, rows, selected=None):
    cfg = t.e.cfg
    out = []
    t.backend.model.eval()
    with t.backend.calibration_context(), replay_steps(t.backend):
        for part in microbatches(rows, cfg["calibration_batch"], cfg["microbatch_tokens"]):
            batch = t.pack(part)
            with _autocast(t.e.bank, t.device):
                logits, gold = target_logits(t.backend, batch, t.e.depth)
            ref = None if selected is None else selected[len(out):len(out)+len(part)]
            out.extend(read_positions(logits, gold, [len(x.target_ids) for x in part],
                                      t.backend.tokenizer.eos_token_id, ref))
            del logits
    return out


def run(tag, n, origins=None, at=None, method="ours"):
    from experiments.ouro_crg_full_sft.common import log, read, write
    from experiments.inflora_scaling import protocol as p, engine
    src = root()/method/tag/str(n)
    dest = root()/"margins"/method/tag/str(n)
    plan = p.plan(tag, n)
    names = p.settings(tag)[2]
    last = len(names)
    cfg = read(src/"manifest.json")
    signature = digest(cfg)

    @lru_cache(maxsize=None)
    def stage(k):
        info = read(src/f"stage-{k}.json")
        require(info["signature"] == signature and info["stage"] == k, "Mismatched stage")
        return info

    @lru_cache(maxsize=None)
    def state(k):
        a, key = checkpoint(method, tag, n, k)
        require(stage(k)["weights"] == key, "Mismatched weights")
        return a

    _, native = load_prefix(tag, n)
    with load_backend(tag) as backend:
        data = engine.train_data(tag, backend)
        t = load(tag, backend, native)
        start = 0
        for i in range(1, last):
            if origins and i > max(origins):
                break
            meta = stage(i)
            positions = []
            for row in meta["calibration"]:
                positions.append(start if row["retained"] else None)
                start += int(row["retained"])
            if origins and i not in origins:
                continue
            require(len(positions) == 4 and meta["cal_ids"] == digest(plan.cal[i-1]),
                    "Wrong calibration panel")
            rows = [data[i-1][j] for j in plan.cal[i-1]]
            require(len(rows) == 128, "Expected four groups of 32")
            todo = []
            for k in sorted(set(at or [i+1, last])):
                require(i < k <= last, "Not a subsequent stage")
                file = dest/f"stage-{i}-to-{k}.json"
                source = dict(signature=signature, method=method, tag=tag, n=n, task=names[i-1], origin=i,
                              k=k, original=meta["weights"], evaluated=stage(k)["weights"],
                              script=sha(__file__), ids=meta["cal_ids"])
                if file.exists():
                    prior = read(file)
                    require(prior["source"] == source and digest(prior["groups"]) == prior["digest"],
                            "Stale oracle record")
                else:
                    todo.append((k, file, source))
            if not todo:
                continue
            restore(t, state(i))
            reference = measure(t, rows)
            for k, file, source in todo:
                restore(t, state(k))
                observed = measure(t, rows, reference)
                groups = []
                for j, (old, pos) in enumerate(zip(meta["calibration"], positions, strict=True)):
                    sl = slice(32*j, 32*(j+1))
                    r = summarize(reference[sl], observed[sl])
                    require(r["selected"] == old["selected"] and r["covered"] == old["covered"]
                            and r["eos"] == old["selected_eos"]
                            and (pos is None or abs(r["reference"]-old["margin"]) < 1e-5),
                            "Replay did not reproduce the calibrated margin")
                    predicted = None if pos is None else stage(k)["b"][pos]
                    groups.append(dict(r, predicted=predicted, group=j+1))
                write(file, dict(source=source, groups=groups, digest=digest(groups)))
                active = [g for g in groups if g["covered"]]
                log("offline_margins", tag=tag, n=n, origin=i, k=k,
                    selected=sum(g["selected"] for g in active), lost=sum(g["lost"] for g in active),
                    **{key:fmean(r[key] for r in active) if active else None
                       for key in ["predicted", "actual_delta", "fixed_delta"]})


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("n", type=int)
    cli.add_argument("--origins", type=int, nargs="+")
    cli.add_argument("--at", type=int, nargs="+")
    cli.add_argument("--method", choices=["ours", "plain", "shared"], default="ours")
    run(**vars(cli.parse_args()))
