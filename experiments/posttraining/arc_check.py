"""Post-hoc sensitivity analysis on the same ARC development questions only."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import time

import numpy as np

from .analytics import paired
from .common import digest, root, sha, write
from .records import ARMS, DEV, panel_scores, read

SUITE = DEV[-1]
POINTS = ["start", *[f"{a}-{s:03d}" for a in ARMS for s in (64, 128, 192)]]
FIELDS = ("original", "accuracy", "choose_D", "wrong_D", "invariant", "always_correct")


def rotate(raw, r):
    texts, labels = (list(raw["choices"][k]) for k in ("text", "label"))
    if r not in range(4) or len(texts) != 4 or len(set(labels)) != 4 or len(labels) != 4:
        raise ValueError("Expected four distinct labels and a legal rotation")
    g = labels.index(raw["answerKey"])
    return {
        **raw,
        "answerKey": labels[(g + r) % 4],
        "choices": {"label": labels, "text": texts[-r:] + texts[:-r]},
    }


def flagged(raw):
    return any(
        re.search(r"(?i)\b(above|below|former|latter|choices?|options?)\b", v)
        or re.search(r"\b[A-D]\s+(and|or|through|to)\s+[A-D]\b|\b[A-D][.)]\s", v)
        for v in raw["choices"]["text"]
    )


def measures(gold, predictions):
    g, x = np.asarray(gold), np.asarray(predictions)
    if (
        not g.size
        or g.ndim != 1
        or x.shape != (len(g), 4)
        or not np.isin(g, np.arange(4)).all()
        or not np.isin(x, np.arange(4)).all()
    ):
        raise ValueError("One valid choice per rotation required")
    mapped = (x - np.arange(4)) % 4
    hit = mapped == g[:, None]
    return dict(
        original=hit[:, 0].astype(float),
        accuracy=hit.mean(axis=1),
        choose_D=(x == 3).mean(axis=1),
        wrong_D=((x == 3) & ~hit).sum(axis=1) / 3,
        invariant=(mapped == mapped[:, 0:1]).all(axis=1).astype(float),
        always_correct=hit.all(axis=1).astype(float),
    )


def time_changes(old, new):
    if (
        any(old[k] != new[k] for k in ("uid", "answer"))
        or len(set(old["uid"])) != len(old["answer"])
        or len(old["uid"]) != len(old["answer"])
    ):
        raise ValueError("Questions or labels differ")
    a, b = (measures(r["answer"], r["predicted"]) for r in (old, new))
    return [dict(metric=k, **paired(b[k], a[k])) for k in FIELDS]


def original_changes(gold, first, middle, last):
    g, a, b, c = map(np.asarray, (gold, first, middle, last))
    if g.ndim != 1 or not len(g) or any(v.shape != g.shape for v in (a, b, c)):
        raise ValueError("Panel shape differs")
    changed = a != b
    lost = (a == g) & (b != g)
    return dict(
        changed=int(changed.sum()),
        to_D=int((changed & (b == 3)).sum()),
        from_D=int((changed & (a == 3)).sum()),
        lost=int(lost.sum()),
        lost_to_D=int((lost & (b == 3)).sum()),
        recovered=int((lost & (c == g)).sum()),
        reverted=int((changed & (a == c)).sum()),
        gained=int(((a != g) & (b == g)).sum()),
        wrong_changed=int((changed & (a != g) & (b != g)).sum()),
    )


def panel_input(tok):
    from .external import arc_dev, examples, choice
    from .decode import prompt_ids

    rows = list(examples(SUITE, tok, True))
    raw = arc_dev()
    if len(rows) != 297 or len({r["uid"] for r in rows}) != 297:
        raise ValueError("Wrong ARC development split")
    variants = [rows, [], [], []]
    mask = []
    for i, (x, row) in enumerate(zip(raw, rows, strict=True)):
        if len(row["allow"]) != 4:
            continue
        mask.append(i)
        g = row["truth"]["answer"]
        for r in range(4):
            content, opts, answer = choice(rotate(x, r))
            inp = prompt_ids(tok, content)
            if opts != "ABCD" or answer != (g + r) % 4 or (r == 0 and inp != row["p"]):
                raise ValueError("Bad shift or prompt")
            if r:
                variants[r].append(dict(uid=row["uid"], p=inp, allow=row["allow"]))
    if len(mask) != 293:
        raise ValueError("Wrong number of four-option questions")
    return variants, mask, [flagged(raw[i]) for i in mask]


def evidence(point, d):
    return root() / "arc-check" / point / f"d{d}.json"


def control(point, d, variants):
    from .evaluate import ensure_weights, parse, validate_draw
    from .common import data_root

    folder = root() / "eval" / point / f"d{d}" / "dev" / SUITE
    cfg = read(folder / "generated.json")["settings"]
    validate_draw(cfg, ensure_weights(*parse(point, "dev", d)), SUITE)
    items, totals = panel_scores(folder)
    if cfg["prompt_sha256"] != digest([[x["uid"], x["p"]] for x in variants[0]]):
        raise ValueError("Changed source prompts")
    for ref, raw in zip(items, variants[0], strict=True):
        if ref["uid"] != raw["uid"] or ref["score"] != (raw["truth"]["answer"] == ref["choice"]):
            raise ValueError("Original score mismatch")
    settings = dict(
        point=point,
        depth=d,
        source=cfg,
        score_sha=totals["score_sha"],
        draw_sha=totals["draw_sha"],
        test_sha=sha(data_root() / "external" / "arc_challenge_test.jsonl"),
        inputs=digest([[[r["uid"], r["p"], r["allow"]] for r in part] for part in variants]),
        code=sha(Path(__file__)),
    )
    return settings, [x["choice"] for x in items]


def load_checked(path, cfg, variants):
    record = read(path)
    data = record["data"]
    if record["sha"] != digest(data) or data["settings"] != cfg:
        raise ValueError("ARC check receipt mismatch")
    choices = []
    for tokens, rows in zip(data["tokens"], variants, strict=True):
        choices.append([row["allow"].index(t) for t, row in zip(tokens, rows, strict=True)])
    if len(choices) != 4 or sum(map(len, choices)) != 1176:
        raise ValueError("Incomplete ARC check")
    return choices, data["seconds"]


def draw(points, d):
    from .decode import Decoder
    from .evaluate import parse
    from .policy import Policy
    from .train import checkpoint, read_state

    if not points or len(set(points)) != len(points) or not set(points) <= set(POINTS):
        raise ValueError("Missing or unknown model state")
    decoder = Decoder(depth=d, memory=0.72, parallel=64, window=4096)
    variants, _, _ = panel_input(decoder.tok)
    policy = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
    initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    for p in points:
        arm, step = parse(p, "dev", d)
        settings, primary = control(p, d, variants)
        path = evidence(p, d)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.with_suffix(".lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not path.exists():
                policy.restore(read_state(checkpoint(arm, step)) if step else initial)
                decoder.update(policy)
                tokens = []
                start = time.perf_counter()
                for rows in variants:
                    generated = decoder.choose([dict(p=r["p"], allow=r["allow"]) for r in rows])
                    if len(generated) != len(rows) or any(len(x["ids"]) != 1 for x in generated):
                        raise ValueError("Missing or malformed choices")
                    tokens.append([x["ids"][0] for x in generated])
                elapsed = time.perf_counter() - start
                data = dict(settings=settings, seconds=elapsed, tokens=tokens)
                write(path, dict(data=data, sha=digest(data)))
            out, elapsed = load_checked(path, settings, variants)
            print(
                p,
                d,
                "original letter changes",
                sum(a != b for a, b in zip(primary, out[0], strict=True)),
                "seconds",
                round(elapsed, 2),
                flush=True,
            )


def observations(variants, mask, flags, preds, subset):
    if subset not in ("all", "screened"):
        raise ValueError("Unknown subset")
    keep = [j for j, ref in enumerate(flags) if subset == "all" or not ref]
    if len(flags) != len(mask) or any(
        [v["uid"] for v in part] != [variants[0][i]["uid"] for i in mask] for part in variants[1:]
    ):
        raise ValueError("Reordered questions")
    base = [variants[0][mask[j]] for j in keep]
    return dict(
        uid=[x["uid"] for x in base],
        answer=[x["truth"]["answer"] for x in base],
        predicted=[[preds[0][mask[j]], *[p[j] for p in preds[1:]]] for j in keep],
    )


def report(complete):
    from transformers import AutoTokenizer
    from .report import emit

    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    variants, mask, flags = panel_input(tok)
    gold = [v["truth"]["answer"] for v in variants[0]]
    status, stats, diffs, transitions = [], [], [], []
    panels = {}
    originals = {}
    for d in (1, 2, 3, 4):
        for point in POINTS:
            path = evidence(point, d)
            if not path.exists() and not complete:
                continue
            cfg, ref = control(point, d, variants)
            preds, elapsed = load_checked(path, cfg, variants)
            originals[point, d] = ref
            status.append(
                dict(
                    point=point,
                    depth=d,
                    control=len(ref),
                    rotated=3 * len(mask),
                    prompt_tokens=sum(len(v["p"]) for part in variants for v in part),
                    seconds=elapsed,
                    control_correct=sum(a == b for a, b in zip(preds[0], gold, strict=True)),
                    original_correct=sum(a == b for a, b in zip(ref, gold, strict=True)),
                    selected_D=ref.count(3),
                    wrong_D=sum(a == 3 and a != b for a, b in zip(ref, gold, strict=True)),
                    changed=sum(a != b for a, b in zip(preds[0], ref, strict=True)),
                    receipt=sha(path),
                )
            )
            for view in ("all", "screened"):
                panel = observations(variants, mask, flags, preds, view)
                panels[point, d, view] = panel
                metrics = measures(panel["answer"], panel["predicted"])
                stats.append(
                    dict(
                        point=point,
                        depth=d,
                        subset=view,
                        n=len(panel["uid"]),
                        original_correct=int(metrics["original"].sum()),
                        four_correct=int(metrics["accuracy"].sum() * 4),
                        same_content=int(metrics["invariant"].sum()),
                        all_correct=int(metrics["always_correct"].sum()),
                        **{k: 100 * float(a.mean()) for k, a in metrics.items()},
                    )
                )
        for arm in ARMS:
            p = [f"{arm}-{step:03d}" for step in (64, 128, 192)]
            if all((v, d) in originals for v in p):
                transitions.append(
                    dict(
                        arm=arm,
                        depth=d,
                        n=len(gold),
                        **original_changes(gold, *[originals[v, d] for v in p]),
                    )
                )
            for view in ("all", "screened"):
                for i in range(2):
                    keys = [(v, d, view) for v in p[i : i + 2]]
                    if all(key in panels for key in keys):
                        diffs.extend(
                            dict(
                                arm=arm, depth=d, subset=view, start=(i + 1) * 64, end=(i + 2) * 64, **x
                            )
                            for x in time_changes(*(panels[key] for key in keys))
                        )
    print(
        "panels",
        len(status),
        "control changes",
        sum(x["changed"] for x in status),
        "with references",
        sum(flags),
        "generation seconds",
        round(sum(x["seconds"] for x in status), 1),
    )
    if complete:
        if (len(status), len(stats), len(diffs), len(transitions)) != (52, 104, 384, 16):
            raise ValueError("Incomplete ARC diagnostics")
        for name, rows in (
            ("arc-check", status),
            ("arc-rotation", stats),
            ("arc-time", diffs),
            ("arc-recovery", transitions),
        ):
            emit(name, rows)
    return status, stats, diffs, transitions


if __name__ == "__main__":
    from .common import verified_corpus

    cli = argparse.ArgumentParser()
    cli.add_argument("--points", nargs="+")
    cli.add_argument("--depth", choices=(1, 2, 3, 4), type=int)
    cli.add_argument("--complete", action="store_true")
    a = cli.parse_args()
    verified_corpus()
    if a.points and a.depth and not a.complete:
        draw(a.points, a.depth)
    elif not a.points and not a.depth:
        report(a.complete)
    else:
        cli.error("Use either --points with --depth, or --complete, or no arguments")
