"""Regrade immutable primary answers and export aligned, anonymous numeric observations."""

import argparse
import csv
from functools import lru_cache
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean
import unicodedata
from zipfile import ZipFile

from looplora.scoring import score_task, TRACE_EXACT_MATCH_TASKS
from looplora.crg_scoring import CRG_TASKS, score_crg_example
from .catalog import TAGS, Run, digest, read_csv, require, runs, tasks


def unpack(info, payload):
    require(hashlib.sha256(payload).hexdigest() == info["sha256"], "Changed response file")
    items = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    if "rows_sha256" in info:
        require(
            len(items) == info["rows"]
            and digest(items) == info["rows_sha256"]
            and digest([x["prediction"] for x in items]) == info["texts"],
            "Changed response data",
        )
    return items


def grade(task, dev, rows, expected):
    require(
        len(dev) > 0
        and [r["id"] for r in rows] == [r["id"] for r in dev]
        and len({r["id"] for r in dev}) == len(dev),
        "Unpaired development IDs",
    )
    out, clusters = [], {}
    for ref, row in zip(dev, rows, strict=True):
        text = row["prediction"]
        key = " ".join(unicodedata.normalize("NFKC", ref["prompt"]).split())
        if task in CRG_TASKS:
            ok, val = score_crg_example(task, text, ref)
            valid = int(ok)
            if "correct" in row:
                require((row["correct"], row["format_valid"]) == (val, ok), "CRG grader mismatch")
        else:
            val = score_task(task, [text], [ref])
            valid = -1
        trim = (
            text.strip()
            if task.casefold() in TRACE_EXACT_MATCH_TASKS
            else (text.lstrip() if task == "ScienceQA" else text)
        )
        adjusted = val if trim == text else score_task(task, [trim], [ref])
        require(
            row["finish_reason"] in ("stop", "length") and row["generated_tokens"] > 0,
            "Incomplete generation",
        )
        out.append(
            dict(
                cluster=clusters.setdefault(key, len(clusters)),
                value=float(100 * val),
                trim=float(100 * adjusted),
                length=int(row["finish_reason"] == "length"),
                tokens=row["generated_tokens"],
                valid=valid,
            )
        )
    require(
        math.isclose(fmean(v["value"] for v in out), 100 * expected, abs_tol=1e-9, rel_tol=0),
        f"Regraded score differs for {task}",
    )
    return out


def archive_location(source, run, step, mixed):
    tag, n = run.tag, run.budget
    if not mixed and run.method == "inflora":
        return run.archive(source), f"{run.slug}/eval/{step:06d}/primary"
    archive = Run("fisher", tag, n).archive(source)
    if mixed and tag == "inkling-trace":
        archive = source / "experiments/inflora_scaling/controls/inkling-trace.zip"
    arm = "mixed" if mixed else run.arm
    if tag == "ouro-crg":
        return archive, f"dev/{arm}/{step:04d}"
    return archive, f"eval/{tag}/{arm}/{n}/primary"


@lru_cache(maxsize=8)
def native_scores(source, tag):
    exp = source / "experiments"
    if tag == "ouro-crg":
        data = read_csv(exp / "ouro_peft_scaling/report/scores.csv")
    else:
        data = read_csv(exp / f"peft_replication/report/{tag}/scores.csv")
        if tag == "inkling-trace":
            data += read_csv(source / "docs/studies/inflora-scaling/archive-inkling-trace-256k.csv")
    index = {
        (int(r["examples"]), r["arm"], r["task"]): float(r.get("score_pct", r.get("pass1_pct"))) for r in data
    }
    require(len(data) == len(index), "Duplicate published score")
    return index


def evidence(source, run, k):
    return source / f"experiments/inflora_scaling/evidence/{run.tag}/inflora-{run.budget}-{k:02d}.json"


def archive_rows(source, run, ref, dev, mixed):
    step = ref["steps"][-1]
    path, folder = archive_location(source, run, step, mixed)
    arm = "mixed" if mixed else run.arm
    names = tasks(source, run.tag)
    info_path = evidence(source, run, len(names))
    evidence_row = None if mixed or run.method == "fisher" else json.loads(info_path.read_text())
    scores = evidence_row["scores"] if evidence_row else None
    with ZipFile(path) as z:
        for i, (task, refs) in enumerate(zip(names, dev, strict=True)):
            meta = json.loads(z.read(f"{folder}/{task}.json"))
            src = meta["source"]
            require(
                src["task"] == task
                and src["step"] == step
                and src.get("tag", run.tag) == run.tag
                and src.get("arm", arm) == arm
                and src.get("budget", src.get("examples")) == run.budget,
                "Wrong archived endpoint",
            )
            model = src.get("model", src.get("checkpoint"))
            if not mixed:
                require(model == ref["model"], "Wrong archived model")
            record = meta.get("metrics", meta)
            raw = unpack(record, z.read(f"{folder}/{task}.jsonl.gz"))
            if "metrics" not in meta:
                replay = folder.removesuffix("/primary") + "/replay"
                second = json.loads(z.read(f"{replay}/{task}.json"))
                require(
                    raw == unpack(second, z.read(f"{replay}/{task}.jsonl.gz"))
                    and record["score"] == second["score"],
                    "Archived replay mismatch",
                )
            if scores is None:
                expected = native_scores(source, run.tag)[run.budget, arm, task]
            else:
                require(meta["projection_sha256"] == evidence_row["merged"], "Different archived projection")
                row = scores[i]
                require(
                    row["model"] == model and row["task"] == task and row["ids"] == src["ids"],
                    "InfLoRA identity",
                )
                expected = row["score"]
            require(
                math.isclose(100 * record["score"], expected, abs_tol=1e-9, rel_tol=0),
                "Published and archived scores differ",
            )
            yield task, raw, grade(task, refs, raw, record["score"])


def local(directory, ref, position, k, task, dev, decoder):
    from experiments.inflora_scaling import evaluate as ev

    folder = directory / f"stage-{k:02d}"
    info = json.loads((folder / (task + ".json")).read_text())
    src = info["source"]
    expected = dict(
        tag=ref["tag"],
        method=ref["method"],
        budget=ref["budget"],
        k=k,
        position=position,
        task=task,
        depth=4 if ref["tag"].startswith("ouro") else 3,
        kind="primary",
        model=ref["model"],
        history=ref["hashes"][k - 1],
        step=ref["steps"][k - 1],
        study=digest(ref),
        decoder=decoder,
        cap=ev.EVAL_TOKENS[task],
        ids=digest([r["id"] for r in dev]),
    )
    require(all(src[key] == v for key, v in expected.items()), f"Stale local receipt {folder}/{task}")
    verified, rows = ev.verified(folder, expected, dev, digest(ref))
    require(info == verified, "Changed during CPU audit")
    return info, rows, grade(task, dev, rows, info["score"])


def token_key(row):
    if "token_ids" in row:
        return digest(row["token_ids"])
    return row.get("token_ids_sha256")


def schedule(events, budget):
    """Taskwise exposure and subsequent updates at each evaluation boundary."""
    require(events and events[-1]["examples"] == budget, "Incomplete exposure history")
    spans = []
    seen = steps = 0
    for row in events:
        examples, step = row["examples"], row["step"]
        require(
            examples > seen and step > steps and row["optimizer_step"] == step - steps, "Training boundary"
        )
        spans.append(
            dict(
                seen=examples,
                current_examples=examples - seen,
                later_examples=budget - examples,
                current_updates=step - steps,
                later_updates=events[-1]["step"] - step,
            )
        )
        seen, steps = examples, step
    return spans


def observations(run, source, root, dev, decoder):
    ref = run.reference(source)
    names = tasks(source, run.tag)
    n = len(names)
    exposures = schedule(run.boundaries(source), run.budget)
    folder = root / run.slug
    archived_projection = (
        json.loads(evidence(source, run, n).read_text())["merged"] if run.method == "inflora" else None
    )
    archived = archive_rows(source, run, ref, dev, False)
    controls = archive_rows(source, run, ref, dev, True)
    receipts, rows = [], []
    for i, (old, other, refs) in enumerate(zip(archived, controls, dev, strict=True), 1):
        task, original, scores = old
        match, _, mixed = other
        require(task == match == names[i - 1], "Misaligned tasks")
        raw = {}
        graded = {}
        for stage in dict.fromkeys([i, n]):
            info, raw[stage], graded[stage] = local(folder, ref, i, stage, task, refs, decoder)
            receipts.append(
                dict(
                    method=run.method,
                    tag=run.tag,
                    budget=run.budget,
                    stage=stage,
                    **exposures[stage - 1],
                    position=i,
                    task=task,
                    count=len(refs),
                    hardware=info["hardware"],
                    torch=info["torch"],
                    model=ref["model"],
                    history=info["source"]["history"],
                    projection=info["projection_sha256"],
                    archived_projection=archived_projection if stage == n else None,
                    score=100 * info["score"],
                    texts=info["texts"],
                    predictions=info["rows_sha256"],
                    ids=info["source"]["ids"],
                    runner=info["runner"],
                    decoder=decoder,
                    elapsed=info["elapsed"],
                    peak=info["peak"],
                )
            )
        for j, (a, p, s, m, x, y) in enumerate(
            zip(graded[i], graded[n], scores, mixed, original, raw[n], strict=True)
        ):
            require(a["cluster"] == p["cluster"] == s["cluster"] == m["cluster"], "Question alignment")
            t = token_key(x)
            rows.append(
                dict(
                    method=run.method,
                    tag=run.tag,
                    budget=run.budget,
                    position=i,
                    task=task,
                    item=j,
                    cluster=a["cluster"],
                    A=a["value"],
                    P=p["value"],
                    S=s["value"],
                    M=m["value"],
                    trim_A=a["trim"],
                    trim_P=p["trim"],
                    trim_S=s["trim"],
                    trim_M=m["trim"],
                    length_A=a["length"],
                    length_P=p["length"],
                    valid_A=a["valid"],
                    valid_P=p["valid"],
                    tokens_A=a["tokens"],
                    tokens_P=p["tokens"],
                    text_change=int(x["prediction"] != y["prediction"]),
                    token_change=int(t != token_key(y)) if t else -1,
                )
            )
    require(
        len(receipts) == 2 * n - 1 and len({r["projection"] for r in receipts if r["stage"] == n}) == 1,
        "Inconsistent final projections",
    )
    return rows, receipts


def write_csv(path, rows):
    require(rows, f"Empty output at {path}")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(exist_ok=True, parents=True)
    data = stream.getvalue().encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def main():
    from experiments.inflora_scaling.protocol import inputs, REPO
    from experiments.inflora_scaling.report import decoder

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--native", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--tag", choices=TAGS)
    cli.add_argument("--archive-only", action="store_true")
    cli.add_argument("--only", nargs="+", help="Specific method/tag/budget runs only")
    args = cli.parse_args()
    require(args.source.resolve() == REPO.resolve() and (args.native or args.archive_only), "Study location")
    selected = [
        r
        for r in runs(args.source)
        if (not args.tag or r.tag == args.tag) and (not args.only or r.slug in args.only)
    ]
    if args.only:
        require({r.slug for r in selected} == set(args.only), "Unknown run")
    require(
        args.archive_only or len({r.tag.split("-")[0] for r in selected}) == 1,
        "Choose one model with its own Transformers version for token verification",
    )
    dev = {tag: inputs(tag, "dev") for tag in {r.tag for r in selected}}
    code = decoder()
    for run in selected:
        folder = args.output / run.slug
        if args.archive_only:
            ref = run.reference(args.source)
            summary = []
            for mixed in (False, True):
                for task, raw, values in archive_rows(args.source, run, ref, dev[run.tag], mixed):
                    summary.append(
                        dict(
                            method=run.method,
                            tag=run.tag,
                            budget=run.budget,
                            task=task,
                            mixed=int(mixed),
                            n=len(raw),
                            score=fmean(r["value"] for r in values),
                        )
                    )
            write_csv(folder / "archived.csv", summary)
        else:
            rows, receipts = observations(run, args.source, args.native, dev[run.tag], code)
            write_csv(folder / "observations.csv.gz", rows)
            write_csv(folder / "receipts.csv", receipts)
        print("verified", run.slug, flush=True)


if __name__ == "__main__":
    main()
