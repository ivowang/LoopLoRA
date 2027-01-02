"""Native 4-loop greedy panels. One installed model per distinct committed point."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from functools import lru_cache
from itertools import islice
import os
from pathlib import Path
import time

from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import (
    digest,
    manifest,
    root,
    sha,
    subset,
    verified_corpus,
    verifier_hash,
    write,
)
from experiments.posttraining.decode_check import tensor_sha, installed
from experiments.posttraining.evaluate import (
    panel,
    label_hash,
    samples,
    verify_order,
    options_check,
    gzip_write,
)
from experiments.posttraining.numeric_report import verify_events
from experiments.posttraining.policy import Policy
from experiments.posttraining.records import DEV, read, uncompress, panel_scores
from experiments.posttraining.regrade import check_tokens
from experiments.posttraining.scoring import score
from experiments.posttraining.train import timings, read_state, fingerprint
from .design import Run, out, step_owner, path, prompt_order, batches
from .train import engine, reference_events, warm_path, require_sealed, signature
from .audit import start_hash

N = dict(math=96, code=96, **{"if": 96}, arc_challenge_dev=297, mmlu_pro=12032)
OTHER = dict(
    math500=500,
    gsm8k=1319,
    aime2024=30,
    aime2025=30,
    humanevalplus=164,
    mbppplus=378,
    ifeval=541,
    ifbench=300,
    arc_challenge_test=1172,
    livecodebench_v6=182,
)
CHOICE = ("arc_challenge_dev", "mmlu_pro", "arc_challenge_test")


def alias(r, t):
    if t not in times(r):
        raise ValueError("Unregistered stage")
    return f"{step_owner(r, t).key}@{t:03}"


def times(r):
    if r.steps < 192:
        return (r.steps,)
    return (48, 64, 96, 128, 192) if r.order in ("MIX", "RR") else (64, 128, 192)


def parse(point):
    if point == "start":
        return None, 0
    name, n = point.split("@")
    r = Run.parse(name)
    if alias(r, int(n)) != point:
        raise ValueError("Use canonical point name")
    return r, int(n)


def points(keys):
    items = []
    for key in keys:
        if key == "start" or "@" in key:
            parse(key)
            items.append(key)
        else:
            r = Run.parse(key)
            items.extend(alias(r, t) for t in times(r))
    if not items:
        raise ValueError("Empty run list")
    return list(dict.fromkeys(items))


def transfer_points(keys):
    names = points([x if x == "start" or "@" in x else x + "@192" for x in keys])
    for p in names:
        r, t = parse(p)
        if r and (r.order not in ("MCI", "MIX", "RR") or t != 192):
            raise ValueError("Unregistered downstream endpoint")
    return names


def mode(name):
    if name not in N and name not in OTHER:
        raise ValueError(name)
    return "dev" if name in DEV else "external"


def home(point, extra=False):
    parse(point)
    if extra:
        transfer_points([point])
    return out() / ("transfer" if extra else "eval") / point


def folder(point, name):
    return home(point, name in OTHER) / "d4" / mode(name) / name


def reference(name):
    return root() / "fixed-reduction" / "eval" / "start" / "d4" / mode(name) / name


def initial_qkv():
    items = read(root() / "fixed-reduction" / "engines" / "3.json")["panels"]
    return next(
        r["qkv"] for r in items if r["point"] == "start" and r["suite"] == "mmlu_pro"
    )


def panel_identity(rows):
    return digest([[x["uid"], x["p"], x.get("allow")] for x in rows])


def panels(tok, labels, extra=False):
    base = {}
    for name, n in (OTHER if extra else N).items():
        rows = list(panel(name, tok, labels))
        anchor = read(reference(name) / "generated.json")["settings"]
        require(
            len(rows) == n == len({r["uid"] for r in rows}),
            "Missing or duplicate questions",
        )
        settings = dict(
            depth=4,
            mode=mode(name),
            suite=name,
            labels=label_hash(name),
            n=n,
            group=1,
            length=1 if name in CHOICE else 1024,
            temperature=0.0,
            prompt_sha256=digest([[r["uid"], r["p"]] for r in rows]),
            corpus=digest(manifest()),
        )
        require(
            all(anchor[k] == v for k, v in settings.items()),
            "Changed evaluation protocol",
        )
        base[name] = (rows, dict(settings, items=panel_identity(rows)))
    return base


@lru_cache(None)
def training_proof(r):
    cfg = require_sealed(r)["signature"]
    receipt = read(root() / "corpus" / "audit.json")
    ids = prompt_order(batches(r, subset("train")))
    require(
        cfg == signature(r, receipt, ids, start_hash(r.seed)),
        "Training version changed",
    )
    return digest(cfg)


def model_settings(point):
    r, t = parse(point)
    w = dict(
        warm=sha(warm_path()), adapter=None, verifier=verifier_hash(), qkv=initial_qkv()
    )
    if r:
        row = read(path(r, t))
        w.update(
            adapter=sha(path(r, t, "checkpoint")),
            qkv=row["qkv"],
            signature=training_proof(r),
            fingerprint=row["adapter"],
        )
        require(row["checkpoint"] == w["adapter"], "Mismatched adapter snapshot")
    return w


def install(point, policy, initial, decoder):
    r, t = parse(point)
    w = model_settings(point)
    policy.restore(read_state(path(r, t, "checkpoint")) if r else initial)
    if r:
        require(fingerprint(policy) == w["fingerprint"], "Adapter mismatch")
    decoder.update(policy)
    require(
        decoder.llm.apply_model(installed)
        == [w["qkv"]]
        == [tensor_sha(policy.effective)],
        "vLLM installed different weights",
    )
    return w


def collect_draw(dec, name, rows):
    choice = name in CHOICE
    batch = 512 if choice else 128
    generated = []
    for i in range(0, len(rows), batch):
        part = rows[i : i + batch]
        if choice:
            replies = dec.choose([{"p": r["p"], "allow": r["allow"]} for r in part])
        else:
            replies = dec.generate(
                [(r["uid"], r["p"]) for r in part],
                mode(name),
                group=1,
                limit=1024,
                temp=0.0,
            )
        generated.extend(samples(part, replies, 1))
    return generated


def validate_samples(name, rows, obs):
    verify_order(rows, obs, 1)
    for row, reply in zip(rows, obs, strict=True):
        check_tokens(reply, name in CHOICE)
        if name in CHOICE:
            require(reply["ids"][0] in row["allow"], "Invalid choice")


def grade_samples(tok, name, rows, answers):
    validate_samples(name, rows, answers)
    g = [dict(x) for x in answers]
    if name in CHOICE:
        for row, x in zip(rows, g, strict=True):
            x.update(options_check(row, x))
    else:
        score(rows, g, tok, 1)
    for row, x in zip(rows, g, strict=True):
        x.update(
            n_tokens=len(x.pop("ids")),
            domain=row["domain"],
            **{
                k: row[k]
                for k in ("category", "difficulty", "rate", "source")
                if k in row
            },
        )
        require(x["score"] == (x["status"] == "pass"), "Invalid verdict")
    return g


def stream_grades(tok, name, rows, answers):
    """Rebuild the labelled inputs in pilot-sized chunks, never keep all code tests in memory."""
    verify_order(rows, answers, 1)
    labels = iter(panel(name, tok, True))
    take = 4 if name == "livecodebench_v6" else 96
    graded = []
    while batch := list(islice(labels, take)):
        i, j = len(graded), len(graded) + len(batch)
        require(
            panel_identity(batch) == panel_identity(rows[i:j]),
            "Incorrect scoring prompts",
        )
        graded.extend(grade_samples(tok, name, batch, answers[i:j]))
    require(len(graded) == len(rows), "Missing score records")
    return graded


def compare_reference(answers, ref):
    require(answers == ref, "Different from fixed-reduction warm readout")


def version():
    from .train import code

    pilot = Path(__file__).parent.parent / "posttraining"
    helpers = [
        "external",
        "evaluate",
        "decode_check",
        "numeric_report",
        "regrade",
        "records",
    ]
    return digest(
        [
            sha(Path(__file__)),
            code(),
            verifier_hash(),
            *[sha(pilot / (name + ".py")) for name in helpers],
        ]
    )


def review_engine(proof, point, checksum, record):
    req = proof["request"]
    ev = proof["events"]
    require(
        digest(req) == record["session"]
        and req.get("version") == version()
        and req["device"] in ("0", "1", "2", "3")
        and point in req["points"]
        and proof["receipts"].get(point) == checksum,
        "Draw session mismatch",
    )
    require(
        all(x.get("verified_at_exit") is True for x in ev)
        and digest(
            [{k: v for k, v in x.items() if k != "verified_at_exit"} for x in ev]
        )
        == record["choices"],
        "Missing engine verification",
    )
    verify_events(ev, reference_events(), 0)


def draw_one(dec, point, policy, initial, session, panels):
    w = install(point, policy, initial, dec)
    choices = dec.selected_reductions()
    record = dict(session=session, choices=choices, panels={})
    for name, (rows, cfg) in panels.items():
        d = folder(point, name)
        dst = d / "generations.json.gz"
        tick = timings()
        ans = collect_draw(dec, name, rows)
        seconds = timings() - tick
        validate_samples(name, rows, ans)
        require(choices == dec.selected_reductions(), "Changed reduction")
        require(
            dec.llm.apply_model(installed) == [w["qkv"]], "Changed evaluation weights"
        )
        gzip_write(dst, ans)
        metadata = dict(
            settings=dict(cfg, weights=w, point=point),
            sha256=sha(dst),
            seconds=seconds,
            tokens=sum(len(x["ids"]) for x in ans),
            prompt_tokens=sum(len(x["p"]) for x in rows),
        )
        write(d / "generated.json", metadata)
        record["panels"][name] = digest(metadata)
        if point == "start":
            ref = reference(name)
            panel_scores(ref)
            compare_reference(ans, uncompress(ref / "generations.json.gz"))
        print(
            "draw",
            point,
            name,
            len(ans),
            metadata["tokens"],
            round(seconds, 2),
            flush=True,
        )
    return record


@contextmanager
def locked(point, extra=False):
    d = home(point, extra)
    d.mkdir(exist_ok=True, parents=True)
    with (d / "point.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verified_draw(point, extra=False):
    require(
        not any(home(point, extra).rglob("difference-*.json")),
        "Unresolved score replay mismatch",
    )
    proof = read(home(point, extra) / "done.json")
    log = read(out() / "engines" / (proof["session"] + ".json"))
    review_engine(log, point, digest(proof), proof)
    names = OTHER if extra else N
    require(
        log["request"]["extra"] == extra and set(proof["panels"]) == set(names),
        "Incomplete readout",
    )
    for name in names:
        d = folder(point, name)
        meta = read(d / "generated.json")
        require(
            digest(meta) == proof["panels"][name]
            and sha(d / "generations.json.gz") == meta["sha256"],
            "Changed draw",
        )
    return proof


def draw(requested, extra=False):
    import torch.distributed as dist

    with ExitStack() as stack:
        pending = []
        for p in requested:
            stack.enter_context(locked(p, extra))
            if (home(p, extra) / "done.json").exists():
                verified_draw(p, extra)
            else:
                pending.append(p)
        if not pending:
            return
        device = os.environ["CUDA_VISIBLE_DEVICES"]
        request = dict(
            device=device,
            points=pending,
            extra=extra,
            time_ns=time.time_ns(),
            version=version(),
        )
        session = digest(request)
        with engine(train=False) as (dec, events):
            policy = Policy(
                os.environ["BASE_MODEL"], warm=read_state(warm_path()), seed=102
            )
            initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            data = panels(dec.tok, False, extra)
            records = {
                p: draw_one(dec, p, policy, initial, session, data) for p in pending
            }
        receipts = {p: digest(r) for p, r in records.items()}
        log = dict(request=request, receipts=receipts, events=events)
        write(out() / "engines" / (session + ".json"), log)
        for p, r in records.items():
            review_engine(log, p, receipts[p], r)
            write(home(p, extra) / "done.json", r)
    if dist.is_initialized():
        dist.destroy_process_group()


def grade_one(tok, p, data, replay, extra=False):
    receipt = verified_draw(p, extra)
    require(set(data) == set(receipt["panels"]), "Incomplete scoring request")
    w = model_settings(p)
    output = {}
    for name, (rows, cfg) in data.items():
        t = time.monotonic()
        d = folder(p, name)
        meta = read(d / "generated.json")
        settings = dict(cfg, weights=w, point=p)
        require(meta["settings"] == settings, "Mismatch in model or inputs")
        if replay or not (d / "complete.json").exists():
            grades = (stream_grades if extra else grade_samples)(
                tok, name, rows, uncompress(d / "generations.json.gz")
            )
            if replay:
                expected, _ = panel_scores(d)
                if grades != expected:
                    idx = [
                        i
                        for i, (x, y) in enumerate(zip(grades, expected, strict=True))
                        if x != y
                    ]
                    write(d / ("difference-" + digest(idx) + ".json"), idx)
                    raise ValueError(f"Differing grades {p}/{name}: {len(idx)}")
            else:
                gzip_write(d / "scores.json.gz", grades)
                write(
                    d / "complete.json",
                    dict(
                        draw=meta["sha256"],
                        inputs=digest(settings),
                        scores=sha(d / "scores.json.gz"),
                        n=len(grades),
                        seconds=time.monotonic() - t,
                        successes=sum(x["score"] for x in grades),
                        truncated=sum(x["end"] == "length" for x in grades),
                    ),
                )
        saved, counts = panel_scores(d)
        if p == "start":
            expected, _ = panel_scores(reference(name))
            compare_reference(saved, expected)
        output[name] = dict(
            success=counts["success"], n=counts["n"], hash=sha(d / "complete.json")
        )
    if replay:
        write(
            home(p, extra) / "checked.json",
            dict(
                draw=digest(receipt),
                panels=output,
                verifier=verifier_hash(),
                version=version(),
            ),
        )
    print(
        "verified" if replay else "scored",
        p,
        *(x["success"] for x in output.values()),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--extra",
        action="store_true",
        help="Ten external panels in a separate directory",
    )
    ap.add_argument("phase", choices=("draw", "score", "replay"))
    ap.add_argument("keys", nargs="+")
    args = ap.parse_args()
    plan = (transfer_points if args.extra else points)(args.keys)
    verified_corpus()
    if args.phase == "draw":
        draw(plan, args.extra)
    else:
        tok = tokenizer()
        data = panels(tok, not args.extra, args.extra)
        for point in plan:
            with locked(point, args.extra):
                grade_one(tok, point, data, args.phase == "replay", args.extra)


if __name__ == "__main__":
    main()
