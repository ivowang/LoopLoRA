"""Draw and score fixed panels. Answer IDs and metric rows stay in private storage."""

import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import time

from .common import atomic, data_root, digest, encode, manifest, root, sha, subset, write, verifier_hash
from .decode import Decoder
from .external import datasets, examples, DEV, MC
from .policy import Policy, DOMAINS
from .scoring import score
from .train import ARMS, STEPS, checkpoint, read_state, run_dir, timings

MODES = ("dev", "sample", "external")


def parse(point, mode, depth):
    if mode not in MODES or not (1 <= depth <= 4) or (mode == "external" and depth != 4):
        raise ValueError("Invalid evaluation mode")
    if point == "start":
        return "start", 0
    arm, step = point.rsplit("-", 1)
    if (
        arm not in ARMS
        or int(step) not in STEPS
        or step != f"{int(step):03d}"
        or mode == "external"
        and int(step) != 192
    ):
        raise ValueError("Invalid checkpoint")
    return arm, int(step)


def group_size(mode):
    return 8 if mode == "sample" else 1


def suites(mode):
    if mode == "dev":
        return (*DOMAINS, DEV)
    return DOMAINS if mode == "sample" else datasets()


def panel(name, tok, labels=False):
    if name in DOMAINS:
        for row in subset("dev"):
            if row["domain"] == name:
                yield row
    else:
        yield from examples(name, tok, labels)


def samples(rows, outs, g):
    for i, (r, out) in enumerate(zip((r for r in rows for _ in range(g)), outs, strict=True)):
        out.update(uid=r["uid"], sample=i % g)
    return outs


def verify_order(rows, outs, g):
    if len(outs) != len(rows) * g:
        raise ValueError("Incomplete evaluation")
    for i, out in enumerate(outs):
        if (out["uid"], out["sample"]) != (rows[i // g]["uid"], i % g):
            raise ValueError("Mismatched prediction sequence")


def options_check(row, reply):
    ids = reply["ids"]
    if len(ids) != 1 or ids[0] not in row["allow"]:
        raise ValueError("Invalid option token")
    idx = row["allow"].index(ids[0])
    ok = idx == row["truth"]["answer"]
    return dict(score=ok, status="pass" if ok else "wrong", empty=False, choice=idx)


def path(point, mode, depth, name):
    return root() / "eval" / point / f"d{depth}" / mode / name


def gzip_write(path, obj):
    with atomic(path) as tmp:
        with gzip.open(tmp, "wt", compresslevel=1) as f:
            f.write(encode(obj) + "\n")


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def ensure_weights(arm, step):
    warm = checkpoint("warm", 96)
    if sha(warm) != json.loads((run_dir("warm") / "complete.json").read_text())["checkpoint"]:
        raise ValueError("Common adapter checksum mismatch")
    if step:
        cfg = json.loads((run_dir(arm) / "config.json").read_text())
        record = json.loads((run_dir(arm) / "steps" / f"{step:03d}.json").read_text())
        if (
            cfg["warm"] != sha(warm)
            or cfg["corpus"] != digest(manifest())
            or record["checkpoint"] != sha(checkpoint(arm, step))
        ):
            raise ValueError("Checkpoint checksum mismatch")
    return dict(
        warm=sha(warm), adapter=sha(checkpoint(arm, step)) if step else None, verifier=verifier_hash()
    )


def label_hash(name):
    if name in DOMAINS:
        actual = sha(root() / "corpus" / "dev.jsonl")
        expected = manifest()["splits"]["dev"]["sha256"]
    else:
        actual = sha(data_root() / "external" / (name + ".jsonl"))
        public = json.loads((Path(__file__).parent / "public" / "manifest.json").read_text())
        expected = public["suites"][name]["sha256"]
    if actual != expected:
        raise ValueError(f"Different evaluation suite {name}")
    return actual


def validate_draw(cfg, weights, name):
    if (
        cfg["weights"] != weights
        or cfg["corpus"] != digest(manifest())
        or cfg["labels"] != label_hash(name)
    ):
        raise ValueError("Predictions do not match the evaluation inputs")


def draw_one(decoder, point, mode, depth, name, weights):
    g = group_size(mode)
    folder = path(point, mode, depth, name)
    folder.mkdir(exist_ok=True, parents=True)
    choice = name in (*MC, DEV)
    limit = 1 if choice else 1024
    rows = list(panel(name, decoder.tok))
    config = dict(
        point=point,
        depth=depth,
        mode=mode,
        suite=name,
        weights=weights,
        labels=label_hash(name),
        n=len(rows),
        group=g,
        length=limit,
        temperature=1.0 if g > 1 else 0.0,
        prompt_sha256=digest([[r["uid"], r["p"]] for r in rows]),
        corpus=digest(manifest()),
    )
    with (folder / "draw.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = folder / "generations.json.gz"
        receipt = folder / "generated.json"
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old["settings"] != config or sha(out) != old["sha256"]:
                raise ValueError("Generation metadata mismatch")
            return
        start = timings()
        generated = []
        batch = 512 if choice else 128
        for offset in range(0, len(rows), batch):
            part = rows[offset : offset + batch]
            if choice:
                outputs = decoder.choose(part)
            else:
                outputs = decoder.generate(
                    [(r["uid"], r["p"]) for r in part],
                    mode,
                    group=g,
                    limit=limit,
                    temp=config["temperature"],
                )
            generated.extend(samples(part, outputs, g))
            if len(rows) > batch:
                print(point, depth, mode, name, "generated", len(generated), len(rows) * g, flush=True)
        seconds = timings() - start
        verify_order(rows, generated, g)
        gzip_write(out, generated)
        info = dict(
            settings=config,
            sha256=sha(out),
            seconds=seconds,
            tokens=sum(len(x["ids"]) for x in generated),
            prompt_tokens=g * sum(len(x["p"]) for x in rows),
        )
        write(receipt, info)
        print(
            point,
            depth,
            mode,
            name,
            "complete",
            len(generated),
            "tokens",
            info["tokens"],
            "seconds",
            round(seconds, 2),
            flush=True,
        )


def grade_one(tok, point, mode, depth, name):
    folder = path(point, mode, depth, name)
    g = group_size(mode)
    with (folder / "score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = folder / "generations.json.gz"
        metadata = json.loads((folder / "generated.json").read_text())
        if sha(file) != metadata["sha256"]:
            raise ValueError("Changed answers")
        cfg = metadata["settings"]
        validate_draw(cfg, ensure_weights(*parse(point, mode, depth)), name)
        if (cfg["point"], cfg["mode"], cfg["depth"], cfg["suite"], cfg["group"]) != (
            point,
            mode,
            depth,
            name,
            g,
        ):
            raise ValueError("Inconsistent evaluation data")
        t0 = time.monotonic()
        answers = read(file)
        summary = folder / "complete.json"
        if summary.exists():
            prior = json.loads(summary.read_text())
            if (
                prior["draw"] != sha(file)
                or prior["scores"] != sha(folder / "scores.json.gz")
                or prior["inputs"] != digest(cfg)
            ):
                raise ValueError("Changed evaluation")
            return
        labels = panel(name, tok, True)
        outputs, keys = [], []
        while part := [r for _, r in zip(range(4 if name == "livecodebench_v6" else 96), labels)]:
            subset_out = answers[len(outputs) : len(outputs) + g * len(part)]
            verify_order(part, subset_out, g)
            keys.extend([[r["uid"], r["p"]] for r in part])
            if name in (*MC, DEV):
                for r, x in zip(part, subset_out, strict=True):
                    x.update(options_check(r, x))
            else:
                score(part, subset_out, tok, g)
            for i, x in enumerate(subset_out):
                row = part[i // g]
                item = {k: v for k, v in x.items() if k != "ids"}
                item.update(
                    n_tokens=len(x["ids"]),
                    domain=row["domain"],
                    **{k: row[k] for k in ("category", "difficulty", "rate", "source") if k in row},
                )
                outputs.append(item)
        if len(outputs) != len(answers) or digest(keys) != cfg["prompt_sha256"]:
            raise ValueError("Missing observations or prompts changed")
        score_file = folder / "scores.json.gz"
        gzip_write(score_file, outputs)
        result = dict(
            draw=sha(file),
            inputs=digest(cfg),
            scores=sha(score_file),
            seconds=time.monotonic() - t0,
            n=len(outputs),
            successes=sum(z["score"] for z in outputs),
            truncated=sum(z["end"] == "length" for z in outputs),
        )
        write(summary, result)
        print(
            point,
            depth,
            mode,
            name,
            result["successes"],
            "/",
            len(outputs),
            "truncated",
            result["truncated"],
            flush=True,
        )


def run(points, modes, depth, phase, only):
    from .common import verified_corpus

    verified_corpus()
    for point in points:
        for mode in modes:
            parse(point, mode, depth)
    if phase == "score":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"], trust_remote_code=True)
    else:
        decoder = Decoder(depth=depth, memory=0.72, parallel=64, window=4096)
        tok = decoder.tok
        policy = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
        initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    for point in points:
        step_arm, step = parse(point, modes[0], depth)
        weights = ensure_weights(step_arm, step)
        if phase != "score":
            policy.restore(read_state(checkpoint(step_arm, step)) if step else initial)
            decoder.update(policy)
        for mode in modes:
            selected = [s for s in suites(mode) if not only or s in only]
            if not selected:
                raise ValueError("Empty panel")
            for name in selected:
                if phase != "score":
                    draw_one(decoder, point, mode, depth, name, weights)
                if phase != "draw":
                    grade_one(tok, point, mode, depth, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", nargs="+", required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--phase", choices=("draw", "score", "both"), default="both")
    parser.add_argument("--only", nargs="+")
    run(**vars(parser.parse_args()))
