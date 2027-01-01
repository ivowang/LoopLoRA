"""Probe the order dependence seen at seq-rl-128. Never overwrite primary generations."""

import hashlib
import argparse
import re
import os
import time

from .common import digest, root, write
from .records import DEV, panel_scores


def labels(records, inputs):
    if [x["uid"] for x in records] != [x["uid"] for x in inputs]:
        raise ValueError("ARC order changed")
    return [x["choice"] for x in records]


def tensor_sha(tensors):
    import torch

    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def installed(model):
    return tensor_sha(layer.self_attn.qkv_proj.weight for layer in model.model.layers)


def all_parameters(model):
    return tensor_sha(p for _, p in sorted(model.named_parameters()))


def run(tag):
    import torch
    from .common import verified_corpus
    from .decode import Decoder
    from .evaluate import ensure_weights, panel, parse, validate_draw
    from .policy import Policy
    from .records import read
    from .train import checkpoint, read_state, fingerprint

    if not re.fullmatch(r"[a-z0-9-]+", tag):
        raise ValueError(tag)
    dest = root() / "diagnostics" / (tag + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    verified_corpus()
    main, other = "seq-rl-128", "mixed-rl-128"
    decoder = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
    model = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
    rows = list(panel(DEV[-1], decoder.tok))
    args = [dict(p=x["p"], allow=x["allow"]) for x in rows]
    panel_hash = digest([[x["uid"], x["p"]] for x in rows])
    engine = decoder.llm.llm_engine.engine_core.engine_core
    scheduler = engine.scheduler
    schedule = scheduler.schedule
    batches = []

    def observed():
        batch = schedule()
        batches.append([batch.total_num_scheduled_tokens, list(batch.num_scheduled_tokens.values())])
        return batch

    scheduler.schedule = observed
    output = []
    previous = None
    source = None
    for label, point, decode in [
        ("fresh", main, True),
        ("repeat", None, True),
        ("reload", main, True),
        ("other_without_draw", other, False),
        ("back_without_draw", main, True),
        ("other", other, True),
        ("back_after_draw", main, True),
        ("repeat_after_draw", None, True),
    ]:
        if point:
            source = point
            arm, step = parse(point, "dev", 4)
            model.restore(read_state(checkpoint(arm, step)))
            if fingerprint(model) != read(root() / "runs" / arm / "steps" / "128.json")["adapter"]:
                raise ValueError("Adapter content mismatch")
            decoder.update(model)
        folder = source + "/d4/dev/" + DEV[-1]
        orig = root() / "eval" / folder
        cfg = read(orig / "generated.json")["settings"]
        if cfg["prompt_sha256"] != panel_hash:
            raise ValueError("Panel input mismatch")
        validate_draw(cfg, ensure_weights(*parse(source, "dev", 4)), DEV[-1])
        expected = tensor_sha(model.effective)
        if decoder.llm.apply_model(installed) != [expected]:
            raise ValueError("vLLM and folded matrices disagree before the readout")
        record = dict(
            action=label,
            point=source,
            tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            qkv=expected,
            answers=0,
            precision=torch.get_float32_matmul_precision(),
            dtype=str(torch.get_default_dtype()),
            physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        if label == "fresh":
            record["parameters"] = decoder.llm.apply_model(all_parameters)[0]
            record["blocks"] = decoder.llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
        if decode:
            before, qa = (
                labels(panel_scores(p)[0], rows)
                for p in (orig, root() / "native-redecode" / "eval" / folder)
            )
            batches.clear()
            start = time.perf_counter()
            replies = decoder.choose(args)
            elapsed = time.perf_counter() - start
            observed_labels = [r["allow"].index(v["ids"][0]) for r, v in zip(rows, replies, strict=True)]
            if decoder.llm.apply_model(installed) != [expected]:
                raise ValueError("vLLM matrices changed during the readout")
            record.update(
                answers=len(rows),
                vs_first=sum(x != y for x, y in zip(observed_labels, before, strict=True)),
                vs_repeat=sum(x != y for x, y in zip(observed_labels, qa, strict=True)),
                vs_first_draw=sum(x != y for x, y in zip(observed_labels, previous, strict=True))
                if previous and source == main
                else None,
                output_digest=digest(observed_labels),
                schedule=digest(batches),
                nonempty=digest([s for s in batches if s[0]]),
                requests=[len(x[1]) for x in batches],
                batch_tokens=[x[0] for x in batches],
                seconds=elapsed,
            )
            if previous is None:
                previous = observed_labels
        output.append(record)
        print(
            label,
            expected[:10],
            record["tf32"],
            record.get("vs_first"),
            record.get("vs_repeat"),
            record.get("schedule", "")[:10],
            flush=True,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    write(dest, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="arc-history")
    run(**vars(parser.parse_args()))
