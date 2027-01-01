"""Log selected TorchInductor configurations in fresh vLLM processes. Diagnostics only."""

import argparse
from contextlib import contextmanager
import gc
import os
import time

from .common import digest, root, verified_corpus, write
from .decode_check import installed, tensor_sha, all_parameters, labels
from .records import DEV, read, panel_scores


def signature(launcher):
    c = launcher.config
    return dict(**c.kwargs, warps=c.num_warps, stages=c.num_stages)


def info(tuner):
    return dict(
        kernel=getattr(tuner.fn, "__name__", None) or tuner.inductor_meta["kernel_name"],
        args=[str(t) for t in tuner.triton_meta["signature"].values()],
        chosen=signature(tuner.launchers[0]),
    )


@contextmanager
def observe(cls):
    """Trace decisions without modifying candidate configurations or the selection logic."""
    original = cls.autotune_to_one_config
    events = []

    def trace(self, *args, **kwargs):
        before = list(self.launchers)
        result = original(self, *args, **kwargs)
        events.append(dict(**info(self), candidates=[signature(x) for x in before]))
        return result

    cls.autotune_to_one_config = trace
    try:
        yield events
    finally:
        cls.autotune_to_one_config = original


def differences(rows, actual, refs):
    choices = []
    for src, answer in zip(rows, actual, strict=True):
        (token,) = answer["ids"]
        choices.append(src["allow"].index(token))
    out = {}
    for name, scores in refs.items():
        original = labels(scores, rows)
        out[name] = sum(a != b for a, b in zip(choices, original, strict=True))
    return choices, out


def probe(decoder, policy, point, rows):
    from .evaluate import parse, validate_draw, ensure_weights
    from .train import checkpoint, read_state, fingerprint

    arm, step = parse(point, "dev", 4)
    policy.restore(read_state(checkpoint(arm, step)))
    if fingerprint(policy) != read(root() / "runs" / arm / "steps" / "128.json")["adapter"]:
        raise ValueError("Adapter differs")
    decoder.update(policy)
    qkv = tensor_sha(policy.effective)
    if decoder.llm.apply_model(installed) != [qkv]:
        raise ValueError("Wrong matrices before probe")
    parameters = decoder.llm.apply_model(all_parameters)[0]

    folder = f"eval/{point}/d4/dev/{DEV[-1]}"
    refs = {}
    paths = dict(
        primary="",
        native="native-redecode",
        forward="paired-early-forward",
        reverse="paired-early-reverse",
    )
    panel_hash = digest([[x["uid"], x["p"]] for x in rows])
    for name, prefix in paths.items():
        src = root() / prefix / folder
        cfg = read(src / "generated.json")["settings"]
        if cfg["prompt_sha256"] != panel_hash:
            raise ValueError("Changed prompts")
        validate_draw(cfg, ensure_weights(arm, step), DEV[-1])
        refs[name] = panel_scores(src)[0]
    args = [dict(p=x["p"], allow=x["allow"]) for x in rows]
    engine = decoder.llm.llm_engine.engine_core.engine_core
    original = engine.scheduler.schedule
    batches = []

    def traced():
        batch = original()
        if batch.total_num_scheduled_tokens:
            batches.append(
                [
                    batch.total_num_scheduled_tokens,
                    list(batch.num_scheduled_tokens.values()),
                ]
            )
        return batch

    engine.scheduler.schedule = traced
    try:
        t = time.perf_counter()
        replies = decoder.choose(args)
        elapsed = time.perf_counter() - t
    finally:
        engine.scheduler.schedule = original
    if decoder.llm.apply_model(installed) != [qkv]:
        raise ValueError("Wrong matrices after probe")
    choices, counts = differences(rows, replies, refs)
    if len(choices) != 297:
        raise ValueError("Incomplete ARC probe")
    return dict(
        point=point,
        qkv=qkv,
        parameters=parameters,
        choices=digest(choices),
        prompt_sha=panel_hash,
        vs=counts,
        seconds=elapsed,
        batches=len(batches),
        tokens=sum(x[0] for x in batches),
        schedule=digest(batches),
        answers=len(choices),
    )


def run(tag):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from .decode import Decoder
    from .evaluate import panel
    from .policy import Policy
    from .train import checkpoint, read_state

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if tag not in (f"observe-g{gpu}-1", f"observe-g{gpu}-2") or gpu not in ("0", "3"):
        raise ValueError("Unexpected probe")
    dest = root() / "diagnostics" / "numeric" / (tag + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    verified_corpus()
    with observe(CachingAutotuner) as events:
        decoder = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
        model = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
        rows = list(panel(DEV[-1], decoder.tok))
        data = [probe(decoder, model, p, rows) for p in ("seq-rl-128", "mixed-rl-128")]
    active = [
        info(x) for x in gc.get_objects() if type(x) is CachingAutotuner and len(x.launchers) == 1
    ]
    write(dest, dict(tag=tag, events=events, active=active, data=data))
    print(tag, "tuned", len(events), "live", len(active))
    for row in data:
        print(row["point"], row["choices"][:10], row["vs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    run(**vars(ap.parse_args()))
