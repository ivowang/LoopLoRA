"""Separate process only. Compare precompiled reduction candidates, never write tuned choices."""

import argparse
from contextlib import contextmanager
import os
import time

from .common import root, verified_corpus, write, digest
from .numeric_probe import signature, info, probe
from .records import read, panel_scores, uncompress

REFS = dict(
    primary="",
    native="native-redecode",
    forward="paired-early-forward",
    reverse="paired-early-reverse",
)


@contextmanager
def restrict(cls, expected, change):
    """Fix only the six reduction decisions, with no call to the autotuner cache writer."""
    previous = cls.autotune_to_one_config
    events = []
    tuners = []
    if len(expected) != 6 or change not in range(7):
        raise ValueError("Expected six reductions and zero or one change")

    def choose(self, *args, **kwargs):
        k = len(events)
        if getattr(self, "inductor_meta", {}).get("coordinate_descent_tuning", False):
            raise ValueError("Coordinate descent retuning could replace the chosen launcher")
        record = info(self)
        if k >= 6 or any(record[key] != expected[k][key] for key in ("kernel", "args")):
            raise ValueError("Unexpected autotune sequence")
        candidates = [signature(x) for x in self.launchers]
        target = 512 if k + 1 == change else 1024
        if sorted(c.get("R0_BLOCK", 0) for c in candidates) != [256, 512, 1024] or any(
            {q: v for q, v in c.items() if q != "R0_BLOCK"}
            != {q: v for q, v in candidates[0].items() if q != "R0_BLOCK"}
            for c in candidates
        ):
            raise ValueError("Unexpected reduction choices")
        self.launchers = [x for x in self.launchers if signature(x)["R0_BLOCK"] == target]
        tuners.append(self)
        events.append(dict(**info(self), candidates=candidates))

    cls.autotune_to_one_config = choose
    try:
        yield events
        if len(events) != 6:
            raise ValueError("Missing a reduction")
        for tuner, record in zip(tuners, events, strict=True):
            if len(tuner.launchers) != 1 or signature(tuner.launchers[0]) != record["chosen"]:
                raise ValueError("Kernel changed after selection")
            record["verified_at_exit"] = True
    finally:
        cls.autotune_to_one_config = previous


def compare_text(rows, replies, other):
    count = 0
    for row, reply, ref in zip(rows, replies, other, strict=True):
        if row["uid"] != ref["uid"] or ref["sample"] != 0:
            raise ValueError("Text question mismatch")
        count += (reply["ids"], reply["end"]) != (ref["ids"], ref["end"])
    return count


def math_panel(decoder):
    from .evaluate import ensure_weights, validate_draw, panel

    rows = list(panel("math", decoder.tok))
    prompt_hash = digest([[x["uid"], x["p"]] for x in rows])
    if len(rows) != 96:
        raise ValueError("Expected the full math panel")
    refs = {}
    for name, sub in REFS.items():
        folder = root() / sub / "eval" / "seq-rl-128" / "d4" / "dev" / "math"
        cfg = read(folder / "generated.json")["settings"]
        if cfg["prompt_sha256"] != prompt_hash or (
            cfg["temperature"],
            cfg["length"],
            cfg["group"],
        ) != (0, 1024, 1):
            raise ValueError("Unexpected text generation settings")
        validate_draw(cfg, ensure_weights("seq-rl", 128), "math")
        panel_scores(folder)
        refs[name] = uncompress(folder / "generations.json.gz")
    t = time.perf_counter()
    gen = decoder.generate([(x["uid"], x["p"]) for x in rows], "dev", group=1, limit=1024, temp=0.0)
    elapsed = time.perf_counter() - t
    return dict(
        point="seq-rl-128",
        prompt_sha=prompt_hash,
        seconds=elapsed,
        answers=len(gen),
        output=digest([[x["ids"], x["end"]] for x in gen]),
        tokens=sum(len(x["ids"]) for x in gen),
        vs={n: compare_text(rows, gen, x) for n, x in refs.items()},
    )


def run(change):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from .decode import Decoder
    from .decode_check import installed
    from .evaluate import panel
    from .policy import Policy
    from .train import read_state, checkpoint

    verified_corpus()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu not in ("0", "3"):
        raise ValueError("Use an isolated diagnostic GPU")
    tag = f"control-g{gpu}-{change}"
    folder = root() / "diagnostics" / "numeric"
    dest = folder / (tag + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    expected = read(folder / "observe-g0-1.json")["events"]
    with restrict(CachingAutotuner, expected, change) as events:
        decoder = Decoder(depth=4, memory=0.72, parallel=64, window=4096)
        policy = Policy(os.environ["BASE_MODEL"], warm=read_state(checkpoint("warm", 96)), seed=102)
        rows = list(panel("arc_challenge_dev", decoder.tok))
        first = probe(decoder, policy, "seq-rl-128", rows)
        print(tag, "choices", first["vs"], flush=True)
        text = math_panel(decoder)
        if decoder.llm.apply_model(installed) != [first["qkv"]]:
            raise ValueError("Wrong matrices during math probe")
        second = probe(decoder, policy, "mixed-rl-128", rows)
    write(dest, dict(tag=tag, events=events, data=[first, second], text=text))
    print(tag, "math", text["vs"], "mixed", second["vs"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("change", type=int, choices=range(7))
    run(**vars(p.parse_args()))
