"""Audit the same-weights numerical probes before emitting any public diagnostic counts."""

from .common import root, digest
from .numeric_control import REFS
from .records import read, panel_scores, uncompress, DEV
from .report import emit


def verify_events(events, reference, change):
    sizes = [10, 14, 10, 15, 10, 13]
    expected = [1024, 512, 256]
    if [len(x["args"]) for x in events] != sizes:
        raise ValueError("Unexpected reduction signatures")
    result = []
    for j, (ev, ref) in enumerate(zip(events, reference, strict=True), 1):
        if (
            not ev["kernel"].startswith("triton_red")
            or "rsqrt" not in ev["kernel"]
            or any(ev[k] != ref[k] for k in ("kernel", "args"))
        ):
            raise ValueError("Changed kernel signature")
        choices = [dict(XBLOCK=2, R0_BLOCK=b, warps=8, stages=1) for b in expected]
        if (
            len(ev["candidates"]) != len(expected)
            or not all(c in ev["candidates"] for c in choices)
            or ev["chosen"] not in choices
        ):
            raise ValueError("Changed reduction candidates")
        block = ev["chosen"]["R0_BLOCK"]
        if change is not None and block != (512 if j == change else 1024):
            raise ValueError("Incorrect reduction control")
        result.append(block)
    return result


def check_matches(refs, actual, counts, n):
    if set(refs) != set(counts) or any(
        (h == actual) != (counts[tag] == 0) or not 0 <= counts[tag] <= n for tag, h in refs.items()
    ):
        raise ValueError("Digest and mismatch counts disagree")


def evidence(p, k):
    hashes = {}
    prompts = set()
    for name, workspace in REFS.items():
        folder = root() / workspace / "eval" / p / "d4" / "dev" / k
        rows, summary = panel_scores(folder)
        prompts.add(summary["prompt_sha"])
        if k == DEV[-1]:
            hashes[name] = digest([x["choice"] for x in rows])
        else:
            hashes[name] = digest(
                [[x["ids"], x["end"]] for x in uncompress(folder / "generations.json.gz")]
            )
    if len(prompts) != 1:
        raise ValueError("Prompt changes")
    return prompts.pop(), hashes


def run():
    folder = root() / "diagnostics" / "numeric"
    expected = read(folder / "observe-g0-1.json")["events"]
    tags = [(f"observe-g{gpu}-{i}", None) for i in (1, 2) for gpu in (0, 3)]
    tags += [("control-g0-0", 0), ("control-g3-0", 0)]
    tags += [(f"control-g{0 if i % 2 else 3}-{i}", i) for i in range(1, 7)]
    a, b = "seq-rl-128", "mixed-rl-128"
    keys = [(a, DEV[-1]), (b, DEV[-1]), (a, "math")]
    refs = {key: evidence(*key) for key in keys}
    out = []
    weights = {}
    for tag, change in tags:
        r = read(folder / (tag + ".json"))
        if r["tag"] != tag or len(r["data"]) != 2 or ("text" in r) != (change is not None):
            raise ValueError(tag)
        blocks = verify_events(r["events"], expected, change)
        data = r["data"] + ([r["text"]] if change is not None else [])
        for (p, k), x in zip(keys[: len(data)], data, strict=True):
            arc = k == DEV[-1]
            prompts, hashes = refs[p, k]
            h = x["choices" if arc else "output"]
            if (
                x["point"] != p
                or x["answers"] != (297 if arc else 96)
                or prompts != x["prompt_sha"]
            ):
                raise ValueError("Changed panel")
            check_matches(hashes, h, x["vs"], x["answers"])
            if arc:
                if (x["batches"], x["tokens"]) != (14, 27874):
                    raise ValueError("Different ARC batching")
                w = x["qkv"], x["parameters"], x["schedule"]
                if weights.setdefault(p, w) != w:
                    raise ValueError("Changed parameters or ARC schedule")
            out.append(
                dict(
                    experiment=tag,
                    change=change,
                    **{f"r{i}": v for i, v in enumerate(blocks, 1)},
                    point=p,
                    suite=k,
                    answers=x["answers"],
                    tokens=x["answers"] if arc else x["tokens"],
                    seconds=x["seconds"],
                    **x["vs"],
                    output_sha=h,
                    qkv=x.get("qkv"),
                    parameters=x.get("parameters"),
                    schedule=x.get("schedule"),
                )
            )
    if len(out) != 32:
        raise ValueError("Incomplete probes")
    emit("numeric-check", out)
    print("numeric checks", len(out), "answers", sum(x["answers"] for x in out))


if __name__ == "__main__":
    run()
