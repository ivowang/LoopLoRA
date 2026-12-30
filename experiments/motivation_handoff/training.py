"""Read only the first matched 1k trajectory from each of the three native journal formats."""
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .archive import TAGS
from .compare import digest

ARMS = {"mixed": "lora", "plain": "sequential_lora", "inflora": "inflora"}
RUNS = [(tag, arm) for tag in TAGS for arm in ARMS if arm != "plain" or tag == "ouro-crg"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def base(work, tag, arm, new):
    require((tag, arm) in RUNS, "Out-of-scope study")
    if new == "repeat":
        require(arm == "inflora", "Repeated run is the InfLoRA training check")
        return work / "repeat-runs" / arm / tag / "1000"
    if new:
        return work / "reproduction-runs" / (arm if arm == "mixed" else ARMS[arm]) / tag / "1000"
    if arm != "mixed":
        return work / "source/series/inflora-20261222" / ARMS[arm] / tag / "1000"
    return work / "source/mixed"


def journal(work, tag, arm, new):
    root = base(work, tag, arm, new)
    if arm != "mixed":
        return root
    if tag == "ouro-crg":
        return root / ("original/run" if new else "motivation-handoff-b861352/scale-run") / "train/mixed"
    original = "replication-ouro-native-20261218" if tag == "ouro-trace" else "replication-20261217"
    return root / ("original" if new else original) / "training" / tag / "mixed"


def normalize(u, stage):
    row = dict(g=u.get("g", u.get("step")), stage=stage, batch=u["batch"], tokens=u["tokens"],
               rows=u.get("rows", u.get("examples")), micro=u.get("micro", 1),
               ce=u["ce"], norm=u.get("norm", u.get("grad_norm")))
    require(not u.get("penalty", 0) and not u.get("reg", 0), "Unexpected penalty")
    require(row["micro"] > 0 and row["tokens"] > 0 and len(row["batch"]) == 64 and
            all(math.isfinite(row[k]) and row[k] >= 0 for k in ("ce", "norm")), "Invalid update")
    return row


def committed(path, signature, parent):
    raw = path.read_bytes()
    r = json.loads(raw)
    require(r["signature"] == signature and r["parent"] == parent and
            r["step"] == int(path.stem) and r["updates"], f"Uncommitted record: {path.name}")
    return r, hashlib.sha256(raw).hexdigest()


def compare_updates(first, second):
    keys = ("stage", "g", "batch", "rows", "tokens", "micro")
    def plan(rows):
        return [[row[k] for k in keys] for row in rows]
    expected = plan(first)
    require(expected and expected == plan(second) and [u["g"] for u in first] == list(range(1, len(first)+1)),
            "Differences in data or optimizer schedule")
    tokens = sum(u["tokens"] for u in first)
    diffs = [abs(b["ce"] - a["ce"]) for a, b in zip(first, second, strict=True)]
    def ce(rows):
        return math.fsum(u["ce"] * u["tokens"] for u in rows)/tokens
    return dict(steps=len(first), tokens=tokens, micro=sum(u["micro"] for u in first),
                inputs_sha256=digest(expected), original_ce=ce(first), local_ce=ce(second),
                max_step_ce_gap=max(diffs), mean_abs_step_ce_gap=fmean(diffs))


def trajectory(work, tag, arm, new):
    root = journal(work, tag, arm, new)
    manifest = read(root / "manifest.json")
    legacy = (tag, arm) == ("ouro-crg", "mixed")
    spec = manifest["version"]["config"] if legacy else manifest
    steps = 60 if tag.endswith("crg") else 64
    require(spec["seed"] == 101 and spec["rank"] == 8 and manifest["method"] == ARMS[arm] and
            spec["lr"] == (5e-4 if arm == "inflora" else 3e-4), "Changed protocol")
    if legacy:
        require(manifest["arm"] == "mixed" and manifest["deterministic"], "Original mixture")
        files = [root / "0060.json"]
        signature = manifest["signature"]
        parent = spec["model_sha256"]
    else:
        require(spec["tag"] == tag, "Model or benchmark mismatch")
        files = [p for p in sorted((root / "records").glob("*.json")) if int(p.stem) <= steps]
        signature = parent = digest(manifest)
    samples, links, units = [], [], []
    for path in files:
        r, parent = committed(path, signature, parent)
        stage = r.get("stage", 1)
        if arm == "plain":
            # One continuously optimized branch. Task boundaries are output cuts.
            n, k = manifest["outputs"][str(r["step"])]
            require(n == 1000 and stage == 1, "Invalid sequential LoRA cut")
            stage = k
        start = len(samples)
        samples.extend(normalize(u, stage) for u in r["updates"])
        require(len(samples) == r["step"] and r["optimizer_step"] == (len(samples)-start if arm == "inflora"
                else len(samples)) and not r.get("calibration"), "Optimizer or step counter")
        if not legacy:
            require(r["tokens"] == sum(u["tokens"] for u in samples), "Cumulative tokens")
        if any(x["rows"] is not None for x in samples):
            require(r["examples"] == sum(x["rows"] for x in samples), "Cumulative rows")
        opened, closed = r.get("opened") or {}, r.get("closed") or {}
        if arm == "inflora":
            require(opened["rows"] == closed["rows"] and opened["inputs"] == closed["inputs"],
                    "Unpaired calibration")
        units.append([stage, len(samples), r["examples"], r["optimizer_step"],
                      opened.get("rows"), opened.get("inputs"), closed.get("threshold"),
                      r.get("initialization") or opened.get("initial") or r["updates"][0].get("init")])
        links.append(parent)
    expected = 1 if arm == "mixed" else TAGS[tag]
    require(len(samples) == steps and [v[0] for v in units] == list(range(1, expected+1))
            and units[-1][2] == 1000, "Incomplete 1k run")
    if not legacy and (new or arm != "mixed"):
        head = read(root / "latest.json")
        require(head["record"] == links[-1] and head["signature"] == signature and head["step"] == steps,
                "Stale latest pointer")
    model = r["sha256" if legacy else "model"]
    if arm != "mixed" or new:
        require(sha(base(work, tag, arm, new) / f"models/{steps:06}.pt") == model, "Terminal model hash")
    return dict(schedule=spec.get("schedule"), units=units, links=links, model=model, updates=samples,
                factors=digest(r["branches" if arm == "mixed" else "factors"]))


def compare_repeat(first, second):
    require(first["schedule"] == second["schedule"] and first["units"] == second["units"],
            "Different schedule or calibration")
    diag = compare_updates(first["updates"], second["updates"])
    return dict(same_tensors=first["factors"] == second["factors"],
                same_file=first["model"] == second["model"],
                same_optimizer_updates=first["updates"] == second["updates"],
                max_step_ce_gap=diag["max_step_ce_gap"],
                max_grad_norm_gap=max(abs(u["norm"] - v["norm"])
                                      for u, v in zip(first["updates"], second["updates"], strict=True)),
                original_run=first["links"][-1], repeat_run=second["links"][-1])


def paired(work: Path, tag, arm):
    first, second = (trajectory(work, tag, arm, flag) for flag in (False, True))
    require(first["schedule"] == second["schedule"] and first["units"] == second["units"],
            f"Training schedule, calibration or initialization differs for {tag} {arm}")
    metrics = compare_updates(first["updates"], second["updates"])
    return dict(tag=tag, arm=arm, budget=1000, **metrics,
                source_model=first["model"], local_model=second["model"],
                source_record=first["links"][-1], local_record=second["links"][-1]), second["updates"]
