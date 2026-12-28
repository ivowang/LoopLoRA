"""Native D4 dev generation and text-free aligned scores for depth-reuse runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_adam import evaluate as ref
from experiments.loop_correction import archive, evaluate as common
from . import deploy


REFERENCES = {
    "ouro-trace": "c7047cd06afa69f3fae80b8ac20d10efe3ae9025290fc2378397e4d9efd27f4c",
    "ouro-crg": "ef27c7e023adf42e1c58edd7e63daefda7474875bd16a65136738d32a34bda5f",
}


def wanted(tag, arm, stages):
    require(tag in REFERENCES and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", arm), "Invalid run")
    last = 8 if tag == "ouro-trace" else 10
    allowed = [last] if arm == "mixed" else list(range(1, last + 1))
    if stages is None:
        return allowed
    require(stages and len(set(stages)) == len(stages) and set(stages) <= set(allowed), "Invalid stages")
    return stages


def course(tag, arm, budget):
    """Bind stage lengths and exposure totals to the frozen replication tables."""
    from experiments.inflora_scaling import protocol as p

    stages = wanted(tag, arm, None)
    require(budget in (128000, 256000), "Unsupported budget")
    plan = p.plan(tag, budget)
    rows = [r for r in p.read_csv(p.DOC / "stages.csv") if r["tag"] == tag and int(r["budget"]) == budget]
    cuts = {int(r["stage"]): dict(g=int(r["step"]), examples=int(r["cumulative_examples"]),
                                 tokens=int(r["target_tokens"])) for r in rows}
    last = stages[-1]
    require(len(rows) == len(cuts) == last and {v["g"]: k for k, v in cuts.items()} == plan.ends
            and cuts[last] == dict(g=len(plan.batches), examples=budget, tokens=p.target(tag, budget)),
            "Wrong stage schedule or exposure")
    schedule = plan.key
    if arm == "mixed":
        key = p.schedule_tag(tag)
        schedule = digest(p.rep.plan(key, "mixed").batches[:len(plan.batches)])
        require(schedule == p.rep.budget(key, budget)["mixed_schedule_sha256"], "Changed mixed schedule")
    expected = dict(tag=tag, arm=arm, budget=budget, schedule=schedule, seed=101, depth=4)
    return expected, {k: cuts[k] for k in stages}


def stage(folder, expected, cuts, k):
    """Accept only a real task boundary, after the resume tip has advanced."""
    cfg = ref.read(folder / "manifest.json")
    clock = cfg.get("clock", "stage")
    require(k in cuts and all(cfg.get(key) == value for key, value in expected.items())
            and clock in ("stage", "continuous") and (expected["arm"] != "mixed" or clock == "continuous"),
            "Unexpected training configuration")
    sig, g = digest(cfg), cuts[k]["g"]
    tip = ref.read(folder / "tip.json")
    require(tip["signature"] == sig and g <= tip["g"] <= cuts[max(cuts)]["g"], "Uncommitted checkpoint")
    prior = 0 if k == 1 or clock == "continuous" else cuts[k - 1]["g"]
    model = folder / f"stage-{k}.pt"
    info = ref.read(model.with_suffix(".json"))
    fields = dict(cuts[k], stage=k, signature=sig, optimizer_step=g - prior, weights=sha(model))
    require(all(info.get(key) == value for key, value in fields.items()), "Invalid stage or weights")
    return info


def reference(tag):
    """The 64k archives pin the decoder, task order and prompts independent of training budget."""
    path = archive.RECORDS / f"{tag}-64k" / "vllm.json.gz"
    require(sha(path) == REFERENCES[tag], "Changed reference panel")
    data = archive.read_gz(path)
    spec, = data["decoders"].values()
    code = ref.decoder_id(spec)
    panel = {}
    for row in data["entries"]:
        j = row["j"]
        item = {k: row[k] for k in ("task", "ids", "prompts", "cap", "decoder", "hardware")}
        item.update(position=j, rows=len(row["values"]))
        require(panel.setdefault(j, item) == item and row["decoder"] == code
                and data["names"][j - 1] == row["task"], "Inconsistent reference panel")
    return spec, [panel[j] for j in range(1, len(data["names"]) + 1)]


def source(header, info, panel):
    src = {k: header[k] for k in ("tag", "budget", "depth", "seed", "schedule")}
    src.update({k: panel[k] for k in ("position", "task", "ids", "cap", "decoder")})
    return dict(src, method=header["arm"], k=info["stage"], model=info["weights"], kind="primary",
                engine="vllm", signature=info["signature"], checkpoint=digest(info))


def audit(out, header, info, panel, rows, tok, folded):
    """Reconstruct prompts, greedy completions and item scores, even on resume."""
    src = source(header, info, panel)
    task = src["task"]
    meta, items = common.verify_file(out, src, rows)
    ids = [r["id"] for r in rows]
    require(src["decoder"] == digest(header["decoder"]) and src["ids"] == digest(ids)
            and meta["driver"] == header["driver"] and meta["projection_sha256"] == folded
            and meta["torch"] == header["decoder"]["torch"] and meta["elapsed"] > 0
            and all(meta[k] == panel[k] for k in ("hardware", "rows", "prompts")), "Changed dev protocol")
    common.check_vllm(meta, items, rows, tok)
    values = grade(task, rows, items, meta["score"])
    cell = dict(src, item_ids=ids, receipt=sha(out / (task + ".json")),
                values=[v["value"] for v in values])
    for field in ("cluster", "trim", "valid", "tokens", "length"):
        cell[field] = [v[field] for v in values]
    if src["tag"] == "ouro-crg":
        require(set(cell["values"]) <= {0, 100} and cell["cluster"] == list(range(len(rows))),
                "Expected binary CRG judgments and unique prompts")
        cell["pass"] = [int(x == 100) for x in cell["values"]]
    for field in ("score", "rows", "prompts", "projection_sha256", "rows_sha256", "sha256", "texts",
                  "calls", "elapsed", "peak", "hardware"):
        cell[field] = meta[field]
    return cell


def publish(folder, header, info, cells):
    """Merge verified rows in stage order, including concurrent disjoint stage jobs."""
    path = folder / "records.json.gz"
    allowed = wanted(header["tag"], header["arm"], None)
    k = info["stage"]
    tasks = list(enumerate(header["tasks"], 1))
    require(k in allowed and [(c["position"], c["task"]) for c in cells] == tasks
            and all(c["k"] == k and c["model"] == info["weights"] and c["checkpoint"] == digest(info)
                    for c in cells) and len({c["projection_sha256"] for c in cells}) == 1,
            "Incomplete or inconsistent stage")
    with (folder / "records.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        by_stage = {}
        if path.exists():
            old = archive.read_gz(path)
            require(old.pop("receipt") == digest(old) and all(old[key] == v for key, v in header.items()),
                    "Stale or corrupt score record")
            for prev in old["stages"]:
                j = prev["stage"]
                by_stage[j] = (prev, [c for c in old["cells"] if c["k"] == j])
        require(by_stage.setdefault(k, (info, cells)) == (info, cells), "Changed stage results")
        stages, merged = [], []
        for j, (row, group) in sorted(by_stage.items()):
            out = folder / "eval" / f"stage-{j}"
            require(row["signature"] == info["signature"] and row == ref.read(folder / f"stage-{j}.json")
                    and row["weights"] == sha(folder / f"stage-{j}.pt"), "Replaced checkpoint")
            for c in group:
                task = c["task"]
                require(c["receipt"] == sha(out / (task + ".json"))
                        and c["sha256"] == sha(out / (task + ".jsonl.gz")), "Replaced response archive")
            stages.append(row)
            merged.extend(group)
        body = dict(header, stages=stages, cells=merged, complete=sorted(by_stage) == allowed)
        archive.save_gz(path, dict(body, receipt=digest(body)))


def decode(backend, worker, folder, header, info, state, panel, dev):
    k = info["stage"]
    out = folder / "eval" / f"stage-{k}"
    cells = []
    with deploy.installed(backend.engine.llm_engine, worker, state) as folded:
        for item, rows in zip(panel, dev, strict=True):
            task = item["task"]
            if not (out / (task + ".json")).exists():
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                items, extra = common.generate_vllm(backend, worker, rows, item["cap"])
                extra.update(elapsed=time.monotonic() - start, projection_sha256=folded, driver=header["driver"],
                             hardware=torch.cuda.get_device_name(), torch=str(torch.__version__),
                             gpu=str(torch.cuda.get_device_properties(0).uuid), peak=torch.cuda.max_memory_allocated())
                common.store_file(out, source(header, info, item), rows, items, extra)
            cell = audit(out, header, info, item, rows, backend.tokenizer, folded)
            cells.append(cell)
            print(json.dumps(dict(tag=header["tag"], arm=header["arm"], k=k, task=task,
                                  score=cell["score"], elapsed=cell["elapsed"])), flush=True)
    publish(folder, header, info, cells)


def driver():
    root = Path(__file__).resolve().parents[2]
    files = ["experiments/depth_reuse/evaluate.py", "experiments/depth_reuse/deploy.py",
             "experiments/depth_mix/generate.py", "experiments/loop_adam/evaluate.py",
             "experiments/long_training_retention/measure.py", "looplora/scoring.py", "looplora/crg_scoring.py"]
    return digest({name: sha(root / name) for name in files})


def run(tag, arm, budget=256000, stages=None):
    from experiments.inflora_scaling import evaluate as ev
    from experiments.ouro_crg_full_sft.common import lock

    selected = wanted(tag, arm, stages)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1", "2", "3") and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and torch.cuda.device_count() == 1,
            "Use one local GPU from 0-3")
    folder = Path(os.environ["DEPTH_REUSE_ROOT"]) / tag / str(budget) / arm
    expected, cuts = course(tag, arm, budget)
    spec, panel = reference(tag)
    model, _, names, depth = ev.settings(tag)
    dev = ev.inputs(tag, "dev")
    require(ref.decoder(ev) == spec and vars(common.config(tag)) == spec["config"]
            and model == "ouro" and depth == 4 and list(names) == [p["task"] for p in panel],
            "Changed native Ouro decoder or task order")
    for p, rows in zip(panel, dev, strict=True):
        require(p["cap"] == ev.EVAL_TOKENS[p["task"]] and p["rows"] == len(rows)
                and p["ids"] == digest([r["id"] for r in rows]) and p["hardware"] == torch.cuda.get_device_name(),
                "Unmatched dev panel or hardware")
    header = dict(expected, tasks=list(names), decoder=spec, driver=driver(), reference=REFERENCES[tag])
    with common.engines(tag, "vllm", ev) as (backend, worker):
        require(len(worker.layouts) == 24, "Expected all 24 Ouro layers")
        for k in selected:
            with lock(folder / "eval" / f"stage-{k}" / "worker.lock"):
                info = stage(folder, expected, cuts, k)
                state = torch.load(folder / f"stage-{k}.pt", map_location="cpu", weights_only=True)
                decode(backend, worker, folder, header, info, state, panel, dev)
                del state


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag", choices=list(REFERENCES))
    cli.add_argument("arm", help="inflora, r10, ours, pooled, tied, lora, mixed, fisher or another saved arm")
    cli.add_argument("--budget", type=int, choices=(256000, 128000), default=256000)
    cli.add_argument("--stages", type=int, nargs="+")
    run(**vars(cli.parse_args()))
