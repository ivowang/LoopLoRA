"""CPU-only split and token collision audit, with both pinned tokenizers."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from looplora import run
from looplora.backends import model_snapshot
from looplora.training import prompt_ids
from .protocol import BENCHES, MODELS, ROOT, check_data, digest, order, read, recipe

OLD = Path("/data0/ziyi/looplora/loop-interventions-seed11")
PANEL = ROOT / "panel"
EXPECTED = {"crg": "1cb8f94d9df1b1129141696bd5ddaffe99f055c119577c9a90e02a341d357ab9",
            "trace": "3df075fa6398afbb12f0d00c2b9ba58bd721241e83698e76ebbe1a23f90cdcf0"}
FROZEN = {"trace": "95ea79f1b0fdfab69f4287bdd0665df9e56a3d0cc209f4f8691c685c5dc3b38e",
          "crg": "854ec77f23dfc8833068e4de84413cbd6649ae92a10985b172981acb9059ae42"}


def partition(views, forbidden):
    counts = [Counter(key for table in view.values() for keys in table.values() for key in set(keys))
              for view in views]
    result = {}
    for task, pairs in views[0].items():
        if any(v[task].keys() != pairs.keys() for v in views):
            raise ValueError("Different development panel identities.")
        kept = {}
        for i in pairs:
            keys = [v[task][i] for v in views]
            # If any rendering collides, quarantine the whole equivalence class.
            if not any(k in blocked or counter[k] != 1
                       for row, blocked, counter in zip(keys, forbidden, counts, strict=True) for k in row):
                kept[i] = digest(keys)
        ids = sorted(kept, key=kept.get)
        result[task] = dict(tune=ids[::2], audit=ids[1::2], excluded=len(pairs)-len(ids))
    return result


def identify(model, bench, tokenizer):
    cfg = recipe(model, bench, "lag")
    check_data(cfg, bench, ["train", "calibration", "dev", "test"])
    old = OLD / f"panel-{bench}.json"
    if run.dataset_hash(old) != EXPECTED[bench]:
        raise ValueError("Wrong archived development panel.")
    panel = read(old)
    tokens = read(OLD / f"tokens-{model}-{bench}.json")
    if not (tokens["manifest"] == panel["manifest"] == run.dataset_hash(Path(cfg.manifest))):
        raise ValueError("Panel manifest mismatch.")
    blocked = set(tokens["forbidden"])
    samples = {}
    for task in order(cfg, bench):
        def key(row, limit=192):
            return digest(prompt_ids(tokenizer, row["prompt"], cfg.max_length-limit))
        for split in ("train", "calibration", "test"):
            source = run.load_rows(Path(cfg.manifest), task, split)
            for row in source:
                blocked.add(key(row))
                blocked.add(key(row, run.EVAL_TOKENS[task]))
        group = panel["tasks"][task]
        index = {r["id"]: r for r in run.load_rows(Path(cfg.manifest), task, "dev")}
        old_keys = {r["id"]: r["prefix"] for r in tokens["tasks"][task]}
        selected = {}
        for i in group["ids"]:
            r = index[i]
            historical = key(r, run.EVAL_TOKENS[task])
            if historical != old_keys[i]:
                raise ValueError("Different historical truncation or tokenizer.")
            selected[i] = [historical, key(r)]
        samples[task] = selected
    run.write_json(PANEL / f"{bench}-{model}.json",
                   dict(samples=samples, forbidden=sorted(blocked), manifest=panel["manifest"]))


def assemble(bench):
    raw = [read(PANEL / f"{bench}-{m}.json") for m in MODELS]
    if len({r["manifest"] for r in raw}) != 1:
        raise ValueError("Different model manifests.")
    tasks = partition([r["samples"] for r in raw], [set(r["forbidden"]) for r in raw])
    if min(len(t["tune"]) for t in tasks.values()) < 8:
        raise ValueError("Too few development prompts for checks.")
    summary = {k: sum(len(v[k]) for v in tasks.values()) for k in ("tune", "audit")}
    summary["excluded"] = sum(v["excluded"] for v in tasks.values())
    run.write_json(PANEL / f"{bench}.json", dict(tasks=tasks, summary=summary, manifest=raw[0]["manifest"]))
    print(bench, summary, digest(tasks), flush=True)


def rows(cfg, bench, task, part="tune"):
    return _rows(cfg.manifest, bench, task, part)


@lru_cache(None)
def _rows(manifest, bench, task, part):
    path = PANEL / f"{bench}.json"
    if run.dataset_hash(path) != FROZEN[bench]:
        raise ValueError("Development partition differs from the frozen membership.")
    panel = read(path)
    if run.dataset_hash(Path(manifest)) != panel["manifest"] or part not in ("tune", "audit"):
        raise ValueError("Different development data or unknown partition.")
    run.verify_split_hash(Path(manifest), read(manifest), task, "dev")
    by_id = {r["id"]: r for r in run.load_rows(Path(manifest), task, "dev")}
    return [by_id[i] for i in panel["tasks"][task][part]]


if __name__ == "__main__":
    PANEL.mkdir(parents=True, exist_ok=True)
    name, = sys.argv[1:]
    if name == "join":
        for b in BENCHES:
            assemble(b)
    else:
        from transformers import AutoTokenizer
        cfg = recipe(name, "trace", "lag")
        tok = AutoTokenizer.from_pretrained(str(model_snapshot(name, cfg.cache_dir)),
                                            trust_remote_code=True, local_files_only=True)
        for b in BENCHES:
            identify(name, b, tok)
