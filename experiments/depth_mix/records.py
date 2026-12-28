"""Text-free, self-contained evidence and invariants for the 1,720 independent cells."""
import gzip
import json
import math
from pathlib import Path

from experiments.long_training_retention.catalog import digest, require, sha
from . import bridge, policy as p, independent

FILE = p.HERE / "records" / "answers.json.gz"
COUNTS = ("pass", "valid", "tokens", "length")
HASHES = ("ids", "prompts", "texts", "rows_sha256", "sha256", "meta_sha256")


def validate_spec(spec, db):
    k, label = spec["k"], spec["label"]
    pair = [max(1, k-1), k]
    driver = digest({name: sha(p.HERE / name) for name in ("generate.py", "policy.py", "run.sh")})
    require((k, label) in p.jobs() and spec == dict(
        k=k, label=label, alpha=list(p.fractions(label)), anchors=pair,
        model=[db[j, 1]["model"] for j in pair], endpoints=[db[j, 1]["projection_sha256"] for j in pair],
        decoder=db[k, 1]["decoder"], reference=p.ORIGINAL, driver=driver), "Wrong placement or pair")


def check_keys(keys):
    require(len(keys) == 172 and set(keys) == set(p.jobs()), "Missing or duplicated stage × placement")


def check_hash(x):
    return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")


def grade_id(x):
    return digest([x[key] for key in ("meta_sha256", "rows_sha256", "ids", *COUNTS)])


def validate_cell(x, c):
    require(x.get("grades") == grade_id(x), "Changed per-item alignment")
    for key in ("k", "position", "task", "cap", "ids", "prompts", "hardware"):
        require(x[key] == c[key], f"Wrong cell {key}")
    require(all(check_hash(x[key]) for key in HASHES), "Invalid generation receipt")
    require(all(len(x[key]) == 256 for key in COUNTS) and x["calls"] > 0 and
            math.isfinite(x["elapsed"]) and x["elapsed"] > 0 and x["peak"] > 0, "Invalid size, timing or calls")
    require(sum(x["pass"]) == x["score"] * 256, "Wrong score")
    for ok, valid, tokens, length in zip(*(x[key] for key in COUNTS), strict=True):
        require(ok in (0, 1) and valid in (0, 1) and length in (0, 1) and isinstance(tokens, int)
                and 0 < tokens <= x["cap"] and (not length or tokens == x["cap"]), "Invalid per-item data")


def compare(x, y):
    require(x["prompts"] == y["prompts"] and x["ids"] == y["ids"], "Mismatched questions")
    same_rows = x["rows_sha256"] == y["rows_sha256"]
    same_texts = x["texts"] == y["texts"]
    flips = sum(i != j for i, j in zip(x["pass"], y["pass"], strict=True))
    require(not same_rows or (same_texts and all(x[k] == y[k] for k in COUNTS)), "Inconsistent identical outputs")
    require(not same_texts or (not flips and x["valid"] == y["valid"]), "Score changed for identical text")
    return dict(same_rows=int(same_rows), same_texts=int(same_texts), flips=flips)


def validate(archive):
    """Return a canonical lookup. No dependency on the local model or vLLM."""
    ref = p.reference()
    db = {(c["k"], c["position"]): c for c in ref["cells"]}
    require(archive["source"] == p.ORIGINAL and archive["tasks"] == ref["tasks"] and
            archive["schedule"] == ref["schedule"] and archive["decoder"] == digest(ref["decoder"]),
            "Mismatched LoRA archive")
    keys = [(row["spec"]["k"], row["spec"]["label"]) for row in archive["rows"]]
    check_keys(keys)
    proof = archive["independent"]
    require(proof["source"] == independent.source() and len(proof["hashes"]) == 172,
            "Independent check missing or stale")
    lookup = {}
    for (k, label), row in zip(keys, archive["rows"], strict=True):
        spec = row["spec"]
        validate_spec(spec, db)
        h = row["projection_sha256"]
        require(check_hash(h), "Missing Q/V hash")
        independent.match(proof["hashes"], k, label, h)
        if label in (p.OLD, p.CURRENT):
            require(h == spec["endpoints"][int(label == p.CURRENT)], "Wrong endpoint weights")
        elif spec["endpoints"][0] != spec["endpoints"][1]:
            require(h not in spec["endpoints"], "Mixed weights match an endpoint")
        receipt = dict(key=digest(spec), receipt=[x["meta_sha256"] for x in row["cells"]])
        require(row["receipt"] == digest(receipt), "Mismatched completed row")
        for i, x in enumerate(row["cells"], 1):
            validate_cell(x, db[k, i])
            if label in (p.OLD, p.CURRENT):
                compare(x, db[k-int(label == p.OLD), i])
        require(len(row["cells"]) == 10, "Missing task")
        lookup[k, label] = row
    for k in range(2, 11):
        require(len({lookup[k, s]["projection_sha256"] for s in p.POLICIES}) == 19,
                "Two placements have identical weights at a transition")
        for i in range(10):
            compare(lookup[k, p.OLD]["cells"][i], lookup[k-1, p.CURRENT]["cells"][i])
    bridge.summarize(archive["prefixes"], lookup)
    return lookup


def load(path=FILE):
    seal = p.HERE / "report" / "verified.json"
    if seal.exists() and Path(path).resolve() == FILE.resolve():
        require(sha(path) == json.loads(seal.read_bytes())["sha256"]["records/answers.json.gz"],
                "Sealed anonymous answer file changed")
    archive = json.loads(gzip.decompress(Path(path).read_bytes()))
    return archive["tasks"], validate(archive), archive["prefixes"]


def encode(archive):
    validate(archive)
    raw = json.dumps(archive, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return gzip.compress(raw, mtime=0)


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == payload, "Existing evidence differs. Use a separate location for a rerun.")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
