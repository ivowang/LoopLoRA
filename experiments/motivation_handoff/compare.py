"""Matched, ordered development answers. No prompt or generated text is exported."""
from hashlib import sha256
import json


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reply_dir(root, tag, arm, n):
    if tag == "inkling-trace":
        return root / f"native/eval/{tag}/{arm}/{n}/replay"
    return root


def replay_binding(spec, merged, runtime):
    """Bind local batches to the actual merged weights, including interrupted Inkling tasks."""
    original = spec["projection"]
    return digest([spec, merged, runtime]), None if original is None else original == merged


def token_key(row):
    if "token_ids" in row:
        ids = row["token_ids"]
        if not isinstance(ids, list) or len(ids) != row["generated_tokens"]:
            raise ValueError("Missing or truncated token sequence")
        return digest(ids)
    key = row.get("token_ids_sha256", "")
    if len(key) != 64 or row["generated_tokens"] < 1:
        raise ValueError("Missing token digest")
    return key


def changes(reference, local):
    if not reference or [x["id"] for x in reference] != [x["id"] for x in local]:
        raise ValueError("Different ordered development IDs")
    result = dict(rows=len(local), changed_tokens=0, changed_text=0, changed_stop=0, changed_any=0)
    for a, b in zip(reference, local, strict=True):
        tokens = token_key(a) != token_key(b) or a["generated_tokens"] != b["generated_tokens"]
        text = a["prediction"] != b["prediction"]
        stop = a["finish_reason"] != b["finish_reason"]
        result["changed_tokens"] += tokens
        result["changed_text"] += text
        result["changed_stop"] += stop
        result["changed_any"] += tokens or text or stop
    return result
