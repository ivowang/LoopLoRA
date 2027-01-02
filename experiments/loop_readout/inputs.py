"""Create a prompt-only cache. The worker receives IDs, no correct answers."""

from pathlib import Path
import string
import numpy as np
from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import atomic, digest, sha, write
from experiments.posttraining.decode import prompt_ids
from experiments.posttraining.evaluate import label_hash
from experiments.posttraining.external import choice
from experiments.posttraining.mmlu_check import source, rotate
from experiments.posttraining.records import read
from experiments.order_scale.design import out
from .design import select_pool, spec, coordinates, template, pack, offsets, K

CAP = 8192


def target():
    return out() / "loop-readout"


def data_version(kind):
    pkg = Path(__file__).parent
    old = pkg.parent / "posttraining"
    return dict(
        panel=kind,
        suite=label_hash("mmlu_pro"),
        source=digest(
            [
                sha(p)
                for p in (
                    pkg / "design.py",
                    pkg / "inputs.py",
                    old / "mmlu_check.py",
                    old / "external.py",
                    old / "decode.py",
                )
            ]
        ),
    )


def save_array(p, **arrays):
    with atomic(p) as t, t.open("wb") as f:
        np.savez(f, **arrays)


def signature(ids, off, letters):
    import hashlib

    return digest(
        [
            (x.shape, str(x.dtype), hashlib.sha256(x.tobytes()).hexdigest())
            for x in (ids, off, letters)
        ]
    )


def selected():
    raw = source()
    sel = select_pool(raw)
    require(len(sel) == 8523, "Changed filtering")
    return raw, sel


def validate(kind, arrays):
    ids, off, letters = arrays
    require(ids.dtype == np.int32 and np.min(ids) >= 0 and ids.ndim == 1, "Token ids")
    require(
        len(off) == len(coordinates(kind)) + 1
        and off.ndim == 1
        and off[-1] == len(ids),
        "Coordinates",
    )
    require(
        letters.shape == (K,) and (np.diff(letters) > 0).all(),
        "Distinct ordered labels",
    )
    require(sum(map(len, pack(off, CAP))) == len(off) - 1, "Prompt packing")
    return signature(*arrays)


def build(tok, kind, raw, sel):
    allowed = [
        tok.encode(x, add_special_tokens=False) for x in string.ascii_uppercase[:K]
    ]
    require(all(len(x) == 1 for x in allowed), "Use single-token choices")
    letters = np.array([x[0] for x in allowed], np.int64)

    def encode(i, r, t):
        x = raw[sel[i]]
        msg = template(x, r, t)
        if t == 0:
            require(msg == choice(rotate(x, r))[0], "Unmatched pilot template")
        return prompt_ids(tok, msg)

    ids, off = offsets([encode(i, r, t) for i, r, t in coordinates(kind)])
    h = validate(kind, (ids, off, letters))
    d = target() / kind
    meta = dict(
        **data_version(kind), shape=list(spec(kind)), selection=digest(sel), prompts=h
    )
    if (d / "cache.json").is_file():
        require(read(d / "cache.json") == meta, "Changed cache")
        get(kind)
    else:
        save_array(d / "inputs.npz", ids=ids, off=off, letters=letters)
        write(d / "cache.json", meta)
    print(
        "inputs",
        kind,
        len(off) - 1,
        len(ids),
        len(list(pack(off, CAP))),
        max(np.diff(off)),
        h[:12],
        flush=True,
    )


def get(kind):
    d = target() / kind
    cfg = read(d / "cache.json")
    require(
        all(cfg[k] == v for k, v in data_version(kind).items()), "Changed input code"
    )
    with np.load(d / "inputs.npz", allow_pickle=False) as data:
        arrays = tuple(data[k] for k in ("ids", "off", "letters"))
    require(validate(kind, arrays) == cfg["prompts"], "Cache checksum")
    return arrays


def flattened(ids, off, indices):
    return [ids[off[i] : off[i + 1]] for i in indices]


if __name__ == "__main__":
    raw, sel = selected()
    tok = tokenizer()
    for kind in ("shift", "cross"):
        build(tok, kind, raw, sel)
