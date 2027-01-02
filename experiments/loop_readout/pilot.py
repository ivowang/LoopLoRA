"""Only the authenticated, private first-stage evaluation shards are used."""

import numpy as np
from experiments.posttraining.audit import require, tokenizer
from experiments.posttraining.common import digest, sha, write, verified_corpus
from experiments.posttraining.formatting import table, one
from experiments.posttraining.mmlu_check import ENDS, source, inputs, receipt
from experiments.posttraining.mmlu_report import reference, load_shards
from experiments.posttraining.records import read
from .inputs import target, save_array


def proof():
    rows = table("mmlu-timing")
    hashes = []
    for i in range(4):
        h = sha(receipt(i))
        for key in ENDS:
            require(
                one(rows, shard=i, point=key)["receipt"] == h, "Wrong pilot samples"
            )
        hashes.append(h)
    return digest(hashes)


def saved():
    d = target()
    meta = read(d / "pilot.json")
    p = d / "pilot.npz"
    require(
        meta
        == dict(
            sha=sha(p), keys=list(ENDS), manifest=proof(), dataset=digest(source())
        ),
        "Pilot cache mismatch",
    )
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def collect():
    verified_corpus()
    tok = tokenizer()
    raw = source()
    rows, config = inputs(tok, raw)
    manifest = proof()
    pred, _ = load_shards(tok, raw, rows, config)
    all_z = np.full((len(ENDS), len(raw), 10), -1, dtype=np.int8)
    for i, k in enumerate(ENDS):
        for j, v in enumerate(pred[k]):
            all_z[i, j, : len(v)] = v
    arrays = dict(cyclic=all_z, original=all_z[:, :, 0])
    for kind in ("fixed", "primary"):
        arrays[kind] = np.asarray(
            [reference(rows, k, kind) for k in ENDS], dtype=np.int8
        )
    d = target()
    p = d / "pilot.npz"
    save_array(p, **arrays)
    write(
        d / "pilot.json",
        dict(sha=sha(p), keys=list(ENDS), manifest=manifest, dataset=digest(raw)),
    )
    require(
        all(np.array_equal(v, arrays[k]) for k, v in saved().items()),
        "Pilot replay failed",
    )


if __name__ == "__main__":
    collect()
