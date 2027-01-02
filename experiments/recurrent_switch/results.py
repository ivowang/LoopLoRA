"""Read numeric local results in the historical row order, without loading Torch."""
from pathlib import Path

import numpy as np

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha, write
from experiments.peft_replication.protocol import check
from . import BATCH, BUDGETS, CHOICE, CHUNK, MASKS, MATRICES, ROWS, TASKS


def validate(data, spec):
    task = spec["task"]
    check(task in TASKS and spec["budget"] in BUDGETS and spec["masks"] == list(MASKS)
          and spec["batch"] == BATCH, "Unexpected intervention spec")
    vectors = {"index", "n_answer"}
    scores = {"answer_logp", "target_logp", "eos_logp"}
    if task in MATRICES:
        vectors.update(("n_digit", "n_syntax"))
        scores.update(("digit_logp", "syntax_logp"))
    if task == CHOICE:
        scores.update(("margin", "choice_correct", "choice_tie"))
    check(data.keys() == vectors | scores, "Unexpected result fields")
    for key in vectors:
        x = data[key]
        check(x.shape == (CHUNK,) and x.dtype.kind == "i", f"Invalid vector {key}")
        if key == "index":
            check(len(np.unique(x)) == CHUNK and 0 <= x.min() <= x.max() < ROWS, "Invalid index")
        else:
            check(0 < x.min() <= x.max() < 2048, f"Invalid token count {key}")
    for key in scores:
        x = data[key]
        kind = "b" if key.startswith("choice_") else "f"
        check(x.shape == (CHUNK, len(MASKS)) and x.dtype.kind == kind and np.isfinite(x).all()
              and (not key.endswith("_logp") or x.max() <= 0), f"Invalid scores {key}")
    n = data["n_answer"][:, None]
    body = n * data["answer_logp"]
    check(np.allclose(body + data["eos_logp"], (n + 1) * data["target_logp"],
                      rtol=0, atol=1e-9), "Inconsistent EOS split")
    if task in MATRICES:
        d, s = data["n_digit"][:, None], data["n_syntax"][:, None]
        check(np.array_equal(n, d + s), "Inconsistent matrix token count")
        check(np.allclose(body, d * data["digit_logp"] + s * data["syntax_logp"],
                          rtol=0, atol=1e-9), "Inconsistent matrix split")
    if task == CHOICE:
        check(np.all(n == 1) and np.array_equal(data["choice_correct"], data["margin"] > 0)
              and np.array_equal(data["choice_tie"], data["margin"] == 0), "Wrong choice result")


def load_chunk(folder, j, spec, index=None):
    receipt = read(folder / f"chunk-{j}.json")
    file = folder / f"chunk-{j}.npz"
    check(receipt["spec"] == spec and receipt["chunk"] == j, "Different chunk spec")
    check(receipt["native_rows"] == [CHUNK, CHUNK] and receipt["null_rows"] == CHUNK,
          "Missing endpoint or null parity")
    check(sha(file) == receipt["sha256"], "Chunk hash differs")
    with np.load(file, allow_pickle=False) as saved:
        data = dict(saved)
    validate(data, spec)
    check(receipt["index_sha256"] == digest(data["index"].tolist())
          and (index is None or np.array_equal(data["index"], index)), "Unexpected row index")
    return data


def save_chunk(folder, j, spec, data, stats):
    """Publish the receipt last. An interrupted NPZ without its receipt is uncommitted."""
    validate(data, spec)
    receipt = folder / f"chunk-{j}.json"
    check(not receipt.exists(), "Refusing to replace existing receipt")
    file = folder / f"chunk-{j}.npz"
    with atomic(file) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    write(receipt, dict(chunk=j, spec=spec, sha256=sha(file), stats=stats,
                        index_sha256=digest(data["index"].tolist()),
                        native_rows=[CHUNK, CHUNK], null_rows=CHUNK))
    load_chunk(folder, j, spec, data["index"])


def read_cell(path):
    """Return [256, 16] scores and [256] counts, ordered by original dev position."""
    folder = Path(path)
    spec = read(folder / "chunk-0.json")["spec"]
    check((folder.name, folder.parent.name) == (spec["task"], str(spec["budget"])),
          "Wrong task or budget directory")
    chunks = [load_chunk(folder, j, spec) for j in range(ROWS // CHUNK)]
    joined = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    order = np.argsort(joined["index"])
    check(np.array_equal(joined["index"][order], np.arange(ROWS)), "Incomplete dev row order")
    return {k: v[order] for k, v in joined.items()}
