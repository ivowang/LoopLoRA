"""Sanity checks for conditioning on both actual decoded outputs."""

import copy
import numpy as np
import pytest
from .joint import summarize, validate
from .effects import by_mask


def sample():
    n = 256
    step = np.arange(n)
    hit = np.zeros((n, 16), bool)
    hit[:, 0] = step % 4 < 2
    hit[:, 15] = (step % 4 == 0) | (step % 4 == 2)
    hit[:, 3] = hit[:, 15]
    hit[:, 12] = hit[:, 0]
    valid = np.ones_like(hit)
    valid[:, 15] = step % 8 != 5
    valid[:, 3] = valid[:, 15]
    elements = np.where(hit, 4, 3)
    elements[step % 16 == 9, 15] = 1
    elements[:, 3] = elements[:, 15]
    data = dict(
        correct=hit,
        format_valid=valid,
        n_elements=np.full(n, 4),
        element_correct=elements,
        stop=valid,
        generated_tokens=np.ones_like(hit, int),
        element_fraction=np.where(valid, elements / 4, np.nan),
    )
    z = np.zeros_like(hit, float)
    z[:, 15] = np.where(step % 4 == 1, -0.75, 0.25)
    z[:, 3] = z[:, 15]
    return z - 1, data


def test_recovery_and_survival():
    z, data = sample()
    task = "binary_matrix"
    rows = summarize(z, data)
    assert len(rows) == 8
    loss = next(r for r in rows if r["pair"] == "0000-1111" and r["group"] == "loss")
    assert (loss["n"], loss["lower"], loss["higher"]) == (64, 64, 0)
    assert loss["delta"] == -0.75
    assert [loss[k] for k in ("invalid", "one", "several")] == [32, 16, 16]
    recover = next(r for r in rows if r["pair"] == "0011-1100" and r["group"] == "gain")
    assert recover["n"] == 64 and recover["delta"] == 0.75
    m = {r["mask"]: r for r in by_mask(task, data)}
    validate(task, rows, m, z.mean(0))
    for field in ("lower", "one", "invalid", "delta", "n"):
        fail = copy.deepcopy(rows)
        bad = next(r for r in fail if r["pair"] == "0000-1111" and r["group"] == "loss")
        bad[field] += 1
        with pytest.raises(ValueError):
            validate(task, fail, m, z.mean(0))


def test_no_loss():
    z, data = sample()
    x = data["correct"] * False
    generated = dict(
        correct=x, format_valid=x, stop=x, generated_tokens=np.ones_like(x, int)
    )
    rows = summarize(z, generated)
    assert all(
        r["delta"] == "" and r["one"] == "" for r in rows if r["group"] != "both_wrong"
    )
    m = {r["mask"]: r for r in by_mask("binary_alternation", generated)}
    validate("binary_alternation", rows, m, z.mean(0))
    with pytest.raises(ValueError):
        validate("binary_alternation", rows[:-1], m, z.mean(0))


def test_wrong_shape_and_validity():
    z, data = sample()
    with pytest.raises(ValueError):
        summarize(z[:20], data)
    with pytest.raises(ValueError):
        summarize(z, dict(data, format_valid=data["correct"] * False))
