from copy import deepcopy
import numpy as np
import pytest
from .panels import (
    QuestionPanel,
    encode,
    decode,
    registry,
    stage,
    series,
    ref,
    canonical_bits,
    read_bits,
)
from .design import Run, training


def test_points():
    from .evaluate import points

    keys = registry()
    assert keys[0] == "start" and len(set(keys)) == len(keys) == 163
    assert set(keys) == set(points(["start", *[r.key for r in training()]]))
    assert stage(211, "sft", "MIC", 64) == stage(211, "sft", "MCI", 64)
    assert ref(307, "rl", "MCI", 48) == "307-rl-MCI16@048"
    assert ref(401, "rl", "MCI", 96) == "401-rl-MCI32@096"
    assert ref(401, "rl", "MIX", 96) == "401-rl-MIX@096"
    assert len(registry((211,), ("sft",))) == 28
    assert len(series(Run(307, "sft", "MIX"))) == 5
    for bad in (
        (211, "sft", "CMI", 48),
        (211, "sft", "RR", 64),
        (211, "sft", "MCI", 193),
    ):
        with pytest.raises(ValueError):
            ref(*bad)


def test_bits():
    x = np.array([0, 1, 0, 1, 1, 1, 1, 1, 1])
    b = canonical_bits(x)
    assert np.array_equal(x, read_bits(b, len(x)))
    for invalid in ("", b[1:], "ffff", b + "04"):
        with pytest.raises(ValueError):
            read_bits(invalid, len(x))


def test_public_anonymous():
    r = np.random.default_rng(1)
    n = 18
    groups = list(
        map(str, [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
    )
    all_state = r.integers(0, 2, (28, n))
    categories = ["s" + str(j % 4) for j in range(n)]
    chosen = r.integers(0, 2, (28, n))
    first_gold = np.zeros(n, int)
    chosen[all_state == 1] = 0
    p = QuestionPanel("mmlu_pro", categories, groups, all_state, chosen, first_gold)
    data = encode(p)
    u = decode("mmlu_pro", data, 28)
    assert encode(u) == data
    assert np.array_equal(all_state.sum(-1), u.success.sum(-1))
    assert np.array_equal(chosen.sum(-1), u.aux.sum(-1))
    assert len(set(u.ids)) == 17
    assert all("uid" not in x for x in data)
    v = deepcopy(data)
    v[0]["score"] = "foo"
    with pytest.raises(ValueError):
        decode("mmlu_pro", v, 28)
    v = deepcopy(data)
    v[-1]["n"] = 0
    with pytest.raises(ValueError):
        decode("mmlu_pro", v, 28)
    v = deepcopy(data)
    v[1]["first_gold"] = 3
    with pytest.raises(ValueError):
        decode("mmlu_pro", v, 28)
