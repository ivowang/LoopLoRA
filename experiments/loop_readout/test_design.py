import string
import numpy as np
import pytest
from .design import (
    select_pool,
    locations,
    template,
    coordinates,
    pack,
    offsets,
    readout_names,
    choose,
    spec,
    split_positions,
)
from experiments.posttraining.external import choice
from experiments.posttraining.mmlu_check import rotate


def example(i):
    return dict(
        question_id=i,
        question=f"question {i}",
        options=[f"response {n}" for n in range(10)],
        answer_index=i % 10,
        answer=string.ascii_uppercase[i % 10],
    )


def test_pool_is_disjoint_and_gold_blind():
    q = [example(i) for i in range(20)]
    ids = select_pool(q)
    assert sorted(ids) == list(range(20))
    assert select_pool([dict(x, answer_index=1, answer="B") for x in q]) == ids
    extras = [
        dict(q[0], question_id=99, options=q[0]["options"][::-1]),
        dict(example(88), options=["A"] * 10),
        dict(example(34), options=list("01234")),
    ]
    assert select_pool([*q, *extras]) == [i for i in ids if i != 0]
    with pytest.raises(ValueError):
        select_pool([*q, dict(q[0], question="new text")])
    assert split_positions("shift") == range(2048)
    assert split_positions("cross") == range(512, 640)


def test_labels_and_slots():
    x = example(7)
    cnt = np.zeros((10, 10, 10), int)
    for r in range(10):
        assert template(x, r, 0) == choice(rotate(x, r))[0]
        for t in range(10):
            lines = template(x, r, t).splitlines()[2:12]
            for j in range(10):
                p, letter = locations(j, r, t)
                assert (
                    lines[p] == f"{string.ascii_uppercase[letter]}. {x['options'][j]}"
                )
                cnt[j, p, letter] += 1
    assert (cnt == 1).all()
    assert template(x, 1, 5) == template(dict(x, answer_index=8, answer="I"), 1, 5)
    assert len(coordinates("shift")) == 20480 and len(coordinates("cross")) == 12800
    assert len(set(coordinates("cross"))) == 12800
    for bad in (-1, 10, 11):
        with pytest.raises(ValueError):
            template(x, 0, bad)


def test_batched():
    data = [[1, 2], [3], [4, 5, 6], [1, 2, 3, 4]]
    flat, off = offsets(data)
    for i, seq in enumerate(data):
        assert flat[off[i] : off[i + 1]].tolist() == seq
    batches = list(pack(off, 5))
    ids = [n for b in batches for n in b]
    assert sorted(ids) == list(range(4))
    assert all(sum(len(data[i]) for i in b) <= 5 for b in batches)
    with pytest.raises(ValueError):
        list(pack([0, 2, 2], 3))
    with pytest.raises(ValueError):
        list(pack([0, 2, 7], 4))


def test_states():
    assert len(readout_names("main")) == 23
    assert len(readout_names("pilot")) == 5
    assert len(readout_names("window")) == 8
    assert len(readout_names("others")) == 30
    assert choose(["pilot", "start", "211-rl-RR@192"]) == readout_names("pilot") + [
        "211-rl-RR@192"
    ]
    assert spec("shift") == (4, 2048, 10, 1, 10)
    assert spec("cross") == (4, 128, 10, 10, 10)
    for k in ["other", "211-rl-RR@048", "101-rl-RR@192", "bad"]:
        with pytest.raises(ValueError):
            choose([k])
