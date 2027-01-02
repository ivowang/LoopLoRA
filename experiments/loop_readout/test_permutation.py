import numpy as np
import pytest
from hashlib import sha256
from .permutation import permutations, pack_content, gold_slots, foreign, encode_new


def test_unseen_determinism_and_correct_coordinates():
    p = permutations("test-id")
    assert np.array_equal(p, permutations("test-id"))
    assert list(p[0]) == sorted(
        range(10),
        key=lambda j: sha256(f"loop-perm/20270102/test-id/0/{j}".encode()).digest(),
    )
    assert (
        len(set(map(tuple, p)) | {tuple(np.roll(np.arange(10), r)) for r in range(10)})
        == 13
    )
    a = np.stack([p, permutations("x")])
    for gold in (0, 4, 9):
        targets = gold_slots(a, np.array([gold, gold]))
        assert np.all(np.take_along_axis(a, targets[..., None], axis=-1) == gold)
    content = np.tile(np.arange(10), (2, 1))
    assert np.array_equal(pack_content(a, content), a)
    with pytest.raises(ValueError):
        gold_slots(np.zeros_like(a), np.array([0, 0]))
    with pytest.raises(ValueError):
        gold_slots(a, np.array([0, -1]))


def test_within_subject_negative_control():
    labels = ["a", "b"] * 13
    j = foreign(labels)
    assert j.shape == (26, 8)
    for i, v in enumerate(j):
        assert (
            i not in v and len(set(v)) == 8 and all(labels[k] == labels[i] for k in v)
        )
    with pytest.raises(ValueError):
        foreign(labels + ["c"])


def test_template_never_reads_labels_or_allows_duplicate_presentation():
    x = dict(question_id=3, options=list("0123456789"), question="dummy")

    def encode(msg):
        assert msg.endswith("Answer with only the letter of the correct option.")
        return list(msg.encode())

    origin = [[k] for k in range(10)]
    items = encode_new(x, origin, encode)
    assert len(items) == 3 and items == encode_new(
        dict(x, answer_index=2), origin, encode
    )
    with pytest.raises(ValueError):
        encode_new(x, [items[0], *origin[1:]], encode)
    with pytest.raises(ValueError):
        encode_new(x, origin, lambda m: [5])
