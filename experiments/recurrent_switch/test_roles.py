import numpy as np
import pytest
from .roles import (
    KEY,
    four,
    compare,
    conditional,
    paths8,
    expand8,
    check_phase,
    cross_checks,
    paired_signs,
    compare_specs,
    binary,
)


def test_order_and_changes():
    x = np.zeros((256, 16))
    for m, v in {"0000": -4, "1100": -3, "0011": -1, "1111": -2}.items():
        x[:, int(m, 2)] = v
    assert list(four(x)[0]) == [-4, -3, -1, -2]
    assert KEY == ("0000", "1100", "0011", "1111")
    a, b = four(x), four(x)[:, [0, 2, 1, 3]]
    own, later, paired = compare(a, b)
    assert own["change"] == 2 and own["placement"] == 2 and own["interaction"] == -2
    assert own["late_change"] == 3 and own["early_change"] == 1
    assert paired["placement"] == paired["placement_lo"] == 4
    assert later["placement"] == -2
    check_phase(own)
    with pytest.raises(ValueError):
        check_phase(dict(own, early=-1))
    with pytest.raises(ValueError):
        compare(a, b[:-1])
    with pytest.raises(ValueError):
        four(a)


def test_pairing_is_within_question_and_not_gains_over_baseline():
    rng = np.random.default_rng(311)
    x = rng.integers(0, 2, (256, 4)) * 100.0
    a, b, c = compare(x, x.copy())
    assert c["placement_lo"] == c["placement_hi"] == 0
    assert b["placement_hi"] > b["placement_lo"]
    d = x[:, [0, 2, 1, 3]]
    p = paired_signs(x, d)
    assert (
        p["own_up_later_up"] == p["own_down_later_down"] == 0 and sum(p.values()) == 256
    )
    counts = paths8(x, d)
    recovered = expand8(counts)
    assert np.array_equal(recovered[1], recovered[0][:, [0, 2, 1, 3]])
    assert paths8(*recovered) == counts
    assert all(len(r["bits"]) == 8 for r in counts)
    with pytest.raises(ValueError):
        paths8(x, d / 3)
    with pytest.raises(ValueError):
        expand8(counts + counts[:1])
    with pytest.raises(ValueError):
        binary(x[:, 0], x[:, 1] / 3)
    with pytest.raises(ValueError):
        expand8([dict(counts[0], bits="x" * 8)] + counts[1:])


def test_conditional_subset_and_nonpaired_coverage():
    x = np.zeros((256, 4))
    x[:10, 2] = 100
    a = conditional(x, np.arange(100))
    assert a["n"] == 100 and a["late_minus_early"] == 10 and a["late_only"] == 10
    assert conditional(x, [])["late_minus_early"] == ""
    with pytest.raises(ValueError):
        conditional(x, [0, 0, 0])
    with pytest.raises(ValueError):
        conditional(x, [256])


def test_shared_updates_with_different_question_sets():
    def row(task, phase, j):
        return dict(
            task=task,
            phase=phase,
            budget=16000,
            pre=j,
            post=j + 1,
            first=str(j),
            second=str(j + 1),
        )

    a = row("binary_alternation", "later", 2)
    b = row("binary_matrix", "acquisition", 2)
    cross_checks([a, b])
    with pytest.raises(ValueError):
        cross_checks([a, dict(b, second="x")])
    with pytest.raises(ValueError):
        cross_checks([a, dict(b, post=5)])
    base = dict(
        task="binary_matrix",
        budget=16000,
        ids_sha256="x",
        tokens_sha256="y",
        base="o",
        tokenizer_and_model="t",
        torch="1",
        transformers="2",
    )

    def ck(k):
        return dict(
            k=k, step=k * 100, training_record=str(k), projection=str(k), model=str(k)
        )

    t = dict(base, phase="acquisition", checkpoints=[ck(2), ck(3)])
    u = dict(base, checkpoints=[ck(3), ck(4)])
    compare_specs(t, u)
    with pytest.raises(ValueError):
        compare_specs(t, dict(u, ids_sha256="s"))
    with pytest.raises(ValueError):
        compare_specs(t, dict(u, checkpoints=t["checkpoints"]))
