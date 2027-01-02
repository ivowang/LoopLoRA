import numpy as np
import pytest

from .threshold import (
    rules,
    minimum,
    reduce_cell,
    encode_margin,
    decode_margin,
    witness,
)


def test_exact_partition_and_invariance():
    r = rules()
    assert r.shape == (1882, 16)
    assert np.all(minimum(r) == 0)
    patterns = np.random.default_rng(21).integers(0, 2, (41, 16))
    d = minimum(patterns)
    assert np.array_equal(minimum(1 - patterns), d)
    assert np.array_equal(
        minimum(
            patterns.reshape(41, 2, 2, 2, 2).transpose(0, 2, 4, 1, 3).reshape(41, 16)
        ),
        d,
    )
    # Two different pairs each touch each of four rounds exactly once.
    mixed = np.full((1, 16), -1)
    mixed[0, [3, 12]] = 1
    mixed[0, [5, 10]] = 0
    assert minimum(mixed)[0] == 1 and witness(mixed[0]) == (3, 12, 5, 10)
    mixed[0, 10] = -1
    assert minimum(mixed)[0] == 0 and witness(mixed[0]) is None
    with pytest.raises(ValueError):
        minimum(np.zeros((10, 15)))
    with pytest.raises(ValueError):
        minimum(np.ones((1, 16)) * 2)


def test_additive_margin_can_have_nonzero_hit_interaction():
    z = np.array([int(x.bit_count() < 3) for x in range(16)])
    assert z[15] - z[3] - z[12] + z[0] == -1
    assert minimum(z[None, :])[0] == 0
    y = np.stack([z, z, np.zeros(16, int), np.ones(16, int)])
    summary = reduce_cell(y, True)
    assert summary["impossible"] == summary["mixed_two"] == 0
    assert summary["lost"] == summary["joint_only"] == summary["min3"] == 2
    assert summary["count_errors"] == summary["min4"] == 0


def test_both_count_cases_and_partial_masks():
    z = np.array([int(x & 1 == 0) for x in range(16)])
    a = reduce_cell(np.stack([z, z]), True)
    assert a["mixed_two"] == 2 and a["count_errors_two"] == 6
    assert a["impossible"] == 0 and a["item_den"] == 2
    z = np.resize(np.array([-0.5, -0.125, 0, 0.125, 0.5]), (256, 16))
    table = encode_margin(z)
    raw, strong = decode_margin(table)
    assert (strong != -1).sum() == (np.abs(z) >= 0.5).sum()
    assert (raw != -1).sum() == (z != 0).sum()
    assert np.all(strong[raw == -1] == -1)
    weak = np.full((5, 16), -1)
    b = reduce_cell(weak, False)
    assert b["scored"] == 0 and b["errors"] == 0 and b["error_pct"] == ""
    with pytest.raises(ValueError):
        reduce_cell(weak, True)
    with pytest.raises(ValueError):
        decode_margin(table[:-1])


def test_hold_out_all_six_positions_before_searching():
    from .threshold import completion

    z = np.zeros((1, 16), int)
    assert completion(z)["ambiguous"] == 6
    z[0, 15] = 1
    baseline = completion(z)
    assert baseline == dict(no_fit=0, ambiguous=0, forced_right=6, forced_wrong=0)
    z[:, [5, 10]] = 1
    result = completion(z)
    assert result["forced_wrong"] == 2 and result["forced_right"] == 4
    # No constraints distinguish the majority rules k>=2 and k>=3.
    z[0] = [int(i.bit_count() >= 2) for i in range(16)]
    assert completion(z)["ambiguous"] == 6
    q = np.zeros((1, 16), int)
    q[0, [0, 15]] = 1
    assert completion(q)["no_fit"] == 6
    with pytest.raises(ValueError):
        completion(np.full((1, 16), -1))


def test_partial_impossibility_without_balanced_four_mask_witness():
    # 2*0000 + 0111 = 0001 + 0010 + 0100. Not certified just by 2 vs. 2.
    z = np.full((1, 16), -1)
    z[0, [0, 7]] = 1
    z[0, [1, 2, 4]] = 0
    assert witness(z[0]) is None
    assert minimum(z)[0] == 1


def test_only_same_device_proofs():
    from .threshold import local_proofs, BUDGETS, TASKS

    p = [dict(budget=n, task=t, endpoints="local_A800") for n in BUDGETS for t in TASKS]
    local_proofs(p)
    with pytest.raises(ValueError):
        local_proofs(p + p[:1])
    p[0]["endpoints"] = "archived_5090"
    with pytest.raises(ValueError):
        local_proofs(p)
