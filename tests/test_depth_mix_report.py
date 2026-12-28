"""Regression tests for paired answers. No GPU, model or generation text needed."""
from copy import deepcopy
import json
from itertools import product

import numpy as np
import pytest

from experiments.depth_mix import policy as p
from experiments.depth_mix import records as rec, analysis as a
from experiments.long_training_retention.catalog import digest


def test_panel_keys_and_record_provenance():
    archive = p.reference()
    db = {(x["k"], x["position"]): x for x in archive["cells"]}
    c = db[9, 2]
    receipt = dict(c, calls=1, meta_sha256="e"*64)
    rec.validate_cell(receipt, c)
    for field, bad in (("pass", [1] * 256), ("valid", [2] * 256), ("length", [1] * 256),
                       ("prompts", "f"*64), ("tokens", [0]*256), ("calls", 0), ("texts", "unverified")):
        with pytest.raises(ValueError):
            rec.validate_cell(dict(receipt, **{field: bad}), c)
    complete = list(p.jobs())
    rec.check_keys(complete)
    for wrong in (complete[1:], complete+complete[:1], complete[:-1]+[(1, "OOOO")]):
        with pytest.raises(ValueError):
            rec.check_keys(wrong)


def test_endpoint_audit_distinguishes_repeated_outputs_and_disagreements():
    c = p.reference()["cells"][0]
    orig = rec.compare(c, c)
    assert orig == {"same_rows": 1, "same_texts": 1, "flips": 0}
    alt = deepcopy(c)
    alt["pass"][0] = 1 - alt["pass"][0]
    with pytest.raises(ValueError):
        rec.compare(alt, c)
    alt.update(rows_sha256="8"*64, texts="e"*64)
    assert rec.compare(alt, c) == {"same_rows": 0, "same_texts": 0, "flips": 1}


def test_validate_all_placement_digests_and_masks():
    from experiments.depth_mix import generate as gen
    base = p.reference()
    db = {(c["k"], c["position"]): c for c in base["cells"]}
    spec = gen.bundle(db, 10, "NNNO")
    assert spec["alpha"] == [1, 1, 1, 0]
    assert spec["anchors"] == [9, 10]
    rec.validate_spec(spec, db)
    for key in ("model", "alpha", "endpoints", "anchors"):
        with pytest.raises(ValueError):
            rec.validate_spec(dict(spec, **{key: spec[key][::-1]}), db)
    with pytest.raises(ValueError):
        gen.bundle(db, 1, "OOOO")


def test_receipt_rejects_changed_completed_metadata(tmp_path):
    from experiments.depth_mix import evidence
    spec = {"k": 9, "label": "NNNO"}
    manifest = dict(key=digest(spec), receipt=["5"*64]*10)
    (tmp_path/"complete.json").write_text(json.dumps(manifest))
    evidence.check_receipt(tmp_path, spec, manifest["receipt"])
    with pytest.raises(ValueError):
        evidence.check_receipt(tmp_path, spec, ["e"*64]*10)
    with pytest.raises(ValueError):
        evidence.check_receipt(tmp_path, dict(spec, label="OONN"), manifest["receipt"])


def test_eight_cells_and_history_are_not_interchangeable():
    old, new, mix = np.array(list(product([0, 1], repeat=3)), dtype=np.int8).T
    exit_ok = np.array([1, 1, 1, 0, 1, 0, 1, 1])
    obs = a.events(old, new, mix, exit_ok)
    assert [obs[f"n{i:03b}"] for i in range(8)] == [1] * 8
    assert (obs["lost_recent"], obs["recovered_recent"]) == (1, 0)
    assert (obs["lost_past"], obs["recovered_past"]) == (2, 1)
    assert (obs["exit_intact"], obs["exit_broken"]) == (3, 2)
    assert obs["net"] == 0
    assert a.divide(1, 4) == 25 and a.divide(0, 0) is None
    with pytest.raises(ValueError):
        a.events(old + 1, new, mix, exit_ok)


def test_macro_stages_and_no_future_cells_or_first_row():
    # k=2,3. The two retention scores are 0 and 50, not a pooled 1/3.
    y = np.array([[1, 1, 1], [0, 1, 1], [1, 0, 0]], dtype=float)
    m = a.means(y * 100)
    assert m["A"] == 50 and m["R"] == 25
    assert m["previous"] == 0 and m["earlier"] == 100
    assert m["final"] == pytest.approx(100 / 3) and m["final_old"] == 50
    assert m["immediate"] == pytest.approx(200 / 3)
    y[np.triu_indices(3, 1)] = 0
    assert a.means(y * 100) == m


def test_reproduces_archived_anchors_and_exit_strata():
    base = p.reference()
    db = {(c["k"], c["position"]): c["pass"] for c in base["cells"]}
    new = np.array([[db[k, i] for i in range(1, 11)] for k in range(1, 11)])
    old = new[[0, *range(9)]]
    assert a.means(100 * new.mean(-1))["A"] == pytest.approx(61.1111111)
    assert a.means(100 * new.mean(-1))["R"] == pytest.approx(15.4091059)
    assert a.means(100 * old.mean(-1))["R"] == pytest.approx(23.3908938)
    exit_ok = new[range(9), range(9)]
    events = a.events(old[-1, :9], new[-1, :9], new[-1, :9], exit_ok)
    assert (events["lost_recent"], events["lost_past"]) == (103, 639)
    assert events["recovered_recent"] == events["exit_broken"] == 0


def test_paired_resampling_is_shared_across_prompts_and_stages():
    # The same answer contributes to two different strategies at different stages.
    # Their contributions to R cancel exactly only if all appearances share a draw.
    values = np.zeros((2, 3, 3, 4), dtype=np.int8)
    values[0, 1, 0] = values[1, 2, 0] = [1, 0, 0, 0]
    values[1, 1, 0] = [0, 0, 0, 0]
    # k=2 has twice the within-stage weight of the k=3 cell.
    unit = a.prompt_contributions(values)
    assert unit["R"].shape == (2, 3, 4)
    assert np.array_equal(unit["R"][0], 2*unit["R"][1])
    draws = a.resample(unit, draws=256, seed=8)
    assert np.std(draws["R"][:, 1]) > 0
    np.testing.assert_allclose(draws["R"][:, 0], 2 * draws["R"][:, 1])
    np.testing.assert_array_equal(draws["R"], a.resample(unit, draws=256, seed=8)["R"])
    np.testing.assert_array_equal(draws["A"], 0)
