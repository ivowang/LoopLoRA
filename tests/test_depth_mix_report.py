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
    receipt["grades"] = rec.grade_id(receipt)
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
    with pytest.raises(ValueError):
        a.events(old / 2, new, mix, exit_ok)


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


def test_independent_fold_hashes_every_call_including_fused_controls():
    import hashlib
    import torch
    from experiments.depth_mix import independent as verify
    base = torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16)
    old = (torch.tensor([[1., 4.]]), torch.tensor([[1.25]]))
    new = (torch.tensor([[2., -3.]]), torch.tensor([[-1.25]]))
    h = {name: hashlib.sha256() for name in p.POLICIES}
    verify.extend(h, "example", base, old, new)
    assert len({s.hexdigest() for s in h.values()}) == 19
    for label, ratios in [("NNNO", [1, 1, 1, 0]), ("U25", [.25]*4), ("U75", [.75]*4)]:
        v = hashlib.sha256(b"example")
        for d, ratio in enumerate(ratios):
            expected = torch.tensor([[.25+1.25*(1-ratio)-2.5*ratio, -.5+5*(1-ratio)+3.75*ratio]])
            v.update(bytes([d])+expected.bfloat16().view(torch.uint8).numpy().tobytes())
        assert v.hexdigest() == h[label].hexdigest()


def test_independent_proof_rejects_relabelled_mask_even_if_endpoints_match():
    from experiments.depth_mix import independent as verify
    sample = {"10/NNNO": "e"*64, "10/ONNN": "a"*64}
    verify.match(sample, 10, "ONNN", "a"*64)
    with pytest.raises(ValueError):
        verify.match(sample, 10, "NNNO", "a"*64)


def toy_panel():
    """Keep interventions equal to current so every non-endpoint difference is known."""
    archive = p.reference()
    db = {(c["k"], c["position"]): c for c in archive["cells"]}
    panel = {}
    for k, s in p.jobs():
        j = k - int(s == p.OLD)
        panel[k, s] = dict(projection_sha256=db[j, 1]["projection_sha256"],
                           cells=[dict(db[j, i], k=k, calls=9) for i in range(1, 11)])
    return archive["tasks"], panel


def test_report_reconciles_unequal_subsets_and_all_cells():
    from experiments.depth_mix import tables
    names, panel = toy_panel()
    data = tables.compute(names, panel, draws=64)
    assert all(len(data[key]) == n for key, n in {
        "cells": 1720, "summary": 19, "paired": 35, "depths": 4, "events": 1026,
        "stages": 171, "endpoints": 280, "gaps": 171}.items())
    rows = {r["label"]: r for r in data["summary"]}
    assert rows["NNNO"]["dA"] == rows["NNNO"]["dR"] == 0
    assert rows["NNNO"]["active_A"] == pytest.approx(61.1111111111 * 9 / 7)
    assert rows["NNNO"]["immediate"] == pytest.approx(55.546875)
    assert rows["OOOO"]["dR"] == pytest.approx(7.9817881)
    assert all(r["same_rows"] and not r["flips"] for r in data["endpoints"])
    strata = {(r["label"], r["scope"]): r for r in data["strata"]}
    recent = strata["NNNO", "old"]
    assert (recent["n100"], recent["n011"], recent["n111"], recent["n000"]) == (1151, 454, 1475, 8440)
    assert recent["lost_recent"] == 1060 and recent["lost_past"] == 2560
    assert recent["exit_broken"] == 0
    assert strata["NNNO", "new"]["n011"] == 1237
    assert strata["OOOO", "new"]["n010"] == 1237
    assert strata["OOOO", "terminal"]["recovered_recent"] == 103
    assert strata["OOOO", "terminal"]["recovered_past"] == 0
    assert sum(r["active"] for r in data["stages"] if r["label"] == "NNNN") == 7
    assert all(r["kept_pct"] is None for r in data["stages"] if r["k"] in (4, 5))
    assert all(r["dR"] == pytest.approx(r["rescue"]+r["extra"]-r["displaced"]-r["damaged"])
               for r in data["summary"])


def test_depth_effects_and_uniform_matching_have_correct_sign():
    from experiments.depth_mix import tables
    names, panel = toy_panel()
    data = tables.compute(names, panel, draws=32)
    effects = data["depths"]
    delta = a.means(100 * a.values(panel)[0].mean(-1))["A"] - 8.203125
    assert all(r["A"] == pytest.approx(delta / 8) for r in effects)
    h = next(r for r in data["paired"] if r["kind"] == "uniform" and r["label"] == "NOOO")
    assert h["against"] == "U25" and h["R"] == h["R_lo"] == h["R_hi"] == 0
    assert all(r["d_line"] == pytest.approx(0) for r in data["summary"])


def test_adjacent_only_local_bridge_and_answer_prefix():
    from experiments.depth_mix import bridge
    rows = bridge.positions()
    assert len(rows) == 465 and len({(i, q) for i, q, pos, z in rows}) == 465
    assert sum(z[8] > 0 for i, q, pos, z in rows) == 299
    assert sum(z[1] > 0 for i, q, pos, z in rows) == 138
    assert bridge.status([1, 2, 3, 4], [1, 3, 3, 4], 2) == "earlier"
    assert bridge.status([1, 2, 3, 4], [1, 2], 2) == "at"
    assert bridge.status([1, 2, 3, 4], [1, 2, 3, 5], 2) == "through"
    assert bridge.status([1, 2, 3, 4], [1, 2, 4], 2) == "at"
    with pytest.raises(ValueError):
        bridge.status([1], [1, 2], 1)


def test_bridge_counts_cannot_conflate_native_score_and_accepted_answer():
    from experiments.depth_mix import bridge
    record = dict(through=100, earlier=145, at=220, correct=40, native=120, native_correct=33,
                  through_correct=38, native_through=80, n=465)
    bridge.check(record)
    for key, bad in (("through_correct", 41), ("native", 481), ("at", 221), ("native_through", 110)):
        with pytest.raises(ValueError):
            bridge.check(dict(record, **{key: bad}))


def test_published_tables_include_every_stage_and_paired_comparison(tmp_path):
    from experiments.depth_mix import tables, report, bridge
    names, lookup = toy_panel()
    data = tables.compute(names, lookup, draws=32)
    cases = bridge.positions()
    status = {s: ["through" if s == p.OLD else "at"] * 465 for s in p.POLICIES}
    data["prefixes"] = bridge.summarize(dict(panel=digest(cases), states=status), lookup)
    report.publish(tmp_path, names, data)
    assert len((tmp_path/"events.csv").read_text().splitlines()) == 1027
    assert len((tmp_path/"prefixes.csv").read_text().splitlines()) == 20
    for s in p.POLICIES:
        path = tmp_path/"matrices"/f"{s}.md"
        assert path.is_file() and path.read_text().count(" | 10 ") >= 1
        assert f"matrices/{s}.md" in (tmp_path/"README.md").read_text()
    assert "NNNO" in (tmp_path/"placement.md").read_text()
    assert "OOON" in (tmp_path/"answers.md").read_text()
    assert "0 / 0" not in (tmp_path/"answers.md").read_text()
    assert "440,320" in (tmp_path/"audit.md").read_text()
    original = {x.name: x.read_bytes() for x in tmp_path.iterdir() if x.is_file()}
    report.publish(tmp_path, names, data)
    assert original == {x.name: x.read_bytes() for x in tmp_path.iterdir() if x.is_file()}


def test_figure_data_use_signed_effects_and_weighted_delta():
    from experiments.depth_mix import tables, figures
    names, lookup = toy_panel()
    data = tables.compute(names, lookup, draws=32)
    blocks = figures.transition_panels(data)
    assert [x.shape for x in blocks] == [(9, 3), (9, 3), (10, 3)]
    assert not any(x.any() for x in blocks)
    for row in data["summary"]:
        plus, minus = figures.contributions(row)
        assert sum(plus) - sum(minus) == pytest.approx(row["dR"])
    row = dict(data["summary"][0], dR=1)
    with pytest.raises(ValueError):
        figures.contributions(row)
    assert len(figures.ordered_comparisons(data["paired"])) == 14
    with pytest.raises(ValueError):
        figures.ordered_comparisons(data["paired"] * 2)


def test_independent_summary_checks_detect_wrong_denominators_and_flipped_answers():
    from experiments.depth_mix import tables, verify
    names, panel = toy_panel()
    data = tables.compute(names, panel, draws=32)
    verify.audit(data, panel)
    for table, field in (("summary", "R"), ("stages", "A"), ("events", "n111"),
                         ("strata", "exit_broken"), ("cells", "correct"), ("depths", "A"),
                         ("paired", "R"), ("gaps", "delta")):
        data[table][0][field] += 1
        with pytest.raises(ValueError):
            verify.audit(data, panel)
        data[table][0][field] -= 1


def test_private_logs_aggregate_and_reject_missing_switch():
    from experiments.depth_mix import tables, tracking
    names, lookup = toy_panel()
    data = tables.compute(names, lookup, draws=32)
    log = tracking.series(data["stages"], data["summary"], data["cells"])
    assert set(log) == {f"step-{k*1600}" for k in range(2, 11)}
    assert log["step-3200"]["new/NNNN"] == pytest.approx(79.6875)
    assert log["step-16000"]["A/NNNN"] == pytest.approx(61.111111111)
    assert log["step-16000"]["panel/answers"] == 440320
    assert all("prompt" not in key and isinstance(value, (int, float))
               for d in log.values() for key, value in d.items())
    for bad in (data["stages"][1:], data["stages"] + data["stages"][:1]):
        with pytest.raises(ValueError):
            tracking.series(bad, data["summary"], data["cells"])


def test_uniform_upper_envelope_skips_interior_points_and_marks_out_of_support():
    from experiments.depth_mix import frontier
    panel = {"OOOO": (0, 40), "U25": (2, 35), "U50": (3, 20), "U75": (8, 16), "NNNN": (10, 0)}
    m = frontier.match(panel, 5., 25.)
    assert m["left"] == "U25" and m["right"] == "U75"
    assert m["right_probability"] == pytest.approx(.5)
    assert m["height"] == pytest.approx(25.5)
    assert m["excess"] == pytest.approx(-.5)
    assert m["dominated_by"] == ""
    assert "U75" in frontier.match(panel, 8, 15)["dominated_by"]
    assert frontier.match(panel, 2, 35)["excess"] == 0
    assert frontier.match(panel, 11, -5)["excess"] is None
    assert frontier.match({"A": (0., 5.), "B": (0., 7.)}, 0., 3.)["height"] == 7.


def test_an_unconstrained_frontier_does_not_relabel_the_observation():
    from experiments.depth_mix import frontier, tables
    names, panel = toy_panel()
    data = tables.compute(names, panel, draws=32)
    rows = frontier.analyze(data["summary"])
    assert len(rows) == 14
    assert all(r["excess"] == pytest.approx(0) for r in rows)
    assert {r["label"] for r in rows} == set(p.BINARY[1:-1])


def test_low_rank_spectrum_matches_dense_reference_and_projection_error():
    from experiments.depth_mix import spectrum
    rng = np.random.default_rng(22)
    previous, current = [(rng.normal(size=(4,29)), rng.normal(size=(31,4))) for _ in range(2)]
    for fraction in (.25, .5, .75):
        a, b, values = spectrum.project(previous, current, fraction, 4)
        expected = (1-fraction)*(previous[1]@previous[0])+fraction*(current[1]@current[0])
        u, singular, v = np.linalg.svd(expected, full_matrices=False)
        np.testing.assert_allclose(values, singular[:8], atol=1e-10)
        np.testing.assert_allclose(b@a, (u[:,:4]*singular[:4])@v[:4], atol=1e-10)
        assert ((b@a-expected)**2).sum() == pytest.approx((singular[4:]**2).sum())
    with pytest.raises(ValueError):
        spectrum.project(previous, current, 0.33, 4)
    with pytest.raises(ValueError):
        spectrum.project(previous, current[::-1], .75, 4)


def test_rank_energy_summary_must_weight_by_projection_energy():
    from experiments.depth_mix import spectrum
    both = [dict(total=9, tail=1, numerical_rank=16), dict(total=1, tail=0.25, numerical_rank=16)]
    s = spectrum.summarize(both)
    assert s["minimum_rank"] == s["maximum_rank"] == 16
    assert s["pooled_percent"] == pytest.approx(12.5)
    assert s["max_percent"] == pytest.approx(25)


def test_reject_a_permutation_of_binary_answers_without_score_change():
    c = p.reference()["cells"][0]
    item = dict(c, calls=1, meta_sha256="e"*64)
    item["grades"] = rec.grade_id(item)
    rec.validate_cell(item, c)
    left, right = item["pass"].index(0), item["pass"].index(1)
    item["pass"][left], item["pass"][right] = 1, 0
    with pytest.raises(ValueError, match="item alignment"):
        rec.validate_cell(item, c)


def test_previous_error_bridge_requires_same_endpoint_answers():
    from experiments.depth_mix import bridge
    points = bridge.positions()
    _, lookup = toy_panel()
    proof = dict(panel=digest(points), states={s: ["through" if s == p.OLD else "at"]*465 for s in p.POLICIES})
    proof["states"]["NNNN"][4] = "through"
    with pytest.raises(ValueError, match="endpoint"):
        bridge.summarize(proof, lookup)
    proof["states"]["NNNN"][4] = "at"
    i, q, *_ = points[0]
    lookup[i+1, p.OLD]["cells"][i-1]["pass"][q] = 0
    with pytest.raises(ValueError, match="endpoint"):
        bridge.summarize(proof, lookup)


def test_exact_ties_and_strict_increase():
    from experiments.depth_mix import frontier
    assert frontier.match({"control": (0.1+0.2, 1)}, .3, 1)["dominated_by"] == ""
    assert frontier.match({"control": (0.1+0.2, 1)}, .3, 1)["excess"] == 0
    assert frontier.match({"control": (.3, 1)}, .3, 1-0.000017)["dominated_by"] == "control"


def test_mixed_rank8_fold_and_control_provenance():
    import torch
    from experiments.depth_mix import rank_control as rc
    from experiments.depth_mix import generate as gen
    archive = p.reference()
    db = {(c["k"], c["position"]): c for c in archive["cells"]}
    spec = rc.bundle(db, 8, "e"*64)
    assert spec["label"] == "U75-r8" and spec["alpha"] == [0.75]*4 and spec["anchors"] == [7, 8]
    assert spec["driver"] != gen.driver()
    with pytest.raises(ValueError):
        rc.bundle(db, 1, "a"*64)
    a = np.eye(16)
    b = np.diag(np.arange(1, 17))
    old, current = (a[:8], b[:, :8]), (a[8:], b[:, 8:])
    state, _ = rc.fold_state({"q":old}, {"q":current})
    (small, large), = state["q"]["updates"]
    assert small.dtype == large.dtype == torch.float32
    np.testing.assert_allclose((large @ small).numpy(), np.diag([0.]*8 + [v*.75 for v in range(9,17)]), rtol=2e-7)
    assert rc.state_id(state) == rc.state_id(rc.fold_state({"q":old},{"q":current})[0])
    with pytest.raises(ValueError):
        rc.fold_state({"q":old}, {"v":current})


def test_stage_sensitivity_uses_exact_tie_rules_and_all_nine():
    from experiments.depth_mix import tables
    names, panel = toy_panel()
    results = tables.compute(names, panel, draws=8)
    same, = (r for r in results["summary"] if r["label"] == "NNNO")
    assert same["wins"] == same["not_lower"] == 0
    assert same["dR_vs_previous_model"] == pytest.approx(-7.981788)
    old, = (r for r in results["summary"] if r["label"] == "OOOO")
    assert old["dR_vs_previous_model"] == 0
    assert old["not_lower"] == 1 and old["wins"] == 0
    assert 0 < old["inactive_dR"] < old["dR"]


def test_rank_sensitivity_uses_shared_first_row_and_all_90_measured_cells(tmp_path):
    from experiments.depth_mix import rank_report as r
    names, panel = toy_panel()
    secondary = {k: panel[k, "U75"] for k in range(2, 11)}
    results = r.calculate(panel, secondary, draws=32)
    assert len(results["cells"]) == 90 and len(results["paired"]) == 7
    assert len(results["stages"]) == 9
    paired = next(x for x in results["paired"] if x["against"] == "U75")
    assert paired["A"] == paired["A_hi"] == 0
    assert paired["R"] == paired["R_lo"] == 0
    assert paired["seen_flips"] == paired["all_flips"] == 0
    shared = next(x for x in results["summary"] if x["label"] == "U75-r8")
    assert shared["immediate"] == pytest.approx(55.546875)
    del secondary[4]
    with pytest.raises(ValueError):
        r.calculate(panel, secondary, draws=4)


def test_singular_energies_and_unique_targets():
    from experiments.depth_mix import spectrum
    rows = spectrum.summaries()
    assert len(rows) == 27 and all(r["minimum_rank"] == r["maximum_rank"] == 16 for r in rows)
    assert len({(r["k"],r["label"]) for r in rows}) == 27
    actual = [r["pooled_percent"] for r in rows if r["label"] == "U75"]
    assert .004 < min(actual) < .006 and .137 < max(actual) < .139


def test_supplement_logging_keeps_label_set_separate():
    from experiments.depth_mix import tables, tracking, rank_report
    names, panel = toy_panel()
    aux = {k: panel[k,"U75"] for k in range(2,11)}
    s = rank_report.calculate(panel, aux, draws=16)
    data = tables.compute(names, panel, draws=16)
    records = tracking.series(data["stages"], data["summary"], data["cells"])
    tracking.add_rank(records, s["stages"], s["summary"], s["cells"])
    assert all("rank8/new" in values and "A/U75-r8" not in values for values in records.values())
    assert records["step-16000"]["rank8/answers"] == 23040
    assert records["step-16000"]["panel/answers"] == 440320
    with pytest.raises(ValueError):
        tracking.add_rank(records, s["stages"][:-1], s["summary"], s["cells"])


def test_spectrum_report_reconstructs_all_the_energy_fractions():
    from experiments.depth_mix import spectrum
    xs = spectrum.summaries()
    for q in xs:
        assert q["pooled_percent"] == pytest.approx(q["tail"]/q["total"]*100)
        assert q["min_gap"] > 0
    assert min(q["min_gap"] for q in xs if q["label"] == "U75") == pytest.approx(.0247, abs=.001)


def test_adding_more_old_calls_can_reverse_progress():
    from experiments.depth_mix import switches
    # First old failure and first newly learned item have one reversal each.
    old = np.zeros((16, 2), dtype=np.int8)
    old[15] = 1
    old[1,0] = 1
    new = 1 - old
    lhs = switches.diagnose(old, "old")
    rhs = switches.diagnose(new, "new")
    for v in (lhs, rhs):
        assert v["n"] == 2 and v["nonmonotone"] == 1 and v["reversals"] == 3
        assert v["one"] == 1 and v["four"] == 1
        assert v["d1"] == 1 and v["d4"] == 0
    with pytest.raises(ValueError):
        switches.diagnose(new, "old")


def test_all_binary_switches_use_real_outputs_and_anchored_subset():
    from experiments.depth_mix import switches
    _, table = toy_panel()
    result = switches.metrics(a.values(table))
    assert len(result) == 14
    pooled = {(r["subset"], r["i"]): r for r in result}
    assert pooled["old",0]["n"] == pooled["old",0]["four"] == 1151
    assert pooled["new",0]["n"] == pooled["new",0]["four"] == 1237
    assert pooled["previous",0]["n"] == 509 and pooled["earlier",0]["n"] == 642
    assert all(r["nonmonotone"] == 0 for r in result)


def test_format_and_cap_are_separate_flags_on_the_failed_side():
    from experiments.depth_mix import tables
    import numpy as np
    result = tables.failed(np.array([1,1,1,1,0]),np.array([0,0,1,1,1]),np.array([0,1,0,1,0]))
    assert result == dict(n=4, invalid=2, cap=2, invalid_cap=1, valid_not_capped=1)
    names, panel = toy_panel()
    rows = tables.format_checks(panel, a.values(panel))
    assert len(rows) == 19 * 2
    topics = {(row["label"],row["scope"]):row for row in rows}
    assert topics["OOOO","new"]["n"] == 1237
    assert topics["OOOO","old"]["n"] == 1151
    assert topics["NNNN","new"]["n"] == topics["NNNN","old"]["n"] == 0
    assert all(r["n"] == r["invalid"]+r["cap"]-r["invalid_cap"]+r["valid_not_capped"] for r in rows)


def test_final_answers_close_by_task_and_question():
    from experiments.depth_mix import tables
    names, lookup = toy_panel()
    y = a.values(lookup)
    rows = tables.final_answers(names, y[:, -1], y[0,range(9),range(9)])
    old, = [r for r in rows if r["label"] == "OOOO"]
    assert old["total"] == 495 and old["old_won"] == 123 and old["old_lost"] == 113
    assert old["old_net"] == 10 and old["new_net"] == -240
    assert old["exit_won"] == 103 and old["exit_lost"] == 85
    assert sum(old[name] for name in names) == old["total"]
    assert rows[0]["total"] == 725
    with pytest.raises(ValueError):
        tables.final_answers(names[:-1], y[:,-1], y[0,range(9),range(9)])


def test_each_depth_figure_contains_eight_contexts_and_the_actual_single_switch():
    from experiments.depth_mix import figures, tables
    names, panel = toy_panel()
    data = tables.compute(names, panel, draws=32)
    for metric in ("A","R"):
        effects = figures.depth_deltas(data, metric)
        assert effects.shape == (4, 8)
        assert np.all(effects[:,0] == 0)
        assert np.all(effects[:,7] != 0)
        assert np.all(effects[:,1:7] == 0)
        np.testing.assert_allclose(effects.mean(axis=1), [r[metric] for r in data["depths"]])
    data["depths"][2]["A"] += 1
    with pytest.raises(ValueError):
        figures.depth_deltas(data, "A")


def test_boundary_counts_distinguish_strict_and_tied_and_skip_endpoints():
    from experiments.depth_mix import report, tables
    names, panel = toy_panel()
    stages = tables.compute(names, panel, draws=4)["stages"]
    rows = report.boundary_counts(stages)
    assert len(rows) == 9
    assert [(r["hard"], r["hard_tied"], r["uniform"], r["uniform_tied"]) for r in rows] == [(0,0,0,0)] * 9
    for r in stages:
        if r["k"] == 6:
            if r["label"] in {"NNNO", "U25"}:
                r.update(dA=2, dR=3)
            elif r["label"] in {"ONNN", "NONN", "U75"}:
                r.update(dA=0, dR=1)
            elif r["label"] in {"NNON", "U50"}:
                r.update(dA=1, dR=0)
    r = report.boundary_counts(stages)[4]
    assert r["k"] == 6 and r["task"] == names[5]
    assert (r["hard"], r["hard_tied"], r["uniform"], r["uniform_tied"]) == (1,2,1,1)
    with pytest.raises(ValueError):
        report.boundary_counts(stages[:-1]+stages[:1])


def test_terminal_support_counts_union_not_sum_and_never_includes_anchors():
    from experiments.depth_mix import tables
    x = np.zeros((len(p.POLICIES),10,256), dtype=int)
    exits = np.zeros((9,256), dtype=int)
    exits[0,:6] = 1
    x[p.POLICIES.index("OOOO"),0,:2] = 1
    x[p.POLICIES.index("NNNN"),0,5] = 1
    x[p.POLICIES.index("ONNN"),0,[0,2,5,7]] = 1
    x[p.POLICIES.index("NNNO"),0,[0,2]] = 1
    x[p.POLICIES.index("U50"),0,[2,3]] = 1
    # Neither correct at exit and still correct now, nor a tenth-task question, is a prior loss.
    x[:,9,:] = 1
    rows = tables.terminal_support(p.reference()["tasks"], x, exits)
    assert len(rows) == 20
    for i in (0,1):
        r, = [r for r in rows if r["i"]==i and r["previous"] == 1]
        assert (r["losses"],r["hard"],r["uniform"],r["either"],r["neither"]) == (2,1,0,1,1)
        r, = [r for r in rows if r["i"]==i and r["previous"] == 0]
        assert (r["losses"],r["hard"],r["uniform"],r["either"],r["neither"]) == (3,1,2,2,1)
    with pytest.raises(ValueError):
        tables.terminal_support(p.reference()["tasks"], x[:-1], exits)


def test_static_boundary_audit_rejects_a_feasible_but_inferior_chord():
    from experiments.depth_mix import verify
    xy = {"OOOO": (0,4), "U25": (1,5), "U50": (2,4), "U75": (3,2), "NNNN": (4,0), "ONNN":(1.5,4)}
    base = {key:dict(A=x,R=y) for key,(x,y) in xy.items()}
    row = dict(label="ONNN", A=1.5, R=4, left="U25", right="U50",
               right_probability=.5, height=4.5, excess=-.5, dominated_by="U50")
    verify.check_boundary(row, base)
    with pytest.raises(ValueError):
        verify.check_boundary(dict(row, left="OOOO",right="NNNN",right_probability=.375,height=2.5,excess=1.5), base)
    with pytest.raises(ValueError):
        verify.check_boundary(dict(row, dominated_by=""), base)


def test_terminal_figure_checks_nonexclusive_support_and_task_totals():
    from experiments.depth_mix import figures,tables
    names,table = toy_panel()
    y = a.values(table)
    rows = tables.terminal_support(names, y[:, -1], y[0,range(9),range(9)])
    pairs = figures.coverage_arrays(rows)
    assert pairs.shape == (2,10,3)
    np.testing.assert_array_equal(pairs[:,0,:], [[103,0,103],[639,0,639]])
    # Keep each row arithmetically consistent but make one row disagree with its aggregate.
    rows[1].update(losses=rows[1]["losses"]+1, neither=rows[1]["neither"]+1)
    with pytest.raises(ValueError):
        figures.coverage_arrays(rows)
