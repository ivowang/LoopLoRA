from importlib import import_module
import numpy as np
import pytest

PACKAGE = "experiments.loop-interventions-seed11"


def test_crossing_is_first_upward_hit_without_extrapolation():
    m = import_module(PACKAGE + ".statistics")
    levels = [0, .25, .5, .75, 1.]
    gains = [[0., .6, .25, .5, .65], [0., .1, .2, .2, .3], [0., -.2, .1, .5, 1.]]
    scores = np.tile(np.square(levels), (3, 1))
    result = m.first_hit(gains, scores, .5)
    assert result["alpha"][0] == pytest.approx(.25 * .5 / .6)
    assert result["kl"][0] == pytest.approx(.0625 * .5 / .6)
    assert result["alpha"][2] == .75
    assert np.isnan(result["alpha"][1])
    assert result["reversals"].tolist() == [1, 0, 1]
    assert np.isnan(m.first_hit(gains, scores, [-.3, 0., 4.])["kl"]).all()
    with pytest.raises(ValueError):
        m.first_hit([0, 1], [0, .2], .5)


def test_equal_weight_pairing_resamples_each_task_once():
    m = import_module(PACKAGE + ".statistics")
    values = [("a", np.array([0., 2., 4.])), ("b", np.ones(29)*8)]
    point = m.macro(values)
    assert point[0] == 5. and len(point) == m.REPEATS + 1
    assert m.describe(point)["lo"] < point[0] < m.describe(point)["hi"]
    first = m.macro([values[0]])
    np.testing.assert_allclose(m.macro([values[0], values[0]]), first, rtol=0, atol=0)
    assert np.allclose(m.macro([(k, x+2) for k, x in values]) - point, 2.)
    assert np.allclose(m.macro([("a", -values[0][1])]) + first, 0.)
    dropped = m.delete_one([2,8,5])
    assert dropped["min"] == pytest.approx(3.5)
    assert dropped["max"] == pytest.approx(6.5)
    assert dropped["avg"] == pytest.approx(5.)
    assert dropped["negative"] == 0
    assert m.delete_one([-3])["min"] is None


def test_binary_switch_counts_and_continuous_losses_are_separate():
    m = import_module(PACKAGE + ".statistics")
    info = m.switch([0, 0, 1, 1, 1], [0, 1, 0, 0, 1], True)
    assert info["down"] == pytest.approx(.4)
    assert info["up"] == pytest.approx(.2)
    assert info["wrong"] == 2 and info["right"] == 1
    score = m.switch([.6, .4, .75], [.4, .2, .9], False)
    assert score["down"] == pytest.approx(.4/3)
    assert score["up"] == pytest.approx(.15/3)
    assert score["wrong"] is None and score["right"] is None
    with pytest.raises(ValueError):
        m.switch([.31], [.47], True)


def test_pooled_rho_and_stepwise_finite_differences_do_not_mix():
    m = import_module(PACKAGE + ".statistics")
    k = np.stack([np.ones((3, 3)), np.eye(3)*100])
    result = m.components(k)
    assert result["S"] == pytest.approx(151.5)
    assert result["X"] == 3.
    assert result["rho"] == pytest.approx(309/303)
    assert m.components(np.zeros_like(k))["rho"] is None
    r = m.finite(2.8, [.5, .3, .2], [.4, .8, 2.8, .9]*2)
    assert r["excess"] == pytest.approx(1.8)
    assert r["signed"] == pytest.approx(1.225)
    assert r["excess_signs"] == pytest.approx(1.575)


def test_full_inventory_no_accidental_rescoring_of_last_pair():
    audit = import_module(PACKAGE+".audit")
    total = 0
    for model in ("ouro", "inkling"):
        for n in (8,10):
            for i in range(1, n):
                nonredundant = set()
                for k, arm in audit.cells(i, n):
                    names = audit.inventory(model, i, k, arm)
                    current = {(i, k, arm, x) for x in names}
                    assert current and not current & nonredundant
                    total += len(current)
                    nonredundant.update(current)
                assert len(audit.cells(i,n)) == (6 if i==n-1 else 7)
    assert total == 12312


def test_corrupt_per_prompt_forced_scores_fail_whole_cell():
    audit = import_module(PACKAGE+".audit")
    data = dict(kl=np.array([0.,0.,0.]), nll=np.array([1.,2.,4.]),
                kl_first=np.zeros(3), nll_first=np.array([1.,2.,4.]))
    rec = dict(old_kl=0., new_nll=4., inputs=2, ref="c"*64, ref_new="d"*64)
    audit.validate_forced(rec, data, "zero", 2, 1)
    for corrupt in [dict(kl=np.array([.1,0.,0.])), dict(nll_first=np.array([1.,float("nan"),4.])),
                    dict(kl_first=np.ones(4)), dict(nll=np.array([1.,2.,2.]))]:
        with pytest.raises(ValueError):
            audit.validate_forced(rec, data | corrupt, "zero", 2, 1)
    with pytest.raises(ValueError):
        audit.validate_forced(rec, data, "raw.t2", 2, 0)


def test_anchor_digests_and_endpoint_conservation():
    audit = import_module(PACKAGE+".audit")
    store = {}
    audit.bind(store, ("m",1), "a")
    audit.bind(store, ("m",1), "a")
    with pytest.raises(ValueError):
        audit.bind(store, ("m",1), "b")
    assert not audit.difference(np.array([1.,2.,3.]), np.array([1.,2.,3.]))["changed"]
    assert audit.difference(np.array([1.,2.,3.]), np.array([1.,0.,3.]))["max"] == 2.


def test_common_reference_energy_and_orientation_use_actual_matrices():
    geo = import_module(PACKAGE+".geometry")
    import torch
    g = torch.Generator().manual_seed(12)
    a = torch.randn((3, 7), dtype=torch.double, generator=g)
    b = torch.randn((5, 3), dtype=torch.double, generator=g)
    first, second = [torch.linalg.qr(torch.randn((7, 2), dtype=torch.double, generator=g)).Q for _ in range(2)]
    values = torch.tensor([.6, .2], dtype=torch.double)
    result = geo.exposure(a, b, first, values)
    e = b @ a
    direct = float((e @ first @ values.sqrt().diag()).square().sum())
    assert result["energy"] == pytest.approx(float(e.square().sum()))
    assert result["inside"] == pytest.approx(float((e @ first).square().sum()))
    assert result["exposure"] == pytest.approx(direct)
    assert result["isotropic"] == pytest.approx(float(e.square().sum()*.8/7))
    assert geo.overlap(first, -first) == pytest.approx(1.)
    assert geo.overlap(first, second) == pytest.approx(float(torch.trace(first @ first.T @ second @ second.T)/2))


def test_compressed_public_facts_preserve_task_membership_and_ignore_row_order(tmp_path):
    facts = import_module(PACKAGE+".facts")
    panels = {"alpha": np.array([[.1, .2], [.3, .4]]), "beta": np.array([1., 0., 2.])}
    data = {"id": ["trace", 2], "raw": [[0.2], [0.3]]}
    path = tmp_path / "cell.npz"
    digest = facts.pack(path, data, panels)
    meta, unpacked = facts.unpack(path, digest)
    assert meta == data
    assert list(unpacked) == sorted(panels)
    for label in panels:
        assert np.array_equal(panels[label], unpacked[label])
    with pytest.raises(ValueError):
        facts.unpack(path, "0"*64)
    with pytest.raises(ValueError):
        facts.pack(path, data, dict(arr=np.array([np.nan])))


def test_cut_uses_the_right_projection_scale_and_group():
    facts = import_module(PACKAGE+".facts")
    geo = dict(removed={"joint": .35}, energy=8., fp32={"joint": 8.0000001}, errors=[])
    folded = dict(retained=[.25, 1.], change=[.5, .3])
    res = facts.precision(dict(geometry=geo, folded=folded, spec=["joint", None, False, 100, None]))
    assert res["removed"] == pytest.approx(.35)
    assert res["change"] == pytest.approx(.8)
    assert res["retained"] == pytest.approx(1.25)
    assert res["fp32"] == pytest.approx(1.e-7/8.)
    assert res["gram"] == 0.


def fake_transition():
    from types import SimpleNamespace
    fields = {key: {} for key in ("kl", "old", "new", "before", "after", "first")}
    for label, gain, kl, old, new in (
        ("zero", 0., 0., [1,0], [0,0,0]), ("raw", 1., 1., [0,0], [1,1,0]),
        ("joint", .6, .3, [1,0], [1,0,0]),
        *((f"joint.r{r}", .25*r, .15*r, [r%2, r%2], [0,1,1]) for r in range(1,5))):
        for step in ([100] if label == "zero" else [25,50,75,100]):
            code = label + (f"@{step}" if step != 100 else "")
            fields["kl"][code] = np.array([.5,1.5])*kl*(step/100)**2
            fields["new"][code] = np.full(3, 2. - gain*step/100)
        fields["old"][label] = np.ones(2)+kl*.2
        fields["first"][label] = fields["kl"][label]
        fields["before"][label] = np.array(old)
        fields["after"][label] = np.array(new)
    return SimpleNamespace(i=1, k=2, arm="without-fisher", model="ouro", bench="trace",
                           tasks=["C-STANCE","FOMC"], **fields)


def test_paired_metrics_convert_to_correct_units_and_average_after_scoring():
    a = import_module(PACKAGE+".aggregate")
    cell = fake_transition()
    base = a.metrics(cell, "raw", generated=True)
    actual = a.metrics(cell, "joint", generated=True)
    control = a.metrics(cell, "joint.r", generated=True)
    assert control["L"].mean() == pytest.approx(.375)
    assert actual["G"].mean() == pytest.approx(.6)
    assert base["old_score_change"].mean() == pytest.approx(-50)
    assert actual["new_score_difference"].mean() == pytest.approx(-100/3)
    assert control["old_score_change"].mean() == pytest.approx(0.)
    assert control["loss"].mean() == pytest.approx(25.)
    assert control["recovery"].mean() == pytest.approx(25.)
    assert control["old_nll_change"].mean() == pytest.approx(.075)
    paired = a.contrast([cell], "joint", "joint.r", generated=True)
    assert paired["L"]["mean"] == pytest.approx(-.075)
    assert paired["G"]["mean"] == pytest.approx(-.025)


def test_matching_uses_pooled_rotation_curve_and_unobserved_pairs_stay_missing():
    a = import_module(PACKAGE+".aggregate")
    cell = fake_transition()
    path = a.gain_curve(cell, "joint.r")
    assert path["G"].shape == (3,5)
    assert path["L"].shape == (2,5)
    assert path["G"][:,4].mean() == pytest.approx(.625)
    observed = a.match(cell, "joint", .5)
    assert observed["alpha"] == pytest.approx(.5/.6)
    assert observed["L"].mean() == pytest.approx(.3*((2/3)*(.75**2)+1/3))
    assert a.match(cell, "joint", .8)["L"] is None
    assert a.match(cell, "joint.r", .5)["alpha"] == pytest.approx(.8)


def test_report_treats_endpoint_and_control_questions_as_paired_units():
    report = import_module(PACKAGE+".tables")
    cell = fake_transition()
    rows = list(report.changes(cell, "joint"))
    assert len(rows) == 2
    assert rows[0]["role"] == "old" and rows[0]["reference"] == "zero"
    assert rows[0]["wrong"] == 0 and rows[0]["delta_pp"] == 0.
    assert rows[1]["role"] == "new" and rows[1]["reference"] == "raw"
    assert rows[1]["wrong"] == 1
    assert rows[1]["delta_pp"] == pytest.approx(-100/3)
    assert rows[1]["metric"] == "accuracy"
    cell.tasks[1] = "20Minuten"
    assert list(report.changes(cell, "joint"))[1]["metric"] == "sari"
    assert list(report.changes(cell, "joint"))[1]["wrong"] is None


def test_matched_crossings_identify_partial_overlap_and_zero_support():
    report = import_module(PACKAGE+".tables")
    from copy import deepcopy
    x = fake_transition()
    y = deepcopy(x)
    y.i = 2
    y.new["joint"] = np.ones(3)*1.8
    y.new["joint@75"] = np.full(3, 1.7)
    m, h, v = report.frontier([x, y], labels=("raw", "joint", "joint.r"),
                              comparisons=[("joint", "joint.r")])
    assert len(m) == 2 and len(h) == 12 and len(v) == 30
    assert m[0]["switches"] == "1" and m[0]["n"] == 1
    assert m[0]["mean"] < 0 and m[1]["n"] == 0


def test_postfold_distance_is_measured_relative_to_each_proposal():
    report = import_module(PACKAGE+".tables")
    cell = fake_transition()
    cell.precision = {n:dict(retained=2., change=1.1, fp32=1.e-8, gram=1.e-7,
                              removed=.1) for n in ["joint", *(f"joint.r{r}" for r in range(1,5))]}
    cell.precision["joint.r1"].update(change=1.12, retained=1.8)
    values = list(report.rounding(cell, "joint"))
    assert len(values) == 4
    assert values[0]["retained_error"] == pytest.approx(-.1)
    assert values[0]["change_error"] == pytest.approx(.02/1.1)


def test_stage_logging_uses_whitelisted_scalars_and_no_questions():
    tracker = import_module(PACKAGE+".tracking")
    m = import_module(PACKAGE+".aggregate")
    rows = []
    for label in ["raw", *(f"{s}{r}" for s in m.DIRECTIONS for r in ("", ".r"))]:
        rows.append(dict(i=2, label=label, scheme="adjacent", L=.02, G=.33, old_score_change=-1.1,
                         new_score_difference=2., secret="sample"))
    calls = [dict(i=2, arm=a, label="raw", S=.1, X=-.01, rho=.90, J=.09, together=.04, signed=.05)
             for a in m.ARMS]
    metrics = tracker.point(2, rows, calls)
    assert metrics.step == 3
    assert metrics.values["drift/joint"] == .02
    assert metrics.values["drift/joint.r"] == .02
    assert metrics.values["cross/inflora"] == -.01
    assert all(type(v) in (int, float) for v in metrics.values.values())
    assert "secret" not in str(metrics.values)
    with pytest.raises(ValueError):
        tracker.point(2, rows[:-1], calls)
    with pytest.raises(ValueError):
        tracker.point(2, rows, calls[:-1])


def test_direct_and_signed_finite_interactions_get_distinct_intervals():
    a = import_module(PACKAGE+".aggregate")
    x = fake_transition()
    x.depth = 3
    x.K=dict(raw=np.tile(np.eye(3),(2,1,1)))
    for i in range(1,4):
        x.kl[f"raw.t{i}"] = np.full(2, .5)
    for code in a.sign_patterns(3):
        if code != "raw":
            x.kl[code] = np.zeros(2)
    out = a.cross_summary([x],"raw")
    assert out["excess_positive"] == 0
    assert out["excess_lo"] == -1.
    assert out["excess_hi"] == 0.
    assert out["excess_signs_positive"] == 1
    assert out["excess_signs_lo"] == .4375
    assert out["excess_signs_hi"] == 1.3125


def test_verified_names_reject_additional_pairs_and_truncated_observations(tmp_path):
    audit = import_module(PACKAGE+".audit")
    for suf in (".json", ".npz"):
        (tmp_path / ("raw"+suf)).touch()
    audit.require_inventory(tmp_path, ["raw"])
    (tmp_path / "bad.npz").touch()
    with pytest.raises(ValueError):
        audit.require_inventory(tmp_path, ["raw"])
    with pytest.raises(ValueError):
        audit.require_inventory(tmp_path, ["raw","bad"])


def test_portable_observation_labels_and_lengths_match_full_protocol():
    facts = import_module(PACKAGE+".facts")
    audit = import_module(PACKAGE+".audit")
    for m,depth in [("ouro",4),("inkling",3)]:
        for k,arm in [(2,"without-fisher"),(8,"without-fisher"),(2,"sd-lora")]:
            names = audit.inventory(m,1,k,arm)
            plan = facts.expected(depth,k==2,arm)
            assert set(names) == set(plan["kl"])
            assert {n for n,spec in names.items() if spec[-1] is None} == set(plan["new"])
            group = {metric: {k: np.zeros((3,depth,depth) if metric=="K" else
                    (5 if metric in ("after", "new") else 3,)) for k in keys} for metric,keys in plan.items()}
            facts.verify(group, plan, depth, 3, 5)
            group["kl"]["zero"]=np.zeros(2)
            with pytest.raises(ValueError):
                facts.verify(group, plan, depth, 3, 5)
