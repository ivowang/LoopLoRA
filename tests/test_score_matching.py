from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

P = "experiments.loop-interventions-seed11."


def test_generation_grid_reuses_forced_weights_at_all_doses_and_rechecks_endpoints():
    score = import_module(P + "score_grid")
    for model in ("ouro", "inkling"):
        spec = score.inventory(model)
        primary = score.ev.conditions(model, "primary")
        assert len(spec) == 125
        assert list(spec)[0] == "zero" and list(spec)[-1] == "raw"
        assert {k: v for k, v in spec.items() if "@" in k} == score.ev.conditions(model, "gain")
        assert set(spec) & set(primary) == {"zero", "raw"}
        for k, v in spec.items():
            label = k.split("@")[0]
            assert v[:3] == primary[label][:3] and v[4] == primary[label][4]
            assert v[3] == (int(k.split("@")[1]) if "@" in k else primary[k][3])


def test_packet_check_rejects_altered_labels_and_row_count():
    packet = import_module(P + "score_packet")
    data = dict(old=2, new=3)
    observed = {f"1/{tag}/{role}": np.ones(n) for tag in packet.keys() for role, n in data.items()}
    packet.validate(observed, [data])
    assert len(observed) == 246
    name = next(iter(observed))
    with pytest.raises(ValueError):
        packet.validate(observed | {name: np.array([1.0, 2.0])}, [data])
    with pytest.raises(ValueError):
        packet.validate(observed | {name: np.ones(3)}, [data])
    with pytest.raises(ValueError):
        packet.validate(observed | {"2/unknown/old": np.ones(2)}, [data])


def test_first_upward_mixture_and_sign_reversals():
    m = import_module(P + "score_match")
    mix = m.fit([0.0, 8.0, 3.0, 7.0, 8.0], 10.0, 0.5)
    assert mix["a"] == 0 and mix["weight"] == pytest.approx(0.625)
    assert mix["crossings"] == 2 and mix["reversals"] == 1
    assert mix["alpha"] == pytest.approx(0.15625)
    assert m.fit([0.0, 5.0, 5.0, 6.0, 7.0], 10.0, 0.5)["crossings"] == 1
    assert m.fit([0.0, 3.0, 3.0, 3.0, 3.0], 10.0, 0.8)["reason"] == "unreached"
    assert m.fit([0.0, 8.0, 3.0, 7.0, 8.0], -10.0, 0.5)["reason"] == "nonpositive"
    assert m.fit([0.0, 0.0, 0.0, 0.0, 0.0], 1.0e-14, 0.8)["reason"] == "nonpositive"
    z = np.array([[2.0, 6.0, 30.0, 40.0, 90.0], [1.0, 3.0, 5.0, 7.0, 9.0]])
    assert np.allclose(m.observe(z, mix), [4.5, 2.25])
    with pytest.raises(ValueError):
        m.observe(z, mix | dict(weight=1.2))


def test_four_fold_uses_held_out_scores_even_when_gain_turns_negative():
    m = import_module(P + "score_match")
    raw = np.full(8, 10.0)
    raw[::4] = -5.0
    gains = np.tile([0.0, 5.0, 10.0, 10.0, 10.0], (8, 1))
    gains[::4, 1:] = -10.0
    old = np.tile([0.0, 2.0, 4.0, 6.0, 8.0], (9, 1))
    path = {"new": gains, "old": old, "L": old * 0.1, "loss": old * 0}
    z = m.evaluate(path, raw, 0.5, fold=0)
    assert z["fit"]["alpha"] == 0.25
    assert z["old"].tolist() == [2.0] * 3
    assert z["new"].tolist() == [-10.0] * 2
    assert z["gap"].tolist() == [-7.5] * 2
    assert z["fit"]["raw"] == 10.0
    assert z["fit"]["target"] == 5.0


def test_controls_average_across_complete_models_before_matching():
    m = import_module(P + "score_match")
    c = SimpleNamespace(
        before={"zero": np.full(2, 0.5)}, after={"zero": np.zeros(3)}, kl={"zero": np.zeros(2)}
    )
    for j in range(1, 5):
        for dose in ("@25", "@50", "@75", ""):
            tag = f"joint.r{j}" + dose
            c.before[tag] = np.array([j % 2, j % 2], float)
            c.after[tag] = np.full(3, 0.25 * j)
            c.kl[tag] = np.full(2, 0.1 * j)
    u = m.curve(c, "joint.r")
    assert u["new"].shape == (3, 5) and u["old"].shape == (2, 5)
    assert np.allclose(u["new"][:, 1:], 62.5)
    assert np.allclose(u["old"], 0.0)
    assert np.allclose(u["loss"][:, 1:], 25.0)
    assert np.allclose(u["L"][:, 1:], 0.25)


def test_validation_and_fit_use_the_same_deterministic_question_partition():
    m = import_module(P + "score_match")
    groups = [np.flatnonzero(m.partition(41, k)[1]).tolist() for k in range(4)]
    assert sorted(j for fold in groups for j in fold) == list(range(41))
    assert max(map(len, groups)) - min(map(len, groups)) == 1
    for k in range(4):
        fit, test = m.partition(128, k)
        assert np.array_equal(fit, ~test)
        assert np.flatnonzero(test).tolist()[:3] == [k, k + 4, k + 8]
    with pytest.raises(ValueError):
        m.partition(41, 4)


def test_entire_grid_aggregates_and_holds_out_without_extrapolating():
    m = import_module(P + "score_match")
    u = import_module(P + "score_packet")
    data = []
    for i in (1, 2):
        c = SimpleNamespace(
            bench="trace", i=i, k=i + 1, tasks=[str(i), str(i + 1)], kl={}, before={}, after={}, new={}
        )
        names = {key.partition("@")[0] for key in u.keys()}
        for item in ["zero", *names, *u.keys()]:
            endpoint, _, step = item.partition("@")
            alpha = float(step) / 100 if step else float(item != "zero")
            factor = 0.2 if endpoint == "joint" else 1.0
            c.kl[item] = np.full(8, alpha * alpha * factor)
            c.before[item] = np.full(8, 0.8 - 0.2 * alpha * factor)
            c.after[item] = np.full(9, 0.5 + 0.4 * alpha * (1 if i == 1 else -1))
            c.new[item] = np.full(9, 1.0 - 0.5 * alpha)
        data.append(c)
    out = m.collect(data)
    assert len(out["score_points"]) == 2 * 49 * 5
    assert len(out["score_hits"]) == 2 * 2 * (49 + 4 * 17)
    assert len(out["score_matched"]) == 26 * 4 * 2 * 4
    for key in ("score_hits", "score_points", "score_heldout"):
        for row in out[key]:
            assert (row["old_task"], row["new_task"]) == (str(row["i"]), str(row["i"] + 1))
            assert not isinstance(row.get("new"), str)
            if row.get("reason") == "nonpositive":
                assert "old" not in row and "new" not in row
    assert len(out["score_heldout"]) == 26 * 2 * 2
    for row in out["score_matched"]:
        assert row["switches"] == "1" and row["n"] == 1
        if row["left"] == "joint" and row["right"] == "raw" and row["goal"] == 0.5:
            assert row["mean"] == pytest.approx(dict(L=-0.2, old=8.0, loss=-8.0, new=0.0)[row["metric"]])
    for row in out["score_crossfit"]:
        assert row["n"] == row["complete"] == 1 and row["folds"] == 4
        assert row["gap_between"] == pytest.approx(0.0)


def test_fold_aggregation_excludes_only_unsupported_training_folds_and_weights_questions():
    m = import_module(P + "score_match")
    c = SimpleNamespace(i=1, k=2, tasks=["old", "new"])
    folds = []
    for f, n in enumerate((3, 2, 2, 2)):

        def data(arm):
            u = np.full(n, float(f * (1 if arm == "a" else -1)))
            return dict(
                fit=dict(reason="unreached" if f == 2 and arm == "b" else "matched"),
                gap=u,
                new=u,
                old=u,
                L=u,
                loss=u,
            )

        folds.append({a: [data(a)] for a in ("a", "b")})
    switches, summary = m.crossfit([c], folds, "a", "b")
    assert switches[0]["folds"] == 3 and summary["complete"] == 0
    assert summary["new"] == summary["gap_between"] == pytest.approx(16 / 7)
    assert switches[0]["n_L"] == 7
    assert summary["gap_left"] == pytest.approx(8 / 7)


def test_at_nll_uses_likelihood_mixture_and_reports_unmatched_greedy_outcomes():
    m = import_module(P + "score_match")
    c = SimpleNamespace(model="ouro", kl={"zero": np.zeros(8)}, new={"zero": np.ones(7)})
    for a, s in [(1.0, ""), (0.25, "@25"), (0.50, "@50"), (0.75, "@75")]:
        for label, f in (("raw", 1.0), ("joint", 0.5)):
            c.new[label + s] = np.full(7, 1.0 - a * f)
            c.kl[label + s] = np.full(8, a * a * f)
    path = dict(
        new=np.tile([0.0, 4.0, 8.0, 12.0, 16.0], (7, 1)),
        L=np.tile([0.0, 0.03125, 0.125, 0.28125, 0.5], (8, 1)),
    )
    result = m.at_nll(c, path, "joint", 0.5)
    assert result["fit"]["reason"] == "matched"
    assert np.all(result["new"] == 16) and np.all(result["L"] == 0.5)
    assert m.at_nll(c, path, "joint", 0.8)["fit"]["reason"] == "unreached"


def test_logged_grid_contains_only_aggregate_dose_scores():
    tr = import_module(P + "tracking")
    rows = [
        dict(i="2", label=name, alpha=str(a), old=str(-a), new=str(2 * a), task="private")
        for name in (*tr.design.HEAD, "joint.r")
        for a in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    out = tr.grid_values(2, rows)
    assert len(out) == 54 and out["score_25_old/joint"] == -0.25 and out["score_75_new/raw"] == 1.5
    assert "private" not in str(out)
    with pytest.raises(ValueError):
        tr.grid_values(2, rows[2:])
    with pytest.raises(ValueError):
        tr.grid_values(2, rows + [rows[1]])


def test_score_match_roundoff_never_counts_a_directional_difference_at_the_fit_constraint():
    m = import_module(P + "score_match")
    assert m.fit([0.0, 0.0, 0.0, 0.0, 1.5e-10], 1.5e-10, 0.5)["reason"] == "matched"
    c = SimpleNamespace(i=1, bench="trace", tasks=["old", "new"])
    obs = dict(fit=dict(reason="matched"), L=np.zeros(8), old=np.zeros(8), loss=np.zeros(8))
    models = dict(left=[obs | dict(new=np.array([-1.0, 1.0 - 2e-14]))], right=[obs | dict(new=np.zeros(2))])
    result = m.compare([c], models, "left", "right", [0])
    z = next(x for x in result if x["metric"] == "new")
    assert z["negative"] == 0 and z["mean"] == 0 and z["lo"] < 0 < z["hi"]
    miss = m.compare([c], models, "left", "right", [0], greedy=False)
    assert next(x for x in miss if x["metric"] == "new")["mean"] < 0
