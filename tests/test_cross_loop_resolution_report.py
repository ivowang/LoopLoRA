from importlib import import_module

import numpy as np
import pytest

m = import_module("experiments.cross-loop-prediction-seed11.resolution_report")


def test_same_question_response_check_counts_text_score_and_stop_separately():
    x = [
        dict(id="a", prediction="ok", finish_reason="stop"),
        dict(id="b", prediction="wrong", finish_reason="length"),
    ]
    y = [x[0] | dict(prediction="yes"), x[1] | dict(finish_reason="stop")]
    a = np.array([1.0, 0.0])
    obs = m.diff(x, y, a, a)
    assert obs == dict(count=2, text_changed=1, stop_changed=1, score_changed=0, max_score_change=0.0)
    with pytest.raises(ValueError):
        m.diff(x, y[::-1], a, a)


def test_route_scope_does_not_drop_a_flagged_switch_or_invent_another():
    assert m.route_scope({("inkling-trace", 6)}) == {
        ("inkling-trace", 1),
        ("inkling-crg", 1),
        ("inkling-trace", 6),
    }
    with pytest.raises(ValueError):
        m.route_scope({("ouro-crg", 3)})


def test_log_grid_summary_has_measured_nll_and_uses_task_means():
    task = np.array([0, 0, 0, 1, 2, 2])
    design = m.es.Design("bench", ["x", "y", "z"], list(range(len(task))), task, draws=2)
    obs = m.grid_row(design, np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.15]), np.array([0, 0, 0, 0, 1, 2]))
    assert obs["old_kl"] == pytest.approx(0.05)
    assert obs["old_responded"] == pytest.approx(0.5)
    assert obs["new_responded"] == pytest.approx(0.5)
    assert obs["new_nll_gain"] == pytest.approx(1.5)


def test_preserved_partial_layout_compares_only_complete_generated_files(tmp_path):
    for arm in ("state", "zero"):
        (tmp_path / f"gen-{arm}.json").write_text("{}")
    (tmp_path / "gen-paired.lock").touch()
    assert m.archived_arms(tmp_path) == ["zero", "state"]
    (tmp_path / "gen-unknown.json").write_text("{}")
    with pytest.raises(ValueError):
        m.archived_arms(tmp_path)


def test_text_difference_includes_whitespace_but_never_prompt_contents():
    x = [dict(id="a", prediction=" 12"), dict(id="b", prediction="12")]
    y = [x[0] | dict(prediction="12"), x[1]]
    mask = m.text_difference(x, y)
    assert mask.dtype == np.bool_ and mask.tolist() == [True, False]
    for z in [y[::-1], y[:1], [y[0], None], [y[0], y[1] | dict(prediction=None)]]:
        with pytest.raises(ValueError):
            m.text_difference(x, z)
