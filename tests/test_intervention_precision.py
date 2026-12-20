"""Regression tests for the optional same-question finite-step precision diagnostic."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch

BASE = "experiments.loop-interventions-seed11."


def test_counterfactual_endpoints_use_the_same_rounded_old_anchor():
    p = import_module(BASE + "precision")
    old = {"p": torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16)}
    end = {"p": torch.tensor([[1.0, -0.5]], dtype=torch.bfloat16)}
    factors = {
        "p": (torch.tensor([[0.002, 0.502]], dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    }
    x, y, z = p.endpoints(old, end, factors)
    assert x["p"].dtype == y["p"].dtype == z["p"].dtype == torch.float32
    assert torch.equal(x["p"], old["p"].float()) and torch.equal(y["p"], end["p"].float())
    torch.testing.assert_close(z["p"], torch.tensor([[1.002, -0.498]]), rtol=0.0, atol=1e-7)
    assert old["p"].dtype == torch.bfloat16
    with pytest.raises(ValueError):
        p.endpoints(old, end, {})


def test_reconstructed_fold_is_compared_to_both_sources_by_projection():
    p = import_module(BASE + "precision")
    assert p.distance_check([1.0, 2.0], [1.0, 2.0], [1.0, 2.0]) == 0.0
    assert p.distance_check([1.0, 2.0], [1.0, 2.0], [1.0, 2.002]) == pytest.approx(0.001)
    for different in ([2.0, 1.0], [1.0], [1.0, np.nan]):
        with pytest.raises(ValueError):
            p.distance_check([1.0, 2.0], different, [1.0, 2.0])


def test_every_call_once_and_native_old_question_order():
    p = import_module(BASE + "precision")
    assert p.masks(3) == {"all": (1, 1, 1), "t1": (1, 0, 0), "t2": (0, 1, 0), "t3": (0, 0, 1)}
    a = [["id-A"], ["id-B"], ["id-C"], ["id-D"], ["id-E"]]
    assert p.select(a) == a[: p.COUNT]
    with pytest.raises(ValueError):
        p.select(a[: p.COUNT - 1])


def test_full_vs_subset_leave_no_room_for_population_shift_in_backend_comparison():
    p = import_module(BASE + "precision_report")
    n = 8
    matrix = np.broadcast_to(np.ones((3, 3)), (n, 3, 3)).copy()
    matrix[4:] = np.eye(3)
    data = {}
    for s in import_module(BASE + "aggregate").sign_patterns(3):
        data[s] = np.ones(n)
    data["raw"][:4] = 4.0
    for t in range(3):
        data[f"raw.t{t + 1}"] = np.ones(n)
    cell = SimpleNamespace(depth=3, kl=data, K={"raw": matrix})
    whole = p.deployed(cell)
    subset = p.deployed(cell, 4)
    assert whole["difference"] == pytest.approx(-0.5)
    assert subset["difference"] == pytest.approx(1.0)
    assert whole["local"] == pytest.approx(1.5)
    assert subset["local"] == pytest.approx(3.0)
    assert whole["together_minus_signed"] + whole["signed_minus_single"] == pytest.approx(whole["difference"])
    assert subset["together_minus_signed"] + subset["signed_minus_single"] == pytest.approx(
        subset["difference"]
    )


def test_precision_panel_has_no_missing_single_calls_or_extra_routes():
    r = import_module(BASE + "precision_report")
    a = {k: [0.25] * 4 for k in ("all", "t1", "t2", "t3")}
    p = r.measured(a, 3)
    assert p["together"] == 0.25 and p["single"] == 0.75 and p["difference"] == -0.5
    for z in (a | {"t4": [0.1] * 4}, a | {"t3": [0.2] * 3}, a | {"t2": [np.inf] * 4}, a | {"t1": [-0.3] * 4}):
        with pytest.raises(ValueError):
            r.measured(z, 3)


def test_tensor_free_proof_is_ordered_and_explicit_about_empty_cells():
    r = import_module(BASE + "precision_report")
    assert r.modes(3) == ("full", "subset", "rounded", "delta", "fixed")
    assert r.modes(4) == ("full", "subset", "rounded", "delta")
    with pytest.raises(ValueError):
        r.modes(2)


@pytest.mark.parametrize("depth", (3, 4))
def test_tracker_records_only_complete_aggregate_precision_gaps(depth):
    reporting = import_module(BASE + "precision_report")
    tracker = import_module(BASE + "tracking")
    rows = [
        dict(i=str(i), arm=arm, n=4 if code != "full" else 128, mode=code, difference=0.28, local=0.34)
        for i in (1, 2)
        for arm in reporting.ARMS
        for code in reporting.modes(depth)
    ]
    metrics = tracker.precision_values(2, rows, depth)
    assert len(metrics) == 6 * (len(reporting.modes(depth)) + 1)
    assert metrics["gap_rounded/inflora"] == 0.28 and metrics["local_subset/inflora"] == 0.34
    with pytest.raises(ValueError):
        tracker.precision_values(2, rows[:-1], depth)
    with pytest.raises(ValueError):
        tracker.precision_values(2, rows + [rows[-1]], depth)
    with pytest.raises(ValueError):
        tracker.precision_values(2, rows[:-1] + [rows[-1] | dict(n=8)], depth)
