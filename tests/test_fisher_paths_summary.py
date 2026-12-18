"""The ablation contrasts hold readouts, path or prediction target fixed as declared."""

from importlib import import_module

import numpy as np
import pytest
import torch

summary = import_module("experiments.fisher-paths-seed11.summary")
results = summary.results


def test_contrasts_and_factorial_interaction_have_known_signs():
    scores = dict(
        zip(
            ("final-local", "multi-local", "final-fisher", results.MAIN, "prediction-only", "without-fisher"),
            (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
            strict=True,
        )
    )
    effects = {k: scores[a] - scores[b] for k, (a, b) in summary.CONTRASTS.items()}
    assert effects["final-path"] == 3.0 and effects["multi-path"] == 6.0
    assert effects["full-readouts"] == 4.0 and effects["local-readouts"] == 1.0
    assert effects["refinement"] == -8.0 and effects["history"] == -24.0
    assert summary.interaction(effects) == 3.0
    with pytest.raises(ValueError):
        summary.interaction(effects | {"multi-path": 4.0})


def test_question_counts_do_not_change_task_weights_or_mask_alignment():
    order = ["small", "large", "last"]
    tips, profiles = {}, {}
    for w, arm in enumerate(results.LABELS):
        tips[arm] = {}
        for task, arr in (("small", np.ones(2)), ("large", np.array([1.0, 4.0, 4.0]))):
            tips[arm][task] = {
                f"{sub}_{k}": arr * w for sub in summary.analysis.SUBSETS for k in summary.analysis.keys("inkling")
            }
        profiles[arm] = {
            "profile": {
                s: {"terminal": dict.fromkeys(summary.analysis.keys("inkling"), w * 2.0)}
                for s in summary.analysis.SUBSETS
            }
        }
    groups = [np.array([0, 0]), np.array([0, 1, 1])]
    out = summary.paired("inkling", order, tips, groups, profiles)
    assert out["refinement"]["all"]["R"]["delta"] == 2.0
    assert out["history"]["all"]["R"]["delta"] == 10.0
    assert out["refinement"]["all"]["counts"]["total"] == 2
    tips[results.MAIN]["large"]["all_R"][1] = np.nan
    with pytest.raises(ValueError):
        summary.paired("inkling", order, tips, groups, profiles)


def test_same_anchor_diagnostic_cannot_ignore_changed_first_branch():
    base = {"a": torch.tensor([[2.0, 0.0]]), "b": torch.tensor([[2.0]])}
    update = {"a": torch.tensor([[1.0, 1.0]]), "b": torch.tensor([[2.0]])}
    c = torch.tensor([[1.0], [0.0]])
    runs = {
        arm: {"proj": {"branches": [base, update], "history": [] if arm == "without-fisher" else [c, c]}}
        for arm in results.LABELS
    }
    rows = summary.directions("inkling", "trace", ["a", "b"], runs)
    assert len(rows) == 30 and all(r["alignment"] == pytest.approx(1.0) and r["U"] == 8.0 for r in rows)
    runs["multi-local"]["proj"]["branches"][0] = update
    with pytest.raises(ValueError):
        summary.directions("inkling", "trace", ["a", "b"], runs)


def test_trace_and_shape_of_the_actual_penalty_are_separate():
    # Factor signs or orthogonal column rotations do not change a quadratic form.
    x = {"q": torch.tensor([[1.0, 0.0], [0.0, 2.0]]), "v": torch.tensor([[3.0], [0.0], [0.0]])}
    y = {"q": torch.tensor([[0.0, -2.0], [4.0, 0.0]]), "v": torch.tensor([[-6.0], [0.0], [0.0]])}
    left, right = summary.curvature(x), summary.curvature(y)
    assert left["trace"] == 14 and left["norm2"] == 98
    result = summary.shape_comparison(x, y, left, right)
    assert result["trace_ratio"] == pytest.approx(0.25)
    assert result["cosine"] == pytest.approx(1.0)
    y["v"] = torch.tensor([[0.0], [6.0], [0.0]])
    result = summary.shape_comparison(x, y, left, right)
    assert result["cosine"] == pytest.approx(17 / 98)
    assert result["mean_cosine"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        summary.shape_comparison(x, {"q": y["q"]}, left, right)
    with pytest.raises(ValueError):
        summary.curvature({"q": torch.zeros((3, 2))})


def test_first_output_parity_checks_arrays_and_digests(tmp_path):
    from looplora.run import dataset_hash, write_json

    dirs = []
    for i, text in enumerate(("x", "y")):
        directory = tmp_path / str(i)
        path = directory / "predictions/stage-1-depth-4/A.json"
        path.parent.mkdir(parents=True)
        write_json(path, [{"id": "1", "prediction": text, "finish_reason": "length"}])
        cfg = summary.runner.recipe(directory, "ouro", "trace", "multi-local")
        cfg = summary.runner.replace(cfg, run_dir=str(directory))
        dirs.append(
            {
                "config": summary.runner.configuration_recipe(cfg),
                "matrix": {"1": {"A": {"predictions_sha256": dataset_hash(path), "score": float(i)}}},
            }
        )
    assert summary.first_predictions(["A"], *dirs)["A"] == {
        "count": 1,
        "text": 1,
        "finish_reason": 0,
        "main": 0.0,
        "trial": 1.0,
        "delta": 1.0,
    }
    write_json(path, [])
    with pytest.raises(ValueError):
        summary.first_predictions(["A"], *dirs)
