import json

import pytest

from experiments.working_memory import archive


def test_published_identity_and_drift_are_complete():
    from experiments.working_memory.protocol import LABEL
    assert archive.LABELS == LABEL
    for arm, score in zip(("wm", "wm-lora", "wm-inflora"), (16.050, 28.750, 48.325)):
        metrics, address = archive.published("inkling_crg", arm)
        assert metrics["average"] * 100 == pytest.approx(score)
        assert address == f"../experiments/working_memory/report/inkling-crg/{arm}.md"


@pytest.mark.parametrize("change", ["role", "matrix", "scores", "budget", "checkpoint", "identity", "training"])
def test_cached_manuscript_export_rejects_mismatches(change):
    document = json.loads((archive.REPORT / "inkling-crg/wm-inflora.json").read_bytes())
    if change == "role":
        document["arm"] = "wm"
    if change == "matrix":
        del document["matrix"]["4"]
    if change == "scores":
        document["metrics"]["average"] = 1.
    if change == "budget":
        document["stages"]["3"]["training"]["tokens"] += 1
    if change == "checkpoint":
        document["stages"]["2"]["verified_qv"] = 0
    if change == "identity":
        document["matrix"]["1"]["jugs"]["ids_sha256"] = "stale"
    if change == "training":
        document["config"]["native_recipe"]["auxiliary_depth_weight"] = .2
    with pytest.raises(ValueError):
        archive.validate("inkling", "crg", "wm-inflora", document)


def test_checked_in_comparisons_match_all_matrices():
    assert archive.check() == dict(trajectories=12, stages=108, cells=984, predictions=614112,
                                   optimizer_steps=31320, target_tokens=17921316,
                                   eager_predictions=204704, comparisons=8)


@pytest.mark.parametrize("field", ["weights", "checkpoint", "score", "panel", "stats"])
def test_control_must_reference_exact_archived_weights_and_panels(field):
    bench, adapter = "crg", "inflora"
    data, baseline, _ = archive._baseline("ouro", bench, adapter)
    stats = {k: v for k, v in baseline["metrics"].items() if k != "bwt_trace"}
    record = {"order": data["order"], "metrics": stats, "matrix": baseline["matrix"],
              "bindings": {i: {"checkpoint": c["sha256"], "weights": "b"*64, "stage": "a"*64}
                           for i, c in baseline["artifacts"]["checkpoints"].items()}}
    assert archive.control_metrics(bench, adapter, record)["average"] == baseline["metrics"]["average"]
    if field in ("weights", "checkpoint"):
        record["bindings"]["1"][field] = "changed"
    elif field == "stats":
        record["metrics"]["average"] += .01
    else:
        cell = record["matrix"]["4"]["ab"]
        cell["ids_sha256" if field == "panel" else "score"] = "wrong" if field == "panel" else 2.
    with pytest.raises(ValueError):
        archive.control_metrics(bench, adapter, record)
