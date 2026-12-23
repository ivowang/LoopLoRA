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
