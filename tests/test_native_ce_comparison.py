from importlib import import_module
from pathlib import Path

import pytest


def test_native_ce_comparison_rejects_superseded_trace_results():
    comparison = import_module("experiments.trace-native-ce-seed11.comparison")
    archive = (Path(__file__).resolve().parents[1]
               / "experiments/trace-crg-shared-fisher-seed11/report/summary.json")

    crg, samples = comparison.audited_benchmark(archive, "crg", 4)

    assert len(crg["methods"]) == 8
    assert sum(count for count, _ in samples.values()) == 4000
    with pytest.raises(ValueError, match="native-final supervision"):
        comparison.audited_benchmark(archive, "trace", 4)
