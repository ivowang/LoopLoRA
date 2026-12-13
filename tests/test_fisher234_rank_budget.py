from dataclasses import replace
from importlib import import_module

import pytest


STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
PROMOTE = import_module("experiments.trace-crg-fisher234-rank8-seed11.promote")


@pytest.mark.parametrize("benchmark", ("trace", "crg"))
def test_rank32_changes_only_the_rank_of_the_three_readout_recipe(tmp_path, benchmark):
    rank8 = STUDY.recipe(tmp_path, benchmark)
    rank32 = STUDY.recipe(tmp_path, benchmark, rank=32)

    assert rank8.rank == 8
    assert rank32 == replace(rank8, rank=32)
    assert rank32.spectral_fisher_depths == (2, 3, 4)


@pytest.mark.parametrize(("benchmark", "stages"), (("trace", 8), ("crg", 10)))
def test_add_rank32_preserves_the_rank8_and_baseline_matrices(tmp_path, benchmark, stages):
    primary = STUDY.read(STUDY.BUNDLE / "report/primary/main-summary.json")["benchmarks"][benchmark]
    source = primary["methods"]["ours"]
    frozen = primary["frozen_reference"]
    rank32 = {
        "order": primary["order"], "matrix": source["matrix"],
        "training": {stage: row | {"trainable_parameters": 4 * row["trainable_parameters"]}
                     for stage, row in source["training"].items()},
        "config": source["config"] | {"rank": 32}, "frozen": frozen["scores"],
        "evaluation": frozen["evaluation"], "evaluator": frozen["evaluator"],
        **source["artifacts"],
    }
    combined = PROMOTE.add_rank32(primary, rank32, tmp_path, benchmark)

    assert all(combined["methods"][key] == row for key, row in primary["methods"].items())
    assert combined["methods"]["ours-rank32"]["config"]["rank"] == 32
    assert combined["methods"]["ours-rank32"]["metrics"] == source["metrics"]
    assert combined["coverage"] == {"matrices": 8, "trained_stages": 8 * stages, "score_cells": 8 * stages**2}
    matrices = PROMOTE.MAIN.render_matrices(benchmark, combined, labels=PROMOTE.PAIRED_LABELS)
    assert matrices.count("\n## ") == 8
    assert "## Ours (rank 32)" in matrices
    with pytest.raises(ValueError, match="beyond rank"):
        PROMOTE.add_rank32(primary, rank32 | {"config": rank32["config"] | {"epochs": 2}}, tmp_path, benchmark)
