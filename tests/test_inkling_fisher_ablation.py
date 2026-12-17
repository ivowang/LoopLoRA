"""Controls keep the native rank-8 stream, using only the two available Fisher readouts."""

from dataclasses import asdict
from importlib import import_module
import math

import pytest

STUDY = "experiments.inkling-fisher-ablation-seed11"


@pytest.mark.parametrize("bench", ("trace", "crg"))
def test_inkling_controls_change_only_the_ablation_and_location(bench, tmp_path):
    m = import_module(STUDY + ".runner")
    base = m.main_recipe(bench)
    assert (base.train_depth, base.auxiliary_depth_weight, base.rank, base.seed) == (3, 0, 8, 11)
    assert tuple(base.shared_fisher_readouts) == (2, 2, 2, 3, 3, 3)
    assert base.strength == .1 and base.shared_fisher_rank == 24 and base.probe_width == 8
    variants = {"without-fisher": (0., tuple(base.shared_fisher_readouts)),
                "final-fisher": (.1, (3,) * 6), "fisher2": (.1, (2,) * 6)}
    assert set(m.ARMS) == set(variants)
    for arm, (weight, depths) in variants.items():
        actual = m.recipe(tmp_path, bench, arm)
        actual.validate()
        assert asdict(actual) == dict(asdict(base), run_dir=str(tmp_path / bench / arm),
                                      strength=weight, shared_fisher_readouts=depths)
        assert actual.eval_backend == "vllm" and tuple(actual.depths) == (3,)
        assert actual.full_task_grid and actual.eval_cap == 0 and actual.train_cap == (1000 if bench == "trace" else 1600)
        assert actual.epochs == (5 if bench == "trace" else 3)
        assert not actual.stage_limit and actual.initial_stage_checkpoint is None
        dev = m.recipe(tmp_path / "preflight", bench, arm, dev=True)
        dev.validate()
        assert dev.eval_split == "dev" and dev.stage_limit == 2 and dev.eval_cap == dev.calibration_cap == 2
        assert dev.epochs == 1 and dev.train_cap == 32 and dev.strength == weight
        assert tuple(dev.shared_fisher_readouts) == depths
    with pytest.raises(ValueError):
        m.recipe(tmp_path, bench, "ours-rank8")


def test_ablation_protects_zero_controls_and_supervision():
    m = import_module(STUDY + ".runner")
    prior = {"task": "FOMC", "tokens": 1000, "updates": 20, "trainable_parameters": 835584,
             "epochs": [{"target_tokens": 1000}], "padded_tokens": 8000, "calibration": {"tokens": 64}}
    step = {k: v for k, v in prior.items() if k != "calibration"}
    step.update(loss=1., mean_weighted_regularizer=0.)
    cfg = m.recipe(m.ROOT, "trace", "without-fisher")
    m.check_step(step, prior, cfg, 2)
    for changes in (dict(calibration=prior["calibration"]), dict(auxiliary_loss=.2),
                    dict(mean_weighted_regularizer=.1), dict(loss=math.nan),
                    dict(tokens=999), dict(padded_tokens=8001), dict(updates=21)):
        with pytest.raises(ValueError):
            m.check_step(step | changes, prior, cfg, 2)
    cfg = m.recipe(m.ROOT, "trace", "fisher2")
    cal = dict(tokens=64, readout_passes={"2": 6}, tokens_by_depth={"2": 384},
               rank=24, trace_sum=1., captured_trace_sum=.99, seconds=1.)
    m.check_step(step | dict(calibration=cal), prior, cfg, 1)
    step.update(calibration=cal, mean_weighted_regularizer=.01)
    m.check_step(step, prior, cfg, 2)
    for changes in (dict(calibration=cal | {"readout_passes": {"3": 6}}),
                    dict(mean_weighted_regularizer=0.), dict(mean_weighted_regularizer=-1.)):
        with pytest.raises(ValueError):
            m.check_step(step | changes, prior, cfg, 2)


def test_schedule_is_single_gpu_with_no_main_or_stage_sharing(tmp_path):
    m = import_module(STUDY + ".runner")
    for dev in (True, False):
        jobs = m.jobs(tmp_path, dev=dev)
        assert len(jobs) == (12 if dev else 6)
        train = [j for j in jobs if j.name.endswith(" training")]
        assert len(train) == len({j.lease for j in train}) == 6
        assert len(set(j.config for j in train)) == 6
        assert all(j.cards == 1 and "ours-rank8" not in str(j.config) for j in jobs)
        for job in train:
            assert job.config.parent.parent.name in ("trace", "crg")
            assert job.config.parent.name in m.ARMS
            assert len([p for p in job.outputs if p.suffix == ".pt"]) == (
                2 if dev else 8 if job.config.parent.parent.name == "trace" else 10)
            if dev:
                check, = [j for j in jobs if j.config == job.config and j is not job]
                assert set(job.outputs) <= set(check.inputs)


@pytest.mark.parametrize("bench, n, rows", (("trace", 8, 7794), ("crg", 10, 4000)))
def test_generation_grid_and_reuse_receipt(bench, n, rows):
    from pathlib import Path
    import json

    m = import_module(STUDY + ".evaluation")
    jobs = m.blocks(bench, "final-fisher")
    stages = []
    for (first, last), job in jobs.items():
        assert 1 <= first < last <= n and last - first < 4
        assert job.cards == 1 and "frozen-storage.json" in {p.name for p in job.inputs}
        assert {f"stage-{s}.pt" for s in range(first, last + 1)} <= {p.name for p in job.inputs}
        stages.extend(range(first, last + 1))
    assert stages == list(range(1, n + 1))
    folder = Path(m.runner.STORAGE.__file__).parent
    orig = json.loads((folder / "report" / f"inkling-{bench}" / "ours-rank8.json").read_text())
    proof = json.loads(m.proof_file(bench).read_text())
    m.check_reuse(proof, proof["evaluator"], proof["evaluation"], orig["order"], orig["samples"])
    assert sum(t["count"] for t in orig["samples"].values()) == rows
    for bad in ({"exact_parity": False}, {"predictions_compared": rows},
                {"evaluation": {}}, {"evaluator": {}}, {"depth": 4}):
        with pytest.raises(ValueError):
            m.check_reuse(proof | bad, proof["evaluator"], proof["evaluation"], orig["order"], orig["samples"])


def test_formal_evaluation_has_no_duplicate_cells_and_only_owned_inputs():
    m = import_module(STUDY + ".evaluation")
    jobs = [job for bench, arm in m.runner.PRIORITY for job in m.blocks(bench, arm).values()]
    assert len(jobs) == len({job.lease for job in jobs}) == len({job.outputs[0] for job in jobs})
    for job in jobs:
        assert all(p.parent == job.config.parent for p in (*job.inputs, *job.outputs))
        assert job.config.parent.name in m.runner.ARMS and "preflight" not in job.config.parts


@pytest.mark.parametrize("bench", ("trace", "crg"))
def test_portable_generation_audit_roundtrips_matched_reference_and_detects_changes(bench):
    from copy import deepcopy

    m = import_module(STUDY + ".results")
    data = m.evaluation.main_result(bench)
    assert m.verify(bench, m.MAIN, data) == data["run"]["metrics"]
    for field in ("matrix", "metrics", "training", "config", "checkpoints", "rescored_predictions"):
        broken = deepcopy(data)
        run = broken["run"]
        if field == "matrix":
            run[field]["1"][data["order"][-1]]["score"] += .001
        elif field == "metrics":
            run[field]["bwt"] += .001
        elif field == "training":
            run[field]["2"]["updates"] -= 1
        elif field == "config":
            run[field]["auxiliary_depth_weight"] = .2
        elif field == "checkpoints":
            run["artifacts"][field]["1"]["sha256"] = "a" * 64
        else:
            run["artifacts"][field].popitem()
        with pytest.raises(ValueError):
            m.verify(bench, m.MAIN, broken)
    with pytest.raises(ValueError):
        m.verify(bench, "fisher2", data)


def test_first_factor_same_does_not_assume_text_or_scores_equal():
    m = import_module(STUDY + ".results")
    a = [{"id": "x", "prediction": "1", "finish_reason": "stop"},
         {"id": "y", "prediction": "2 ", "finish_reason": "stop"}]
    b = [a[0], dict(a[1], prediction="2")]
    assert m.first_differences(a, b) == {"count": 2, "text": 1, "finish_reason": 0}
    with pytest.raises(ValueError):
        m.first_differences(a, b[::-1])
