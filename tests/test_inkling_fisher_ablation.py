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
