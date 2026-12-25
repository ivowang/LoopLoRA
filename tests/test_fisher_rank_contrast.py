"""Independent checks of the Fisher rank diagnostic on rectangular products."""
from importlib import import_module
import pytest
import torch

rc = import_module("experiments.trace-native-ce-seed11.rank_contrast")


def test_low_rank_qr_is_exact_for_the_weight_and_projected_maps():
    rng = torch.Generator().manual_seed(289)
    a, b = torch.randn(12, 21, generator=rng), torch.randn(18, 12, generator=rng)
    c = torch.randn(3, 21, 4, generator=rng, dtype=torch.float64)
    record = rc.spectrum(a, b, c)
    w = b.double() @ a.double()
    u, s, v = torch.linalg.svd(w, full_matrices=False)
    top = (u[:, :8] * s[:8]) @ v[:8]
    for name, w0, w8 in (("weight", w, top), ("current", w @ c[-1], top @ c[-1]),
                         ("previous", w @ c[:-1], top @ c[:-1])):
        assert record[f"{name}_energy"] == pytest.approx(float(w0.square().sum()), rel=1.e-11)
        assert record[f"{name}_top8_pct"] == pytest.approx(float(100*w8.square().sum()/w0.square().sum()), rel=1.e-11)
    assert record["r95"] == (int((s.square().cumsum(0) < .95*s.square().sum()).sum())+1)
    assert record["stable_rank"] == pytest.approx(float(s.square().sum()/s[0].square()))


def test_zero_sensitivity_is_undefined_and_first_stage_has_no_old_sketch():
    a = torch.eye(8)
    c = torch.zeros(1, 8, 4)
    rec = rc.spectrum(a, a, c)
    assert rec["weight_top8_pct"] == 100
    assert rec["r95"] == 8
    assert rec["current_energy"] == 0 and rec["current_top8_pct"] is None
    assert rec["previous_energy"] is None and rec["previous_top8_pct"] is None
    with pytest.raises(ValueError):
        rc.spectrum(a, 0*a, c)
    with pytest.raises(ValueError):
        rc.spectrum(a, a, torch.zeros(1, 7, 3))


def test_rank_pair_requires_identical_data_exposure_and_configuration():
    def run(rank):
        return dict(config=dict(rank=rank, run_dir="path", seed=11),
                    training={"1": dict(task="T", updates=3, train_examples=16, example_exposures=48,
                                        tokens=63, padded_tokens=240, target_tokens_by_epoch=[21]*3,
                                        calibration=dict(rank=24, readout_passes={"2":6},
                                                         tokens=10, tokens_by_depth={"2":60}),
                                        trainable_parameters=128*rank)})
    small, large = run(8), run(32)
    rc.check_pair(small, large)
    large["training"]["1"]["tokens"] += 1
    with pytest.raises(ValueError):
        rc.check_pair(small, large)
    large = run(32)
    large["training"]["1"]["calibration"]["tokens"] = 13
    with pytest.raises(ValueError):
        rc.check_pair(small, large)
    large = run(32)
    large["config"]["seed"] = 35
    with pytest.raises(ValueError):
        rc.check_pair(small, large)
