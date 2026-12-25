"""Source checks for system measurements read by the CPU-only plots."""
import pytest
from experiments.shared_loop import system_figures as sf


def test_multiple_processes_weighted_by_samples_not_pid_count():
    cells = [dict(gpu=i, n=4, util_pct=50, cpu_pct=100, power_w=200) for i in range(1, 4)]
    cells += [dict(gpu=0, n=1, util_pct=0, cpu_pct=200, power_w=100),
              dict(gpu=0, n=3, util_pct=100, cpu_pct=0, power_w=300)]
    result = sf.sample_stats(cells)
    assert result["gpu"] == pytest.approx(900/16)
    assert result["cpu"] == pytest.approx(1400/16/100)
    assert result["watts"] == pytest.approx(3400/16)
    assert result["switch"] and result["per_card"] == [75, 50, 50, 50]
    with pytest.raises(ValueError):
        sf.sample_stats(cells[1:])


def test_occupancy_plot_rejects_lost_or_overlapping_jobs():
    rows = [dict(gpu=i, start=0, end=50, seconds=50, kind="train") for i in range(4)]
    span = dict(total=400, assigned=200, elapsed=100, assigned_pct=50)
    assert sf.ledger(rows, span) == 50
    with pytest.raises(ValueError):
        sf.ledger(rows[1:], span)
    with pytest.raises(ValueError):
        sf.ledger(rows + [dict(gpu=0, start=49, end=79, seconds=30, kind="audit")],
                  span | dict(assigned=230, assigned_pct=57.5))


def test_queue_figure_joins_each_optimized_run_only_to_its_own_baseline():
    speed, scored = [], []
    for i,(model, bench, arm, mode) in enumerate(sf.workloads()):
        row = dict(model=model, bench=bench, arm=arm, mode=mode)
        speed.append(row | dict(speedup=1 if mode=="original" else 2, requests_per_step=22+i,
                                gpu_pct=40., text_change_pct=0 if mode=="original" else 5., requests=1200,
                                seconds=1200 if mode=="original" else 600))
        if mode != "original":
            scored.append(row | dict(comparison="original", pairs=1200, text_pct=5.,score_pct=2.,score_delta=-.02))
    results = sf.matched(speed[::-1], scored[::-1])
    assert len(results) == 12
    assert results[0]["requests_per_step"] == (22.,23.)
    assert results[1]["requests_per_step"] == (22.,24.)
    assert results[1]["speedup"] == 2.
    for bad in (speed[:-1], speed + speed[:1], speed[:1] + [speed[1] | {"speedup":3.}] + speed[2:]):
        with pytest.raises(ValueError):
            sf.matched(bad,scored)
    with pytest.raises(ValueError):
        sf.matched(speed,scored[:-1])
