from types import SimpleNamespace as Obj

import pytest

from experiments.shared_loop import throughput as t


def test_one_complete_counterbalanced_comparison_per_checkpoint():
    for a in t.ARMS:
        for m in ("inkling", "ouro"):
            modes = t.sequence(m, a)
            expected = {"original", "pool"} | ({"task"} if m == "inkling" else set())
            assert set(modes) == expected
            assert modes == modes[::-1]
            assert modes[0] == "original"
            assert all(modes.count(k) == 2 for k in expected)
    assert t.sequence("inkling", t.ARMS[0]) != t.sequence("inkling", t.ARMS[1])


def test_three_schedules_have_identical_token_prompts_and_request_budgets(monkeypatch):
    calls = []
    def generate(ids, limits):
        calls.append(len(ids))
        return list(zip(ids, limits, strict=True))
    monkeypatch.setattr(t, "generate_queued", lambda e, ids, limits: generate(ids, limits))
    native = Obj(_completions=lambda ids, cap: generate(ids, [cap]*len(ids)))
    data = [([[1], [1,2], [1]], 12), ([[2], [2]], 6)]
    expected = [([1],12), ([1,2],12), ([1],12), ([2],6), ([2],6)]
    for key in ("original", "task", "pool"):
        calls.clear()
        assert t.dispatch(native, data, key) == expected
        assert calls == ([5] if key == "pool" else [3,2])
    with pytest.raises(ValueError):
        t.dispatch(native, data, "wrong")


def test_live_scheduler_probe_passes_every_argument_without_mutating_steps():
    outputs = [Obj(num_scheduled_tokens={"a":20, "b":1}, total_num_scheduled_tokens=21),
               Obj(num_scheduled_tokens={}, total_num_scheduled_tokens=0),
               Obj(num_scheduled_tokens={"a":1}, total_num_scheduled_tokens=1)]
    scheduler = Obj(schedule=lambda i, *, offset=0: outputs[i+offset])
    old = scheduler.schedule
    with t.observe(scheduler) as hist:
        assert scheduler.schedule(0) is outputs[0]
        assert scheduler.schedule(1) is outputs[1]
        assert scheduler.schedule(1, offset=1) is outputs[2]
    assert scheduler.schedule is old
    assert hist == {2: 1, 1: 1}
    assert t.occupancy(hist) == {"steps":2, "requests_per_step":1.5, "small_pct":100., "full_pct":0.}
    with pytest.raises(ValueError):
        t.occupancy({129: 1})
    with pytest.raises(ValueError):
        t.occupancy({})


def test_record_exact_ids_and_stop_and_text_separately():
    tok = Obj(decode=lambda ids, **kwargs: "same" if ids[-1] in (1,2) else "different")
    def out(*items):
        return t.fingerprints(tok, [Obj(token_ids=ids,finish_reason=stop) for ids,stop in items], [2,2])
    ref = out(([1],"stop"),([1,2],"length"))
    other = out(([2],"stop"),([1,3],"stop"))
    assert t.differences(ref,other) == {"token_changes":2,"text_changes":1,"stop_changes":1}
    assert not any(t.differences(ref,ref).values())
    with pytest.raises(ValueError):
        t.differences(ref,other[:1])
    with pytest.raises(ValueError):
        out(([1,2,3],"length"),([1],"stop"))
    with pytest.raises(ValueError):
        out(([1],"length"),([2],"stop"))


def test_report_uses_generation_time_and_counts_both_repeats():
    from experiments.shared_loop import throughput_report as rep
    order = t.sequence("ouro","lag-sd-lora")
    saved = []
    for i,(mode,tm) in enumerate(zip(order,[30.,10.,20.,20.],strict=True)):
        length = 1 if mode == "original" else 2
        outputs = [[str(length)*64,"c"*64,"stop",length]]*8
        saved.append(dict(mode=mode,stats=dict(seconds=tm,cpu_seconds=tm,peak_allocated_mib=35000,
                                              samples=50,gpu_pct=31.,power_w=115.,max_sample_gap=.29),
                          scheduled={"1":6,"6":3},single={"1":4},calls={"forwards":9,"tokens":85,"projections":48},
                          outputs=outputs))
    series = rep.measurements({"model":"ouro","bench":"trace","arm":"lag-sd-lora","unique":2,
                               "copies":4,"order":order}, saved, [2]*8)
    assert series[0]["same_mode_text_changes"] == 0
    assert series[1]["token_changes"] == 8 and series[1]["text_changes"] == 0
    total = rep.aggregate(series)
    assert len(total)==2
    assert total[0]["speedup"] == 1.
    assert total[1]["speedup"] == pytest.approx(50/30)
    assert total[1]["tokens_per_second"] == pytest.approx(32/30)
    assert total[1]["requests_per_second"] == pytest.approx(16/30)
    assert total[1]["token_change_pct"] == pytest.approx(100.)
    assert total[1]["single_requests_per_step"] == 1.
    with pytest.raises(ValueError):
        rep.measurements({"model":"ouro","bench":"trace","arm":"lag-sd-lora","unique":2,
                          "copies":4,"order":order}, saved[:-1], [2]*8)
    saved[-1]["single"] = {"6":4}
    with pytest.raises(ValueError):
        rep.measurements({"model":"ouro","bench":"trace","arm":"lag-sd-lora","unique":2,
                          "copies":4,"order":order}, saved, [2]*8)



def test_tracking_only_mirrors_all_four_or_six_aggregate_rates():
    from experiments.shared_loop import throughput_tracking as track
    rows = []
    for arm in t.ARMS:
        for mode in ("original","task","pool"):
            rows.append(dict(arm=arm,mode=mode,**{k:"3.1" for k in track.METRICS}))
    data = track.series("inkling",rows)
    assert len(data) == 3
    assert all(len(values)==2*len(track.METRICS) for values in data.values())
    with pytest.raises(ValueError):
        track.series("ouro",rows)
    with pytest.raises(ValueError):
        track.series("inkling",rows[:-1])
    with pytest.raises(ValueError):
        track.series("inkling",rows+[rows[0]])
    rows[0]["speedup"] = "NaN"
    with pytest.raises(ValueError):
        track.series("inkling",rows)


def test_lease_and_foreign_process_checks(monkeypatch):
    from experiments.shared_loop import throughput_runner as runner
    monkeypatch.setattr(runner.r, "inventory",lambda: {0:"u0",1:"u1",2:"u2"})
    monkeypatch.setattr(runner.subprocess,"check_output",lambda *args,**kwargs:"u1\nu3\n")
    assert runner.idle() == {0:"u0",2:"u2"}
    nv = Obj(nvmlDeviceGetComputeRunningProcesses=lambda _: [Obj(pid=t.os.getpid())])
    t.verify_device(nv,None)
    nv.nvmlDeviceGetComputeRunningProcesses = lambda _: [Obj(pid=t.os.getpid()),Obj(pid=9999999)]
    with pytest.raises(RuntimeError):
        t.verify_device(nv,None)
    nv.nvmlDeviceGetComputeRunningProcesses = lambda _: []
    with pytest.raises(RuntimeError):
        t.verify_device(nv,None)


def test_nonempty_steps_have_one_native_lag_forward_each():
    actual = dict(projections=24,tokens=1024,forwards=7)
    t.verify_steps("inkling","lag-sd-lora",actual,7,64)
    t.verify_steps("ouro","protect-sd-lora",{},7,64)
    for model,arm,calls,steps in (
        ("ouro","lag-sd-lora",actual,7),
        ("inkling","lag-sd-lora",actual,8),
        ("inkling","protect-sd-lora",actual,7),
        ("inkling","lag-sd-lora",{},7),
    ):
        with pytest.raises(ValueError):
            t.verify_steps(model,arm,calls,steps,64)
