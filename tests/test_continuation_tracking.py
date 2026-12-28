import math

import pytest


def sample():
    size={"dev":256,"train":1600}
    coverage, anchors, summaries, metrics, cost=[],[],[],[],[]
    for s,n in size.items():
        for i in range(1,10):
            key=dict(arm="lora-adam",split=s,i=str(i))
            coverage.append(dict(**key,when="final",learned="110",lost="41",covered="28",
                                 at_repair="22",return_c="20",at_pick="12",pick_return_c="10",
                                 extra="private"))
            anchors.append(dict(**key,questions=str(n),chosen=str(i),repairs=str(i+1)))
            summaries.append(dict(**key,scope="history",k=str(i+1),n=str(sum(range(i+1))),
                                  actual_tail="1.2",approx_tail="2.1",upper="3.5",hashed="3.2",
                                  lowrank="1.2",extra="private"))
            cost.append(dict(split=s,i=i,selected=i,elapsed=i*.8,vjp_seconds=i*.1,backward=1))
        metrics.append(dict(arm="lora-adam",split=s,level="overall",subset="all",scored_n="20",
                            scored_events="2",dll_on="",dap_on="",ll_base="",ll_on=""))
    return coverage,anchors,summaries,metrics,cost


def test_swanlab_series_has_only_aggregates_with_stage_identity():
    from experiments.loop_continuation.tracking import series
    args=sample()
    rows=series("lora-adam",*args)
    assert list(rows)==[f"step-{i*1600}" for i in range(1,11)]
    assert rows["step-3200"]["train_exit/chosen"]==2
    assert rows["step-16000"]["dev_history/actual_tail"]==1.2
    assert "dev_history/actual_tail" not in rows["step-1600"]
    assert "dev_final/lost" not in rows["step-14400"]
    assert rows["step-16000"]["dev_final/lost"]==369
    assert rows["step-14400"]["train_cost/backward"]==1
    assert rows["step-16000"]["dev_forecast/scored_n"]==20
    assert all(math.isfinite(v) and "extra" not in k for row in rows.values() for k,v in row.items())
    assert "dev_forecast/dll_on" not in rows["step-16000"]


def test_swanlab_rejects_mismatches_before_logging():
    from experiments.loop_continuation.tracking import series
    for j in range(5):
        args=sample()
        args[j].pop()
        with pytest.raises(ValueError):
            series("lora-adam",*args)
    args=sample()
    args[-1][0]["selected"]=33
    with pytest.raises(ValueError):
        series("lora-adam",*args)
    args=sample()
    args[3][0]["dll_on"]="nan"
    with pytest.raises(ValueError):
        series("lora-adam",*args)


def test_swanlab_requires_forecast_denominators_and_source_hashes(tmp_path):
    from hashlib import sha256
    from experiments.loop_continuation.tracking import check_files,series
    args=sample()
    args[3][0]["scored_n"]=""
    with pytest.raises(ValueError):
        series("lora-adam",*args)
    path=tmp_path/"risk.csv"
    path.write_bytes(b"truth")
    hashes={"risk.csv":sha256(b"truth").hexdigest()}
    check_files(tmp_path,hashes,["risk.csv"])
    with pytest.raises(ValueError):
        check_files(tmp_path,hashes,["metrics.csv"])
    path.write_bytes(b"altered")
    with pytest.raises(ValueError):
        check_files(tmp_path,hashes,["risk.csv"])
