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


def test_only_selected_new_aggregates_and_offline_costs_at_last_step():
    from experiments.loop_continuation.tracking import add_controls
    def get():
        return {"step-16000":{},"step-14400":{}}
    t=get()
    sources={"summary/calls":[dict(i=i,when="final",subset="all",n="8",restored_1="3",restored_2="2",
                   restored_4="4",restored_8="3",min1="6",min2="2",min3=0,min4=0,nonmonotone="2",
                   single_delta=".05",phi_delta=".034") for i in ("","1")],
             "summary/within":[dict(split="dev",matched="7",unmatched="2",drank=".01",dll=".05",status="ok")],
             "approximation/precision":[dict(i="",mode=m,n="8",rmse_ratio=".4",true_zero="2",extra="not recorded")
                                        for m in ("bf16","fp32_rounded","fp32")],
             "summary/cost":[dict(train_elapsed="182",train_backward="170",switch_seconds="32",
                     gradient_check_seconds="25",with_switches_seconds="2010",step_seconds="2")]}
    add_controls(t,sources.__getitem__,dict(elapsed=3))
    s=t["step-16000"]
    assert s["dev_switch/restored_1"]==3 and s["dev_within/drank"]==.01
    assert s["step_fp32/true_zero"]==2 and s["offline/precision_seconds"]==3
    assert s["offline/all_seconds"]==2013 and "step_fp32/extra" not in s
    assert not t["step-14400"]
    sources["summary/calls"].pop(0)
    with pytest.raises(ValueError):
        add_controls(get(),sources.__getitem__,dict(elapsed=3))

def test_additive_receipt_only_uses_sealed_aggregate_data(tmp_path):
    import csv
    import hashlib
    import json
    from experiments.loop_continuation import tracking, generate
    import pytest
    out = tmp_path / "report"
    (out / "summary").mkdir(parents=True)
    hashes = {}
    for table in ("addition", "addition-cost"):
        path = out / "summary" / (table + ".csv")
        rows = []
        for arm in generate.ARMS:
            if table == "addition":
                for when in ("first", "final"):
                    for subset in ("all", "both", "both_stable_wrong3"):
                        for i in ("", "2"):
                            rows.append(dict(arm=arm, i=i, when=when, subset=subset, n=5, correct=2,
                                             same=1, other=1, tie=1, fixed_positive=3))
            else:
                rows.append(dict(arm=arm, elapsed=99.5, pairs=6, full=23, last=34))
        with path.open("w") as fp:
            w = csv.DictWriter(fp, rows[0])
            w.writeheader()
            w.writerows(rows)
        hashes[str(path.relative_to(tmp_path))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "verified.json").write_text(json.dumps(dict(sha256=hashes, arms=list(generate.ARMS))))
    config, obs = tracking.additive_series(tmp_path)
    assert config["series"] == tracking.digest(obs)
    assert obs["step-16000"]["lora_adam/final_both_correct"] == 2
    assert obs["step-16000"]["inflora_penalty/elapsed"] == 99.5
    assert len(obs["step-16000"]) == 160
    path.write_text("invalid")
    with pytest.raises(ValueError):
        tracking.additive_series(tmp_path)
