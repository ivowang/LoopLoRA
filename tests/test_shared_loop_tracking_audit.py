import hashlib
from types import SimpleNamespace

import pytest

from experiments.shared_loop import tracking_audit as audit


def fake_run(rows):
    def metrics(keys, *, all, ignore_timestamp):
        assert all and ignore_timestamp
        return {"list":[{"key":key, "metrics":[dict(step=i,value=v) for i,v in rows[key]]}
                        for key in keys if key in rows]}
    return SimpleNamespace(state="FINISHED",metrics=metrics)


def test_full_series_checks_all_points_beyond_sampling_limit():
    rows = {f"train-{i}":{"train/loss":i/40.} for i in range(1, 3001)}
    rows["stage-1"] = {"stage/loss":4.}
    received = {"train/loss":[(i,i/40.) for i in range(1,3001)],"stage/loss":[(1,4.)]}
    assert audit.check_series(fake_run(received), rows) == (2,3001)
    received["train/loss"][2726] = (2727,300.)
    with pytest.raises(ValueError):
        audit.check_series(fake_run(received),rows)


@pytest.mark.parametrize("received", [[], [(2,.1)], [(1,.1),(1,.1)], [(1,float("nan"))], [(1,float("inf"))]])
def test_missing_steps_duplicates_and_nonfinite_are_rejected(received):
    with pytest.raises(ValueError):
        audit.check_series(fake_run({"train/loss":received}),{"train-1":{"train/loss":.1}})


def test_expected_series_support_sparse_and_non_monotone_journal_order():
    data = {"stage-2":{"stage/step":2., "amplitude/2":-1.},"stage-1":{"stage/step":1.}}
    run = fake_run({"stage/step":[(1,1.),(2,2.)],"amplitude/2":[(2,-1.)]})
    assert audit.check_series(run,data) == (2,3)
    run.state="RUNNING"
    with pytest.raises(ValueError):
        audit.check_series(run,data)


def test_only_private_project_receipt_and_signed_run_accepted():
    sig = "af15"
    rid = "looplora_" + hashlib.sha256(sig.encode()).hexdigest()[:20]
    rec = {"project":"loora","name":"x","id":rid,"signature":sig,
           "url":f"https://swanlab.cn/@abc/loora/runs/{rid}"}
    assert audit.path_for(rec,"x",sig) == f"abc/loora/{rid}"
    for key, value in (("signature","abc"),("id","other"),("project","other"),("name","y"),
                       ("url",rec["url"].replace("swanlab.cn","unrelated.org"))):
        with pytest.raises(ValueError):
            audit.path_for(rec | {key:value},"x",sig)


def test_empty_series_and_missing_keys_are_rejected():
    with pytest.raises(ValueError):
        audit.check_series(fake_run({}), {})
    with pytest.raises(ValueError):
        audit.check_series(fake_run({}), {"stage-1":{"stage/index":1.}})


def test_no_attempt_stream_can_cover_a_missing_sealed_update():
    run = fake_run({"attempt1/loss":[(1,.5),(2,.1)], "train/loss":[(2,.1)]})
    with pytest.raises(ValueError):
        audit.check_series(run,{"train-1":{"train/loss":.5},"train-2":{"train/loss":.1}})


def test_export_retries_a_blank_batch_without_sampling_or_mixing_attempts(monkeypatch):
    calls=[]
    keys=[f"test/{i:02d}" for i in range(19)]
    good=fake_run({k:[(1,1.)] for k in keys})
    def metrics(chunk,*,all,ignore_timestamp):
        assert len(chunk)<=16 and all and ignore_timestamp
        calls.append(tuple(chunk))
        if len(calls)==2:
            return {"list":[{"key":k,"metrics":[]} for k in chunk]}
        return good.metrics(chunk,all=all,ignore_timestamp=ignore_timestamp)
    monkeypatch.setattr(audit.time,"sleep",lambda t:None)
    assert audit.check_series(SimpleNamespace(state="FINISHED",metrics=metrics),
                              {"test-1":dict.fromkeys(keys,1.)}) == (19,19)
    assert calls==[tuple(keys[:16]),tuple(keys[16:]),tuple(keys[16:])]


def test_partial_or_wrong_points_are_never_silently_replaced():
    calls=[]
    def metrics(keys,*,all,ignore_timestamp):
        calls.append(tuple(keys))
        return {"list":[{"key":keys[0],"metrics":[{"step":1,"value":0.}]}]}
    with pytest.raises(ValueError,match="length"):
        audit.check_series(SimpleNamespace(state="FINISHED",metrics=metrics),
                           {"train-1":{"train/loss":0.},"train-2":{"train/loss":1.}})
    assert calls==[("train/loss",)]
