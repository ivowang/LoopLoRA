import math

import pytest

from experiments.depth_reuse import audit as a


def test_unregularized_response_includes_signed_interaction():
    # Norms 4, 1 with an interaction of -2 in every call.
    row = dict(shared=1,extra=1,
               input=[[[1.,-.5],[-.5,1.]] for _ in range(4)],
               output=[[4.,2.],[2.,1.]])
    data = a.decompose(row)
    assert len(data)==4
    assert all(x==dict(shared=4.,extra=1.,cross=-2.,joint=3.) for x in data)


def test_nonfinite_or_wrong_shape_rejected():
    for x in [math.inf, -1., math.nan]:
        row = dict(shared=1,extra=0,input=[[[x]]]*4,output=[[1.]])
        with pytest.raises(ValueError):
            a.decompose(row)
    with pytest.raises(ValueError):
        a.decompose(dict(shared=1,extra=0,input=[[[1.]]],output=[[1.]]))


def test_unconfirmed_arm_never_published_as_completed(tmp_path):
    with pytest.raises(ValueError):
        a.verify('trace','ours',root=tmp_path)
    with pytest.raises(ValueError):
        a.verify('trace-native','pooled',root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_reference_source_and_private_scalar_receipts():
    for arm in ['lora','inflora','mixed','fisher','historical','penalty']:
        summary = a.verify('crg',arm)
        assert summary['examples']==256000 and summary['tag']=='ouro-crg'
        assert summary['count']==(2560 if arm=='mixed' else 25600)
        assert summary['scores_synced']==(12 if arm=='mixed' else 158)
        assert 'events' not in summary


def test_verify_forecast_series_and_separate_from_main_results(tmp_path):
    import json
    assert a.forecast_tracking('crg','forecast')==162
    data=a.l.read(a.l.ROOT/'crg/tracking/forecast.json')
    target = tmp_path/'crg/tracking'
    target.mkdir(parents=True)
    for change in [dict(scalars=161),dict(name='other'),dict(state='ABORTED'),dict(series='other')]:
        (target/'forecast.json').write_text(json.dumps({**data,**change}))
        with pytest.raises(ValueError):
            a.forecast_tracking('crg','forecast',root=tmp_path)
    with pytest.raises(ValueError):
        a.forecast_tracking('trace-native','forecast',root=tmp_path)
    with pytest.raises(ValueError):
        a.forecast_tracking('crg','ours',root=tmp_path)


def test_interventions_follow_declared_order_across_python_hash_seeds(monkeypatch):
    monkeypatch.setattr(a.s,'same_first',lambda first,second: 1)
    methods={name:dict(cells=[dict(projection_sha256='a')]) for name in ('bounded','current-off','ours')}
    assert tuple(a.cohorts('trace',methods))==a.s.intervention.MODES
