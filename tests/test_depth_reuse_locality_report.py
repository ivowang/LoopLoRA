from copy import deepcopy
import math

import pytest

from experiments.depth_reuse import forecast_report as f, locality_report as r


def synthetic():
    ref = f.load(f.REPORT/'ouro-crg.json.gz')['rows'][0]
    g = {k:sum(x['gain']*math.sqrt(x['energy']) for x in ref['proposals'][k].values()) for k in f.MODES}
    out = {k:v for k,v in ref.items() if k not in ('results','budget','arm','schedule','sources')}
    out.update(source=f.sha(r.SRC),primary=f.digest(ref),observed=g,held=g,results=[])
    for cap in (.1,.5,2.):
        ratio=cap/max(g.values())
        for mode in f.MODES:
            new = g[mode]*ratio
            post=deepcopy(ref['baseline'])
            post['new_ce']-=new
            post['per_task'][-1]['ce']-=new
            out['results'].append(dict(cap=cap,mode=mode,fraction=ratio**2,predicted=new,held_prediction=new,
                                       new_gain=new,old_gain=0.,reverse_ce=post['new_ce']+2*new,
                                       symmetric=new,**post))
    return ref,out


def test_offline_check_for_all_nine_combinations():
    ref,row=synthetic()
    points = r.check_transition(row, ref)
    assert len(points)==9
    assert all(x['symmetric']==x['held_prediction'] for x in points)
    assert all(abs(x['curvature'])<1.e-10 and x['old_macro']==0. for x in points)
    assert r.aggregate(points)[0]['count']==1


@pytest.mark.parametrize('bad', ['fraction','predicted','held_prediction','new_gain','old_gain',
                                  'symmetric','reverse_ce','old_tokens','new_tokens','new_ce'])
def test_invalid_supplement_fails_closed(bad):
    ref,row=synthetic()
    row['results'][1][bad]+=1.e-3
    with pytest.raises(ValueError):
        r.check_transition(row,ref)


def test_supplement_cannot_change_source_or_step_grid():
    ref,row=synthetic()
    for k,v in [('source','stale'),('primary','bad'),('weights','other'),('panel',[]),
                ('results',row['results'][:-1]),('held',dict(ours=0.,pooled=0.,tied=0.))]:
        with pytest.raises(ValueError):
            r.check_transition(dict(row,**{k:v}),ref)
