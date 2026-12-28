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


def test_finite_step_decomposition_distinguishes_sampling_and_signed_response():
    ref,row = synthetic()
    points = r.check_transition(row,ref)
    for item in points:
        item.update(predicted=.8*item['cap'], held_prediction=.6*item['cap'],
                    symmetric=.4*item['cap'], new_gain=-.1*item['cap'], curvature=.5*item['cap'])
    gap=r.decomposition(points)
    assert len(gap)==9
    for x in gap:
        assert x['sample']/x['cap']==pytest.approx(.2)
        assert x['odd']/x['cap']==pytest.approx(.2)
        assert x['even']/x['cap']==pytest.approx(.5)
        assert x['gap']/x['cap']==pytest.approx(.9)
    with pytest.raises(ValueError):
        r.decomposition(points[:-1])
    with pytest.raises(ValueError):
        r.decomposition(points+points)
    with pytest.raises(ValueError):
        r.decomposition([dict(p,curvature=.01) for p in points])


def test_small_scale_comparisons_use_common_transition_and_preserve_ties():
    ref,sample=synthetic()
    rows = r.check_transition(sample,ref)
    rows = [dict(x,new_gain={'ours':0.,'tied':-1.,'pooled':0.}[x['mode']],
                  old_gain={'ours':1.,'tied':0.,'pooled':2.}[x['mode']]) for x in rows]
    extra = [dict(x,stage=x['stage']+1,new_gain=-x['new_gain']) for x in rows]
    paired = r.paired(list(reversed(rows))+extra)
    assert len(paired)==6
    a,b=paired[:2]
    assert a['mode']=='tied' and a['count']==2 and a['new']==0 and a['old']==1
    assert (a['new_wins'],a['old_wins'],a['both'])==(1,2,1)
    assert b['mode']=='pooled' and b['new_wins']==b['old_wins']==b['both']==0
    with pytest.raises(ValueError):
        r.paired(rows[:-1])
    with pytest.raises(ValueError):
        r.paired(rows+rows)


def test_normalized_terms_scale_by_the_precommitted_cap():
    ref,row=synthetic()
    v=r.check_transition(row,ref)
    for item in v:
        item.update(held_prediction=.25*item['cap'],symmetric=.20*item['cap'],
                    new_gain=.18*item['cap'],curvature=.02*item['cap'])
    gaps=r.decomposition(v)
    for g in gaps:
        assert g['odd_normalized']==pytest.approx(.05) and g['even_normalized']==pytest.approx(.02)
        assert g['gap_normalized']==pytest.approx(g['gap']/g['cap'])
