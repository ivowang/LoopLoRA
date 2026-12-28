import pytest

from experiments.depth_reuse import score_tracking as t, scores, ledger


def test_scores_and_mixed_have_different_clocks():
    tag = 'ouro-crg'
    rows = scores.existing('inflora')
    items = t.evaluation(tag,'inflora',rows)
    assert list(items)==[f'step-{g}' for g in ledger.END[tag]]
    assert items['step-16000']['eval/P']==pytest.approx(50.9375)
    assert items['step-16000']['eval/A']==pytest.approx(51.015625)
    assert items['step-16000']['eval/gap']==pytest.approx(.078125)
    assert 'eval/gap' not in items['step-1600']
    assert items['step-1600']['task/base_conversion']==pytest.approx(3.90625)
    result=t.evaluation(tag,'mixed',scores.existing('mixed'))
    assert list(result)==['step-16000']
    assert result['step-16000']['eval/P']==pytest.approx(55.46875)
    assert 'eval/A' not in result['step-16000']


def test_forecast_is_tracked_at_the_transition_not_the_next_end():
    name,sig,config,series = t.build('crg','forecast')
    assert config['project']=='loora' and len(sig)==64 and name.endswith('forecast-256k')
    assert len(series)==9 and next(iter(series))=='step-1600' and 'step-16000' not in series
    assert 'ours_1e5/old_ce_gain' in series['step-1600']
    assert len(series['step-1600'])==18
    assert all(len(x)==18 for x in series.values())


def test_reject_incomplete_records_and_ambiguous_names():
    with pytest.raises(ValueError):
        t.evaluation('ouro-crg','lora',scores.existing('lora')[:-1])
    with pytest.raises(ValueError):
        t.build('crg','../invalid')


def test_latest_branch_off_is_a_paired_contrast_not_a_continual_trajectory():
    from copy import deepcopy
    base = scores.existing('inflora')
    changed = deepcopy(base)
    x = t.evaluation('ouro-crg','current-off',changed,base=base)
    assert len(x)==10 and x['step-3200']['change/current']==0.
    assert x['step-3200']['change/old']==0.
    assert not any(k in x['step-3200'] for k in ('eval/A','eval/gap','eval/old_net_drop'))
    with pytest.raises(ValueError):
        t.evaluation('ouro-crg','current-off',changed)
    assert not {'current-off','bounded','historical','penalty'}&set(scores.MAIN)
    assert len(scores.MAIN)==8
    assert set(scores.SUPPLEMENT)=={'historical','penalty'}


def test_fixed_caps_are_not_combined_with_original_budgets(monkeypatch):
    from experiments.depth_reuse import locality_report as loc
    rows = [dict(stage=k,mode=m,cap=c,predicted=.1,held_prediction=.02,
                 new_gain=.01,symmetric=.017,old_gain=-.002)
            for k in range(2,11) for m in ('ours','pooled','tied') for c in (.1,.5,2.)]
    monkeypatch.setattr(loc,'verify',lambda *_:rows)
    monkeypatch.setattr(ledger,'load',lambda _:['fixed'])
    name,_,_,series=t.build('crg','locality')
    assert len(series['step-1600'])==45 and len(series)==9
    assert name.endswith('locality-256k')
    assert list(series.values())[-1]['ours_cap10/new_gain']==.01
