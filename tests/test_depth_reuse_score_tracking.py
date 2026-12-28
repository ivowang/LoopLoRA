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
