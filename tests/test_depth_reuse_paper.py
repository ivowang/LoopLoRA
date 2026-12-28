import pytest

from experiments.depth_reuse import paper as p, report as r


def test_replay_and_probe_tables_are_separate_and_signed():
    primary=p.forecast('crg')
    assert '131.6394 | 0.1112 | −1.1458 | 4/9 | 0/9' in primary
    assert '432' in primary and '−3.8990' in primary
    supplement=p.locality('crg')
    assert '0.4980 | 0.2372 | 0.0013 | 9/9 | 5/9' in supplement
    assert '9/9 | 9/9 | 4/9 | 5/9' in supplement
    assert '1.0030' in supplement and '131.6394' not in supplement


def test_checked_generation_tables_do_not_impute_missing_values():
    subset=r.collect()['crg']
    block=p.scores('crg',{k:subset[k] for k in ('lora','inflora','historical','mixed')})
    assert '55.55 | 28.32 | 27.23' in block
    assert '— | 55.47 | —' in block
    assert '54.92' in block
    assert '逐轮复用 |' not in block and '按响应上限缩放 |' not in block
    assert 'crg/matrices.md' in block


def test_replace_only_delimited_paper_content():
    t='before\n'+p.BEGIN+'\n\nold\n\n'+p.END+'\nend\n'
    assert p.replace(t,'new\n')==t.replace('old','new')
    with pytest.raises(ValueError):
        p.replace(t+t,'new')
    with pytest.raises(ValueError):
        p.replace(t.replace(p.BEGIN,'x'),'new')
