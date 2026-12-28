import copy

import pytest

from experiments.depth_reuse import lengths as m, ledger


def actual(arm):
    return ledger.load(ledger.ROOT/f'trace/{arm}-scores.json.gz')['scores']['cells']


def test_no_limit_pairs_and_disjoint_categories_reconcile_every_task():
    left,right=actual('ours'),actual('inflora')
    result=m.account(left,right)
    assert len(result)==36
    for x in result:
        assert sum(x['n'+k] for k in m.CASES)==x['rows']
        assert sum(x['delta'+k] for k in m.CASES)==pytest.approx(x['gap'])
    meeting=[x for x in result if x['task']=='MeetingBank']
    assert [x['stage'] for x in meeting]==list(range(3,9))
    assert meeting[-1]['n00']==194 and meeting[-1]['n10']==46
    assert round(meeting[-1]['delta00'],2)==-7.84
    assert round(meeting[-1]['gap'],2)==-11.36
    assert meeting[1]['token_left']==87 and meeting[1]['token_right']==76.5
    page=m.page(result)
    assert '194' in page and 'MeetingBank' in page and '-7.84' in page


def test_mismatch_in_decode_or_prompt_order_is_rejected():
    left,right=actual('ours'),actual('inflora')
    for key in ('prompts','cap','decoder','item_ids'):
        changed=copy.deepcopy(right)
        changed[-1][key]=None
        with pytest.raises(ValueError):
            m.account(left,changed)
