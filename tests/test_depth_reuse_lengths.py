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


def test_first_token_stop_is_distinct_from_reaching_the_cap():
    tied, base = actual('tied'), actual('inflora')
    rows = m.meeting('tied', tied, base)
    assert len(rows)==6
    assert [r['immediate'] for r in rows]==[0,0,14,49,77,118]
    assert rows[-1]['median']==17
    for r in rows:
        assert sum(r['n_'+key] for key in m.TYPES)==256
        assert sum(r['delta_'+key] for key in m.TYPES)==pytest.approx(r['score']-r['static'])
    assert rows[-1]['delta_eos']<0 and rows[-1]['delta_regular']<0
    # For a row stopped at step 1, the only generated token is EOS.
    meeting = next(x for x in tied if x['k']==8 and x['task']=='MeetingBank')
    idx = meeting['tokens'].index(1)
    meeting['values'][idx] = 12.
    meeting['score'] = sum(meeting['values']) / (100*len(meeting['values']))
    with pytest.raises(ValueError):
        m.meeting('tied',tied,base)
