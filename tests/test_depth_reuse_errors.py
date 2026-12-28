from copy import deepcopy

import pytest

from experiments.depth_reuse import errors as e, paper


def example():
    return dict(metadata={'matrix':[[0,1],[1,1]]},target='0 1\n1 2')


def test_distinguish_exact_valid_copy_one_cell_and_invalid():
    item = example()
    exact = e.measure('binary_matrix',item,'0 1\n1 2')
    assert exact['correct']==1 and exact['wrong']==0 and exact['far']==1
    copy = e.measure('binary_matrix',item,'0 1\n1 1')
    assert copy['wrong']==copy['to_one']==copy['copy_error']==1
    assert copy['cells']==4 and copy['correct']==0
    other = e.measure('binary_matrix',item,'0 2\n0 1')
    assert other['wrong']==3 and other['to_one']==1 and other['copy_error']==0
    broken=e.measure('binary_matrix',item,'[1, 0]')
    assert broken['valid']==broken['correct']==broken['wrong']==0
    assert broken['cells']==4 and broken['far']==1
    with pytest.raises(ValueError):
        e.measure('binary_matrix',dict(item,target='0 0\n0 0'),'0 1\n1 2')


def test_separate_impossible_class_from_near_count_errors():
    item = dict(metadata={'string':'1100'},target='1')
    assert e.measure('binary_alternation',item,'2')['near']==1
    assert e.measure('binary_alternation',item,'-1')['near']==0
    assert e.measure('binary_alternation',item,'+abc')['valid']==0
    assert e.measure('binary_alternation',item,'01')['correct']==1
    item = dict(metadata={'string':'1110'},target='-1')
    rec=e.measure('binary_alternation',item,'0')
    assert rec['near']==0 and rec['impossible']==1 and rec['correct']==0
    assert e.measure('binary_alternation',item,'-1')['neg_ok']==1


def test_sealed_vectors_recover_strict_score_and_invalid_denominator():
    values=[e.measure('binary_matrix',example(),x) for x in ('0 1\n1 2','wrong shape','0 1\n1 1')]
    c=dict(task='binary_matrix',k=3,values=[100,0,0],valid=[1,0,1],length=[0,1,0])
    a=e.stats('test',c,values)
    assert a['correct']==1 and a['valid_cells']==8 and a['wrong']==1
    assert a['one_bad']==1 and a['valid']==2 and a['capped']==1
    for field in ('to_one','wrong','correct','valid','far','copy_error'):
        b=deepcopy(values)
        b[0][field]+=5
        with pytest.raises(ValueError):
            e.stats('test',c,b)
    with pytest.raises(ValueError):
        e.stats('test',c,list(reversed(values)))


def test_gross_errors_are_from_real_valid_outputs_and_bound_to_scores():
    arms=e.r.collect()['crg']
    subset={m:arms[m] for m in ('ours','inflora','historical','fisher')}
    verified={m:e.verify(m,d,e.l.load(e.DEST/f'{m}.json.gz')) for m,d in subset.items()}
    eight = next(x for x in verified['ours'] if x['stage']==8 and x['task']==e.MATRIX)
    assert (eight['correct'],eight['valid'],eight['wrong'],eight['one_bad'])==(121,256,266,69)
    assert eight['valid_cells']==5906 and eight['to_one']==154
    with pytest.raises(ValueError):
        e.verify('ours',arms['ours'],e.l.load(e.DEST/'historical.json.gz'))
    body=paper.error_counts(arms['ours'])
    assert '248 题降至 121 题' in body and '12 格增至 266 格' in body
