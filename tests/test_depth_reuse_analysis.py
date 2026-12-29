from copy import deepcopy

import numpy as np
import pytest

from experiments.depth_reuse import analysis as a, scores


def toy():
    values = [[[100,0],[0,0],[0,50]], [[0,0],[50,100],[100,0]], [[0,100],[50,0],[100,100]]]
    cells = []
    for k, row in enumerate(values,1):
        for j, y in enumerate(row,1):
            cells.append(dict(k=k,position=j,task=f't{j}',values=y,trim=y,score=np.mean(y)/100.,
                              length=[0,1],tokens=[1,3],valid=[-1,-1],ids=f'i{j}',prompts=f'p{j}',
                              decoder='same',cluster=[0,1]))
    return cells


def test_nonbinary_equal_task_plasticity_retention_and_recovery():
    x = a.analyze(toy())
    assert x['A']==pytest.approx(75.)
    assert x['P']==pytest.approx(175/3)
    assert x['loss']==pytest.approx(100./3)
    assert x['gain']==pytest.approx(50./3)
    assert x['F']==pytest.approx(25.)
    assert x['gap']==pytest.approx(50./3)
    assert x['learn']==pytest.approx(62.5)
    assert x['pre']==pytest.approx(25.)
    t1,t2,t3 = x['tasks']
    assert t1['before'] is None and t1['learn'] is None
    assert t2['P']==25. and t2['A']==75. and t2['learn']==75.
    assert t3['A']==t3['P']==100. and t3['gap']==0.
    assert t1['loss']==t1['gain']==50.
    assert x['paths'][1]['old_change']==-50.
    assert x['paths'][2]['old_change']==0.
    assert x['paths'][-1]['seen']==x['P']


def test_mixed_is_only_an_endpoint_and_not_a_diagonal():
    y = a.analyze(toy()[-3:])
    assert y['P']==pytest.approx(175/3)
    assert y['A'] is None and y['gap'] is None and y['F'] is None
    assert all(task['P']>=0. and task['A'] is None for task in y['tasks'])
    assert not y['paths']


def test_crg_known_totals_and_unique_lost_gained():
    x = a.analyze(scores.existing('inflora'))
    assert x['P']==pytest.approx(50.9375) and x['A']==pytest.approx(51.015625)
    assert x['loss']==pytest.approx(32/25.6)
    assert x['gain']==pytest.approx(30/25.6)
    assert x['F']==pytest.approx(2/23.04)
    assert x['learn']+x['pre']==pytest.approx((x['A']*10-x['tasks'][0]['A'])/9)


def test_cluster_resampling_keeps_prompt_repeats_and_row_count_weighting():
    values = np.array([[0.],[100.],[0.]])
    # Two prompt groups. Resample both groups, or either twice.
    draws = a.cluster_means(values,[0,0,1],np.random.default_rng(1234),1000)
    assert set(np.round(draws[:,0],6))=={0.,round(100/3,6),50.}
    assert a.cluster_means(values,[0,0,0],np.random.default_rng(0),2)[:,0].tolist()==pytest.approx([100/3]*2)


def test_paired_subject_match_sign_decomposition_and_leave_one_out():
    ref = toy()
    ours = deepcopy(ref)
    ours[-3]['values']=[100,100]
    ours[-3]['score']=1.
    d = a.compare(ours,ref,draws=1500)
    assert d['A']==0. and d['P']==pytest.approx(50./3)
    assert d['retention']==pytest.approx(d['P'])
    assert d['without_best']==0. and d['largest']=='t1' and d['wins']==1
    assert d['ci']['retention']==d['ci']['P']
    assert d['ci']['A']==(0.,0.)
    assert d==a.compare(ours,ref,draws=1500)
    diff = a.compare(ours,ref,draws=0)
    assert not diff['ci'] and diff['P']==d['P']
    for k in ['prompts','cluster','ids','decoder','task']:
        bad=deepcopy(ours)
        bad[-1][k]=None
        with pytest.raises(ValueError):
            a.compare(bad,ref,draws=10)


def test_cannot_compare_partial_matrices_as_serial_runs():
    with pytest.raises(ValueError):
        a.analyze(toy()[1:])
    with pytest.raises(ValueError):
        a.compare(toy(),toy()[-3:],draws=10)
    with pytest.raises(ValueError):
        a.compare(toy(),toy()[3:],draws=0)


def test_rolling_intervention_does_not_form_a_retention_curve():
    disabled = [dict(row,method='current-off') for row in toy()]
    with pytest.raises(ValueError):
        a.analyze(disabled)
    with pytest.raises(ValueError):
        a.compare(disabled,toy(),draws=2)
    disabled[4].update(values=[0.,0.],score=0.)
    affected = a.intervention(toy(),disabled,'current-off')
    assert len(affected)==2 and affected[0]['new']==75. and affected[0]['old']==0.
    assert affected[0]['stage']==2 and affected[1]['stage']==3
    bounded=[dict(row,method='bounded') for row in disabled]
    assert a.intervention(toy(),bounded,'bounded')[0]['new']==-75.


def test_signed_updates_partition_actual_changes_by_item_and_prior_task():
    full = toy()
    off = [dict(row,method='current-off') for row in toy()]
    off[3].update(values=[100,50],score=.75)
    off[4].update(values=[100,100],score=1.)
    off[6].update(values=[0,50],score=.25)
    off[7].update(values=[50,100],score=.75)
    moves,totals=a.partition(full,off)
    assert len(moves)==5 and len(totals)==3
    assert [(v['stage'],v['position']) for v in moves]==[(2,1),(2,2),(3,1),(3,2),(3,3)]
    x=moves[0]
    assert x['on_delta']==-75 and x['remaining']==25 and x['change']==-50
    assert x['lower']==2 and x['higher']==0
    assert totals[0]['on_delta']==-50 and totals[0]['remaining']==50 and totals[0]['change']==0
    assert totals[1]['on_delta']==-50 and totals[1]['remaining']==0 and totals[1]['change']==-50
    assert totals[-1]['change']==totals[-1]['on_delta']==totals[-1]['remaining']==0
    with pytest.raises(ValueError):
        a.partition(full,[dict(v,method='bounded') for v in off])


def test_opening_counts_do_not_hide_offsetting_changes():
    from experiments.depth_reuse import ledger
    cells,disabled=[ledger.load(ledger.ROOT/f'crg/{arm}-scores.json.gz')['scores']['cells']
                    for arm in ['ours','current-off']]
    from experiments.depth_reuse.analysis import partition, binary_counts
    moves,_=partition(cells,disabled)
    rows=binary_counts(moves)
    assert len(rows)==9
    eighth=rows[6]
    assert [eighth[k] for k in ('new_off','new_on','new','old','net')]==[117,254,137,-137,0]
    assert eighth['lost']-eighth['recovered']==137
    assert eighth['largest']=='binary_matrix' and eighth['old_off']==246 and eighth['old_on']==121
    with pytest.raises(ValueError):
        binary_counts(moves[:-1])


def test_gap_to_mixed_measures_equal_task_contributions_and_positive_net_drops():
    stream, mixed = toy(), toy()[-3:]
    stream[-3].update(values=[100,100],score=1.)
    gap = a.mixed_gap(stream,mixed)
    assert gap['net'] == pytest.approx(0.)
    assert gap['initial'] == pytest.approx(-50/3)
    assert gap['total'] == pytest.approx(-50/3)
    assert [r['net'] for r in gap['tasks']] == [-50.,50.,0.]
    assert gap['down'] == ['t2'] and gap['fraction'] == 1.
    assert a.mixed_gap(stream,stream[-3:])['total']==0.
    stream[-2].update(values=[100,50],score=.75)
    assert a.mixed_gap(stream,mixed)['fraction'] is None
    mixed[0]['ids'] = 'not-aligned'
    with pytest.raises(ValueError):
        a.mixed_gap(stream,mixed)
    with pytest.raises(ValueError):
        a.mixed_gap(stream[-3:],stream)
