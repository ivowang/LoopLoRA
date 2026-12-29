import itertools

import pytest
import torch

from experiments.depth_reuse import depth_effects as d, depth_report as r, ledger as l


def test_one_call_changes_only_the_last_two_input_rows_on_current_branch():
    gen=torch.Generator().manual_seed(17)
    a=torch.randn(4,10,16,generator=gen)
    b=torch.randn(16,10,generator=gen)
    old=torch.randn(8,16,generator=gen),torch.randn(16,8,generator=gen)
    state={'q':dict(updates=[old,(a.clone(),b.clone())],subspace=None)}
    for mask in range(16):
        out=d.subset(state,2,mask)['q']['updates']
        assert out[0] is old and torch.equal(out[-1][1],b)
        u=out[-1][0]
        for j in range(4):
            assert torch.equal(u[j,:8],a[j,:8])
            assert torch.equal(u[j,8:],a[j,8:] if mask>>j & 1 else torch.zeros_like(a[j,8:]))
        assert torch.equal(state['q']['updates'][-1][0],a)
    for bad in [-1,16,True]:
        with pytest.raises(ValueError):
            d.subset(state,2,bad)
    with pytest.raises(ValueError):
        d.subset(state,3,1)


def test_all_coalitions_and_interactions_equal_direct_permutation_average():
    scores={s:4+2*bool(s&1)-8*bool(s&4)+3*(s&6==6)+9*(s==15) for s in range(16)}
    result=r.effects(scores)
    check=[0.]*4
    for order in itertools.permutations(range(4)):
        p=0
        for i in order:
            q=p | (1<<i)
            check[i]+=(scores[q]-scores[p])/24
            p=q
    assert [x['share'] for x in result]==pytest.approx(check)
    assert sum(check)==pytest.approx(scores[15]-scores[0])
    assert result[0]['only']==2 and result[0]['last']==11
    with pytest.raises(ValueError):
        r.effects({s:v for s,v in scores.items() if s!=6})


@pytest.mark.parametrize('key,expected',[('crg',(8,3)),('trace',(4,3))])
def test_cases_are_selected_only_from_the_original_trajectory(key,expected):
    cells=l.load(l.ROOT/key/'ours-scores.json.gz')['scores']['cells']
    assert r.case(key,cells)==expected
    assert r.bits(1)=='1000' and r.bits(8)=='0001' and r.bits(15)=='1111'
    with pytest.raises(ValueError):
        r.case(key,cells[:-1])


def test_pairing_rejects_altered_answers_or_stop_flags_at_either_endpoint():
    cells=l.load(l.ROOT/'crg/ours-scores.json.gz')['scores']['cells']
    base=cells[72]
    r.endpoint(base,dict(base,method='other'))
    for field in ('texts','tokens','values','ids','item_ids','length','projection_sha256'):
        with pytest.raises(ValueError):
            r.endpoint(base,dict(base,**{field:None}))


def test_descriptor_keeps_real_panel_and_model_provenance():
    from experiments.depth_reuse import evaluate
    master,ref=r.parents('crg')
    token=master['factors']
    h,info=r.descriptor(master,15,token)
    cells=[dict(x,**evaluate.source(h,info,x)) for x in ref[15]]
    stats=r.check(master,ref,15,dict(factors=token,cells=cells))
    assert stats['affected']==pytest.approx(121/256*100)
    assert stats['new']==pytest.approx(254/256*100)
    assert stats['count']==2048
    with pytest.raises(ValueError):
        r.check(master,ref,15,dict(factors=token,cells=cells[1:]))
    cells[-1]['checkpoint']='0'*64
    with pytest.raises(ValueError):
        r.check(master,ref,15,dict(factors=token,cells=cells))


def test_experiments_mirrored_at_mask_plus_one(monkeypatch):
    from experiments.depth_reuse import score_tracking as t
    rows=[dict(mask=r.bits(i),new=1.,old=2.,count=1,seconds=1.,seen=3.,affected=4.) for i in range(16)]
    points=r.ordered(rows)
    monkeypatch.setattr(r,'series',lambda key:(points,'1'*64))
    _,_,cfg,actual=t.build('crg','depth-effects')
    assert cfg['role']=='posthoc_depth_effects'
    assert len(actual)==16 and actual['step-16']['subset/affected']==4.
    assert set(points['step-1'])=={'subset/'+k for k in ('new','old','seen','affected')}
    with pytest.raises(ValueError):
        t.build('trace-native','depth-effects')


def test_supplement_requires_both_masks_and_reports_bounds():
    from experiments.depth_reuse import report
    available={key:{'current-off':{}} for key in r.CASES}
    with pytest.raises(ValueError):
        report.check_masks(available)
    available['trace']['current-off']['depth_effects']=1
    with pytest.raises(ValueError):
        report.check_masks(available)
    available['crg']['current-off']['depth_effects']=1
    report.check_masks(available)


def test_loop_fingerprints_are_taken_from_deployed_qv_and_detect_bit_permutations():
    from types import SimpleNamespace
    base=torch.randn(6,2,dtype=torch.bfloat16)
    layer=SimpleNamespace(widths=[2,2,2],name=('q','v'),slots=(0,2),base=base)
    masks={}
    for mask in range(16):
        layer.layers=[base.clone() for i in range(4)]
        for i,value in enumerate(r.bits(mask)):
            if value=='1':
                layer.layers[i][-1,0]=20.+i
        masks[r.bits(mask)]=dict(calls=d.projection_hashes([layer]))
    r.check_calls(masks)
    masks['0100']['calls']=masks['0010']['calls']
    with pytest.raises(ValueError):
        r.check_calls(masks)


def test_duplicates_cannot_be_relabelled_as_distinct_mask_results(monkeypatch):
    head,refs=r.parents('crg')
    monkeypatch.setattr(r,'parents',lambda *a:(head,refs))
    fake={r.bits(i):dict(cells=[dict(x,projection_sha256=l.digest(i)) for x in refs[15]],
                         factors=l.digest(['test',i])) for i in range(16)}
    with pytest.raises(ValueError,match='duplicate models'):
        r.verify('crg',dict(header=head,subsets=fake))


def test_depth_pair_second_differences_cover_all_contexts():
    # Pure additive terms vanish. The second-order interaction of 3 and 4 is
    # negative in every context, attenuated when 1 is enabled.
    grid=[dict(mask=r.bits(i),value=5+i-6*((i&12)==12)+4*((i&13)==13)) for i in reversed(range(16))]
    values=r.interactions(grid,['value'])
    assert [(x['i'],x['j']) for x in values]==list(itertools.combinations(range(1,5),2))
    assert [x['mean'] for x in values]==[0.,2.,2.,0.,0.,-4.]
    row=values[-1]
    assert [row['other_'+k] for k in ('00','10','01','11')]==[-6.,-2.,-6.,-2.]
    assert row['remaining']=='1,2'
    assert row['both']-row['additive']==row['other_00']
    for bad in (grid[:-1],grid+[grid[0]],grid[:-1]+[dict(grid[-1],value=float('nan'))]):
        with pytest.raises(ValueError):
            r.interactions(bad,['value'])


def test_joint_patterns_preserve_crg_items_and_signed_score_difference():
    states=[[100,100,0,100],[100,0,0,100],[100,0,0,100],[0,0,100,100]]
    rows=r.patterns(states)
    assert rows['p1110']==rows['p1000']==rows['p0001']==rows['p1111']==1
    assert sum(rows.values())==4 and len(rows)==16
    with pytest.raises(ValueError):
        r.patterns(states[:-1]+[[50,0,100,100]])
    with pytest.raises(ValueError):
        r.patterns(states[:-1]+[[100]])
    archive=l.ROOT/'crg/depth-effects.json.gz'
    if not archive.is_file():
        return
    all_rows=r.crg_patterns(l.load(archive)['subsets'])
    assert len(all_rows)==8*6*4
    old=next(x for x in all_rows if x['task']=='binary_matrix'
             and x['i']==3 and x['j']==4 and x['base']=='0000')
    assert old['p1110']==92 and old['p1000']==6
    assert old['interaction']==pytest.approx(-86/256*100)
