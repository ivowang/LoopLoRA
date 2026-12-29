import numpy as np
import pytest

from experiments.depth_reuse import figures as f, scores as s


def test_forecast_views_cover_all_methods_and_signed_effects():
    labels,cube = f.predictions('ouro-crg',1.e-5)
    assert len(labels)==9 and cube.shape==(9,3,3)
    assert cube[:,0,0].mean()==pytest.approx(131.6394,abs=.0001)
    assert cube[:,0,1].mean()==pytest.approx(.1112,abs=.0001)
    assert np.sum(cube[:,0,1]>0)==4 and np.sum(cube[:,0,2]>0)==0
    with pytest.raises(ValueError):
        f.predictions('ouro-crg',.001)


def test_retention_grid_masks_untrained_tasks():
    entries=s.existing('inflora')
    matrix=f.retention(entries)
    assert matrix.shape==(10,10)
    assert np.isnan(matrix[2,3]) and not np.isnan(matrix[4,2])
    assert np.diag(matrix).tolist()==[0.]*10
    assert matrix[-1].mean()==pytest.approx(-.078125)
    with pytest.raises(ValueError):
        f.retention(s.existing('mixed'))


def test_small_probes_use_the_common_cap_as_denominator():
    points = [dict(stage=k,mode=m,cap=c,predicted=c*(j+1)/3,held_prediction=c*(j+1)/4,
                   new_gain=c*(k-3),symmetric=c*.5,curvature=c*(3.5-k),old_gain=-c*k,
                   old_macro=-c*.2) for k in (2,3) for c in (.1,.5,2.)
              for j,m in enumerate(f.f.MODES)]
    cube=f.fractions(points)
    assert cube.shape==(3,3,5)
    np.testing.assert_allclose(cube[1,0,:],[1/3,1/4,.5,-.5,-2.5])
    np.testing.assert_allclose(cube[0,1,:],cube[2,1,:])
    np.testing.assert_allclose(cube[0,2,:2],[1.,.75])
    with pytest.raises(ValueError):
        f.fractions(points[:-1])


def test_draw_all_full_comparison_panels(tmp_path):
    pytest.importorskip('matplotlib')
    cells=s.existing('inflora')
    result={'tag':'ouro-crg','cells':cells,'metrics':f.a.analyze(cells)}
    arms={m:result for m in ('ours','inflora','tied','pooled','lora','r10','fisher','historical','penalty')}
    arms.update(mixed={'cells':s.existing('mixed'),'metrics':f.a.analyze(s.existing('mixed'))})
    for name,draw in [('shifts',f.shifts),('differences',f.task_differences),('scores',f.levels)]:
        f.export(draw('crg',arms),tmp_path,name,False)
        assert (tmp_path/(name+'.pdf')).read_bytes()[:4]==b'%PDF'


def test_depth_plot_pairs_the_old_and_new_tasks_without_selecting_a_mask(tmp_path):
    pytest.importorskip('matplotlib')
    from experiments.depth_reuse import depth_report as dr
    pairs=[]
    for m in range(16):
        pairs.append(dict(mask=dr.bits(m),new=35+m,affected=75-m,old=60))
    effects=[]
    for task,signal in (('binary_matrix','affected'),('rotate_matrix','new')):
        y=dr.effects({m:r[signal] for m,r in enumerate(pairs)})
        effects.extend(dict(task=task,**d) for d in y)
    fig=f.depth_switches('crg',(pairs,effects))
    assert len(fig.axes)==2
    assert sum(len(c.get_offsets()) for c in fig.axes[0].collections)==16
    assert len(fig.axes[1].patches)==8
    f.export(fig,tmp_path,'masks',False)
    assert (tmp_path/'masks.pdf').is_file()


def test_same_as_reference_is_zero_and_posthoc_marked():
    right = dict(cells=s.existing('inflora'))
    arms={'r10':right,'ours':right,'tied':dict(cells=s.existing('lora')),
          'orthogonal':right,'mixed':dict(cells=s.existing('mixed'))}
    values=f.rank_contrasts(arms,draws=64)
    assert [(x['arm'],x['metric']) for x in values]==[
        (m,k) for m in ('tied','ours','orthogonal') for k in ('A','retention','P')]
    assert all(x['low']==x['high']==x['value']==0 for x in values[3:])
    assert [x['posthoc'] for x in values]==[False]*6+[True]*3
    assert values[0]['value']+values[1]['value']==pytest.approx(values[2]['value'])
    assert values[2]['value']<0 and values[0]['value']>0
    with pytest.raises(ValueError):
        f.rank_contrasts({'ours':right},draws=32)


def test_equal_rank_panel_contains_three_paired_contrasts(tmp_path):
    pytest.importorskip('matplotlib')
    arms={name:dict(cells=s.existing('inflora')) for name in
          ('tied','pooled','ours','projected','orthogonal','r10')}
    values=f.rank_contrasts(arms,draws=32)
    fig=f.rank_panel('crg',values)
    assert len(fig.axes)==3
    assert len(fig.axes[0].get_yticklabels())==5
    f.export(fig,tmp_path,'rank',False)
    assert (tmp_path/'rank.pdf').read_bytes()[:4]==b'%PDF'


def test_first_switch_plot_uses_token_weighted_windows_and_evaluates_only_the_new_task(tmp_path):
    pytest.importorskip('matplotlib')
    points = [dict(arm=m,task='binary_alternation',A=65+i,P=50+i) for i,m in enumerate(f.f.MODES)]
    curve = [dict(arm=m,decile=j,ce=(1+i)/(j+1)) for i,m in enumerate(f.f.MODES) for j in range(1,11)]
    fig = f.first_switch('crg',points,curve)
    assert len(fig.axes) == 2
    assert [len(line.get_xdata()) for line in fig.axes[0].lines] == [10]*3
    assert list(fig.axes[1].lines[1].get_ydata()) == [66,51]
    f.export(fig,tmp_path,'switch',False)
    assert (tmp_path/'switch.pdf').read_bytes()[:4]==b'%PDF'


def test_mixed_plot_keeps_task_signs_and_mixed_endpoint(tmp_path):
    pytest.importorskip('matplotlib')
    arms={name:dict(cells=s.existing(name)) for name in ('lora','inflora','mixed')}
    gaps=f.r.mixed_comparisons('crg',arms)
    fig=f.mixed_panel('crg',gaps)
    left,right = [ax.images[0].get_array() for ax in fig.axes if ax.images]
    assert left.shape==(2,3) and right.shape==(2,10)
    np.testing.assert_allclose(left[:,0]+left[:,1],left[:,2])
    np.testing.assert_allclose(left[:,1],right.mean(axis=1))
    assert right[0,2]==pytest.approx(94.140625) and right[0,-1]==0
    f.export(fig,tmp_path,'gap',False)
    assert (tmp_path/'gap.png').is_file()


def test_trace_score_figures_label_the_training_path():
    pytest.importorskip('matplotlib')
    cells = s.existing('inflora')
    arms = {'ours':{'metrics':f.a.analyze(cells)}}
    for key,label in [('trace','packed'),('trace-native','padded')]:
        fig = f.levels(key,arms)
        assert label in fig.texts[0].get_text().lower()
        f.setup().close(fig)


def test_overlap_figure_exports_with_exactly_one_row_per_task(tmp_path):
    pytest.importorskip('matplotlib')
    from experiments.depth_reuse import overlap
    result = overlap.split(s.existing('inflora'), s.existing('lora'), draws=64)
    fig = f.overlap_panel('crg', result)
    heatmap = [ax for ax in fig.axes if ax.images]
    assert len(heatmap) == 1
    matrix = heatmap[0].images[0].get_array()
    assert matrix.shape == (10, 4)
    np.testing.assert_allclose(matrix[:, :3].sum(1),matrix[:, 3],atol=1.e-9)
    f.export(fig,tmp_path,'overlap',False)
    assert (tmp_path/'overlap.pdf').is_file()


def test_two_benchmark_summary_has_a_single_static_anchor_and_no_mixed_diagonal(tmp_path):
    checked = {}
    for key in ('crg', 'trace'):
        checked[key] = {}
        for m in s.allowed(key):
            if m in s.intervention.MODES:
                continue
            p, gain = (51, 2) if m=='inflora' else (50, 7)
            if m=='mixed':
                score = dict(A=None, P=56., gap=None)
            else:
                score = dict(A=p+gain, P=p, gap=gain)
            checked[key][m] = dict(metrics=score)
    assert not f.overview_rows({'crg':checked['crg']})
    rows = f.overview_rows(checked)
    assert len(rows) == 23
    for row in rows:
        if row['arm']=='inflora':
            assert row['delta_A']==row['retention']==row['delta_P']==0
        elif row['arm']=='mixed':
            assert row['delta_A'] is row['retention'] is None and row['delta_P']==5
        else:
            assert row['delta_A']==4 and row['retention']==-5 and row['delta_P']==-1
    assert all(x['arm'] not in s.intervention.MODES for x in rows)
    pytest.importorskip('matplotlib')
    f.export(f.overview(rows),tmp_path,'summary',False)
    assert (tmp_path/'summary.png').is_file()
