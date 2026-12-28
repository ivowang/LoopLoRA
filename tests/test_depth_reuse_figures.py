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
